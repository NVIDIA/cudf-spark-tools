# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Codec-aware context-managed line streamer for Spark event logs.

Opens the file through ``CspPath.open_input_stream()``, wraps it with
the right decompression and text layers, and yields an
``Iterator[str]``. Streaming only — the full file is never buffered.

``CspPath.open_input_stream()`` delegates to PyArrow, which auto-detects
and decompresses ``.gz`` and ``.zst`` transparently. ``.zstd`` is not
recognised by PyArrow, so this module decompresses it via ``zstandard``.

Spark writes ``.lz4`` event logs in the lz4-java ``LZ4Block`` stream format,
which is not the LZ4 frame format PyArrow expects for that suffix. Those
files are opened without auto-detection and decoded block by block.
"""

import contextlib
import io
import struct
from typing import Iterator

import pyarrow as pa
import zstandard as zstd

from spark_rapids_tools.storagelib import CspPath
from spark_rapids_tools.tools.eventlog_detector.types import (
    EventLogReadError,
    UnsupportedCompressionError,
)


# Suffixes PyArrow already decompresses for us.
_PYARROW_AUTO_DECOMP_SUFFIXES = {".gz", ".zst"}
# Suffixes we must decompress manually via zstandard.
_ZSTD_MANUAL_SUFFIXES = {".zstd"}
# Spark's LZ4 codec (lz4-java ``LZ4BlockOutputStream``).
_LZ4_BLOCK_SUFFIXES = {".lz4"}
# Suffixes treated as plain text.
_PLAIN_SUFFIXES = {"", ".inprogress"}
# Whitelist of accepted suffixes; anything else raises
# ``UnsupportedCompressionError``.
_SUPPORTED_SUFFIXES = (
    _PYARROW_AUTO_DECOMP_SUFFIXES | _ZSTD_MANUAL_SUFFIXES | _LZ4_BLOCK_SUFFIXES | _PLAIN_SUFFIXES
)

# LZ4Block header: magic, token, compressed length, decompressed length, checksum.
_LZ4_BLOCK_HEADER = struct.Struct("<8sBiii")
_LZ4_BLOCK_MAGIC = b"LZ4Block"
_LZ4_METHOD_RAW = 0x10
_LZ4_METHOD_LZ4 = 0x20


class _Lz4BlockReader(io.RawIOBase):
    """Decodes a stream of lz4-java ``LZ4Block`` blocks.

    Empty end-mark blocks are skipped so that concatenated streams are read
    until the end of the file. Block checksums are not verified.
    """

    def __init__(self, source):
        super().__init__()
        self._source = source
        self._pending = memoryview(b"")

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while not self._pending:
            header = self._read_up_to(_LZ4_BLOCK_HEADER.size)
            if not header:
                return 0
            self._pending = memoryview(self._decode_block(header))
        size = min(len(buffer), len(self._pending))
        buffer[:size] = self._pending[:size]
        self._pending = self._pending[size:]
        return size

    def _decode_block(self, header: bytes) -> bytes:
        if len(header) < _LZ4_BLOCK_HEADER.size:
            raise OSError("Truncated LZ4 block header")
        magic, token, compressed_len, raw_len, _ = _LZ4_BLOCK_HEADER.unpack(header)
        method = token & 0xF0
        # The low nibble of the token bounds the block size.
        max_len = 1 << (10 + (token & 0x0F))
        if magic != _LZ4_BLOCK_MAGIC or method not in (_LZ4_METHOD_RAW, _LZ4_METHOD_LZ4):
            raise OSError("Invalid LZ4 block header")
        if not (0 <= raw_len <= max_len and 0 <= compressed_len <= max_len):
            raise OSError("Invalid LZ4 block length")
        if method == _LZ4_METHOD_RAW and compressed_len != raw_len:
            raise OSError("Invalid LZ4 block length")
        data = self._read_up_to(compressed_len)
        if len(data) < compressed_len:
            raise OSError("Truncated LZ4 block")
        if method == _LZ4_METHOD_RAW or raw_len == 0:
            return data
        return pa.decompress(data, decompressed_size=raw_len, codec="lz4_raw", asbytes=True)

    def _read_up_to(self, size: int) -> bytes:
        chunks = []
        while size > 0:
            chunk = self._source.read(size)
            if not chunk:
                break
            chunks.append(chunk)
            size -= len(chunk)
        return b"".join(chunks)


def _classify_suffix(path: CspPath) -> str:
    name = path.base_name().lower()
    dot = name.rfind(".")
    if dot < 0:
        return ""
    return name[dot:]


@contextlib.contextmanager
def open_event_log_stream(path: CspPath) -> Iterator[Iterator[str]]:
    suffix = _classify_suffix(path)
    if suffix not in _SUPPORTED_SUFFIXES:
        raise UnsupportedCompressionError(
            f"File suffix '{suffix}' is not supported. "
            "Supported: plain, .inprogress, .gz, .lz4, .zstd, .zst."
        )

    try:
        if suffix in _LZ4_BLOCK_SUFFIXES:
            # PyArrow would auto-detect ``.lz4`` as the LZ4 frame format.
            byte_stream = path.fs_obj.open_input_stream(path.no_scheme, compression=None)
        else:
            byte_stream = path.open_input_stream()
    except Exception as exc:
        raise EventLogReadError(f"Failed to open event log {path}: {exc}") from exc

    close_stack = contextlib.ExitStack()
    close_stack.callback(byte_stream.close)
    try:
        if suffix in _ZSTD_MANUAL_SUFFIXES:
            # Decompress ``.zstd`` ourselves; PyArrow does not handle it.
            dctx = zstd.ZstdDecompressor()
            decompressed: io.RawIOBase = dctx.stream_reader(byte_stream)
            close_stack.callback(decompressed.close)
        elif suffix in _LZ4_BLOCK_SUFFIXES:
            decompressed = io.BufferedReader(_Lz4BlockReader(byte_stream))
            close_stack.callback(decompressed.close)
        else:
            # Plain text, or already decompressed by PyArrow.
            decompressed = byte_stream

        text = io.TextIOWrapper(decompressed, encoding="utf-8", errors="replace", newline="")
        close_stack.callback(text.close)

        def line_iter() -> Iterator[str]:
            # One event per line; strip the trailing newline and leave
            # empty lines for the caller to skip.
            for raw in text:
                yield raw.rstrip("\r\n")

        try:
            yield line_iter()
        except OSError as exc:
            # Only reclassify real I/O failures; let caller-side logic
            # errors bubble up untouched.
            raise EventLogReadError(f"Error reading event log {path}: {exc}") from exc
    finally:
        close_stack.close()
