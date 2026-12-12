# Copyright (c) 2025-2026, NVIDIA CORPORATION.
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
"""
Config module for Qualx, controlled by environment variables.

Environment variables:
- QUALX_CACHE_DIR: cache directory for saving Profiler output.
- QUALX_DATA_DIR: data directory containing eventlogs, primarily used in dataset JSON files.
- QUALX_DIR: root directory for Qualx execution, primarily used in dataset JSON files to locate
    dataset-specific plugins.
- QUALX_LABEL: targeted label column for XGBoost model.
- SPARK_RAPIDS_TOOLS_JAR: path to the cuDF plugin tools JAR file.
"""
from typing import Type
from spark_rapids_pytools.common.utilities import Utils
from spark_rapids_tools.tools.qualx.qualx_config import QualxConfig


_config = None


def default_config_path() -> str:
    """Get the path to the default config: resources/qualx-conf.yaml."""
    return str(Utils.resource_path('qualx-conf.yaml'))


def get_config(path: str = None, *, cls: Type[QualxConfig] = QualxConfig, reload: bool = False) -> QualxConfig:
    """
    Get the config, loading on the first call, on reload, or when given a path other than the loaded one.
    Featurizers, modifiers, and calibrations derived from the config are also reloaded when the config changes.

    Note: The process-global config cache is not thread-safe and assumes at most one active config/prediction
    per process at a time.
    """
    global _config  # pylint: disable=global-statement

    path_changed = _config is not None and path is not None and str(path) != str(_config.file_path)
    if _config is None or reload or path_changed:
        config_path = path if path else default_config_path()
        _config = cls.load_from_file(config_path)
        if _config is None:
            raise ValueError(f'Failed to load Qualx configuration from: {config_path}')
    return _config


def get_cache_dir() -> str:
    """Get cache directory to save Profiler output."""
    return get_config().cache_dir


def get_label() -> str:
    """Get targeted label column for XGBoost model."""
    return get_config().label
