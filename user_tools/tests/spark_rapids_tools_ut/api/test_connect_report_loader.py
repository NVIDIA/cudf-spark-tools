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

"""Smoke tests for Connect report discovery through YAML catalogs."""

from spark_rapids_tools.api_v1 import ProfCore, QualCore
from .test_api_base import APITestBase, ProfilerAPITestBase


class TestConnectReportLoader(ProfilerAPITestBase):
    """Verifies connectReport is discoverable from profiler results."""

    def test_prof_core_registers_connect_tables(self):
        handler = ProfCore(self.prof_output).handler

        for label in ('connectSessions', 'connectOperations', 'connectStatements'):
            self.assertIn(label, handler.tbl_reader_map)
            self.assertTrue(handler.is_per_app_tbl(label))

        reader = handler.get_reader_by_tbl('connectStatements')
        self.assertIsNotNone(reader)
        self.assertEqual(reader.report_id, 'connectReport')


class TestQualConnectReportLoader(APITestBase):
    """Verifies connectReport is discoverable from qualification results."""

    def test_qual_core_registers_connect_tables_under_raw_metrics(self):
        handler = QualCore(self.core_output).handler

        for label in ('connectSessions', 'connectOperations', 'connectStatements'):
            self.assertIn(label, handler.tbl_reader_map)
            self.assertTrue(handler.is_per_app_tbl(label))

        reader = handler.get_reader_by_tbl('connectStatements')
        self.assertIsNotNone(reader)
        self.assertEqual(reader.report_id, 'connectReport')
        self.assertTrue(str(reader.out_path).endswith('/raw_metrics'))
