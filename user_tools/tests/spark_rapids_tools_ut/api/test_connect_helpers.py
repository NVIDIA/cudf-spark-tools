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

"""Tests for generic artifact-path lookups and Connect-specific helpers."""

from spark_rapids_tools.api_v1 import ProfCore, ProfWrapper
from .test_api_base import ProfilerAPITestBase


class TestConnectHelpers(ProfilerAPITestBase):
    """Verifies listing and reading Connect statement sidecars."""

    def setUp(self):
        super().setUp()
        for core_output in (self.prof_output, self.prof_wrapper_core_output):
            self.write_app_artifact(core_output, 'connect_statements/op-1.txt', 'SELECT 1')
            self.write_app_artifact(core_output, 'connect_statements/op-2.txt', 'SELECT 2')
        self.write_app_artifact(self.prof_output, 'secret.txt', 'SECRET')

    def test_get_connect_statements_dir_returns_per_app_path(self):
        handler = ProfCore(self.prof_output)
        path = handler.get_connect_statements_dir(self.sample_app_id)
        self.assertIsNotNone(path)
        self.assertEqual(path.base_name(), 'connect_statements')

    def test_get_per_app_table_path_returns_connect_directory_path(self):
        handler = ProfCore(self.prof_output)
        path = handler.get_per_app_table_path('connectStatements', self.sample_app_id)
        self.assertIsNotNone(path)
        self.assertEqual(path.base_name(), 'connect_statements')
        self.assertTrue(str(path).endswith(f'/{self.sample_app_id}/connect_statements'))

    def test_get_table_path_resolves_nested_core_artifacts_from_wrapper(self):
        handler = ProfWrapper(self.prof_wrapper_output)
        status_path = handler.get_table_path('coreCSVStatus')
        stmt_dir = handler.get_per_app_table_path('connectStatements', self.sample_app_id)
        self.assertIsNotNone(status_path)
        self.assertIsNotNone(stmt_dir)
        self.assertTrue(str(status_path).endswith('/rapids_4_spark_profile/profiling_status.csv'))
        self.assertTrue(str(stmt_dir).endswith(
            f'/rapids_4_spark_profile/{self.sample_app_id}/connect_statements'))

    def test_load_connect_statement_from_wrapper(self):
        handler = ProfWrapper(self.prof_wrapper_output)
        self.assertEqual(handler.load_connect_statement(self.sample_app_id, 'op-1'), 'SELECT 1')

    def test_list_connect_statement_ops_returns_sorted_operation_ids(self):
        handler = ProfCore(self.prof_output)
        ops = handler.list_connect_statement_ops(self.sample_app_id)
        self.assertEqual(ops, ['op-1', 'op-2'])

    def test_load_connect_statement_reads_file(self):
        handler = ProfCore(self.prof_output)
        text = handler.load_connect_statement(self.sample_app_id, 'op-2')
        self.assertEqual(text, 'SELECT 2')

    def test_load_connect_statement_missing_returns_none(self):
        handler = ProfCore(self.prof_output)
        self.assertIsNone(handler.load_connect_statement(self.sample_app_id, 'missing-op'))
        self.assertIsNone(handler.load_connect_statement('missing-app', 'op-1'))

    def test_load_connect_statement_sanitizes_operation_id_before_reading(self):
        handler = ProfCore(self.prof_output)
        self.assertIsNone(handler.load_connect_statement(self.sample_app_id, '../secret'))
