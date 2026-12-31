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

"""Tests for reading qualification wrapper summaries."""

from pathlib import Path

from spark_rapids_tools.api_v1 import QualWrapper
from .test_api_base import APITestBase


class TestQualWrapperSummary(APITestBase):
    """Check the summary schema using the public report reader."""

    def test_grouped_sql_df_duration(self):
        """Averaging two applications can produce a fractional millisecond."""
        summary = Path(self.wrapper_output) / 'qualification_summary.csv'
        summary.write_text(
            'App Name,App ID,SQL DF Duration\n'
            f'TestApp,{self.sample_app_id_1},100.50\n',
            encoding='utf-8')

        result = QualWrapper(self.wrapper_output).csv('qualWrapperCSVSummary').load()
        self.assertTrue(result.success)
        self.assertEqual(result.data['SQL DF Duration'].tolist(), [100.5])
