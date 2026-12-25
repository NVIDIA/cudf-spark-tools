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

"""Qualification wrapper output when prediction or statistics generation fails."""

from unittest.mock import Mock

import pandas as pd
import pytest  # pylint: disable=import-error

from spark_rapids_pytools.cloud_api.onprem import OnPremPlatform
from spark_rapids_pytools.common.utilities import Utils
from spark_rapids_pytools.rapids import qualification
from spark_rapids_pytools.rapids.tool_ctxt import ToolContext
from spark_rapids_tools.enums import CspEnv


@pytest.fixture(name='qual_tool')
def qualification_with_core_output(tmp_path, monkeypatch):
    """Run the Python reporting path on one app without launching Spark."""
    core = tmp_path / 'qual_core_output'
    metrics = core / 'qual_metrics' / 'app1'
    metrics.mkdir(parents=True)
    (core / 'status.csv').write_text(
        'Event Log,Status,App ID,Attempt ID,App Name,Description\n'
        'eventlog,SUCCESS,app1,0,Example,done\n', encoding='utf-8')
    (core / 'apps_summary.csv').write_text(
        'App ID,App Name,App Duration,SQL Stage Durations Sum,Total Core Seconds\n'
        'app1,Example,1000,900,8\n', encoding='utf-8')
    # The missing operator name and missing stages in #1456 must not drop valid statistics.
    (metrics / 'execs.csv').write_text(
        'SQL ID,SQL Node Id,Exec Name,Exec Stages,Exec Is Supported,Action\n'
        '0,1,Filter,1:2,True,NONE\n'
        '0,2,,1,False,Triage\n'
        '0,3,Project,,True,NONE\n', encoding='utf-8')
    (metrics / 'stages.csv').write_text(
        'Stage ID,Stage Task Duration,Unsupported Task Duration\n'
        '1,400,0\n2,500,0\n', encoding='utf-8')
    (metrics / 'unsupported_operators.csv').write_text(
        'SQL ID,Stage ID,Unsupported Operator,Action,Unsupported Type,Stage Duration,App Duration\n', encoding='utf-8')
    raw = core / 'raw_metrics' / 'app1'
    raw.mkdir(parents=True)
    (raw / 'application_information.csv').write_text('appId,sparkRuntime\napp1,Spark\n', encoding='utf-8')
    (raw / 'stage_level_aggregated_task_metrics.csv').write_text(
        'stageId,memoryBytesSpilled_sum\n1,0\n2,0\n', encoding='utf-8')
    (raw / 'sql_to_stage_information.csv').write_text(
        'stageId,SQL Nodes(IDs)\n1,Filter(1)\n2,Filter(1)\n', encoding='utf-8')

    monkeypatch.setenv('RAPIDS_USER_TOOLS_CACHE_FOLDER', str(tmp_path / 'cache'))
    tool = qualification.Qualification(platform_type=CspEnv.ONPREM)
    tool.ctxt = ToolContext(str(Utils.resource_path('qualification-conf.yaml')),
                            name=tool.name, platform_cls=OnPremPlatform)
    tool.ctxt.set_local('outputFolder', str(tmp_path))
    tool.ctxt.set_ctxt('estimationModelArgs', {'xgboostEnabled': True, 'customModelFile': None, 'qualxConfig': None})
    return tool


@pytest.mark.parametrize('error', [None, ValueError('invalid features')], ids=['empty', 'exception'])
def test_prediction_fallback_keeps_statistics(qual_tool, tmp_path, monkeypatch, caplog, error):
    """Both empty and failed predictions fall back, but only an exception should log a model failure."""
    predict = Mock(return_value=pd.DataFrame(), side_effect=error)
    monkeypatch.setattr(qualification, 'predict', predict)
    qual_tool._process_output()  # pylint: disable=protected-access

    predict.assert_called_once()
    failures = [msg for msg in caplog.messages if 'Failed to execute the prediction model' in msg]
    if error is None:
        assert not failures
    else:
        assert len(failures) == 1
        assert str(error) in failures[0]

    summary = pd.read_csv(tmp_path / 'qualification_summary.csv')
    assert summary['App ID'].tolist() == ['app1']
    assert summary['Estimated GPU Speedup'].tolist() == [1.0]
    assert summary['Estimated GPU Duration'].tolist() == [1000]
    assert summary['Not Recommended Reason'].tolist() == ['No GPU speedup prediction available']

    stats = pd.read_csv(tmp_path / 'qualification_statistics.csv')
    assert stats['Operator'].tolist() == ['Filter']
    assert stats['Count'].tolist() == [2]
    assert stats['Stage Task Exec Duration(s)'].tolist() == [0.9]


def test_statistics_failure_keeps_predictions(qual_tool, tmp_path, monkeypatch, caplog):
    """An error writing the optional statistics report must not discard successful predictions."""
    predictions = pd.DataFrame({'appId': ['app1'], 'speedup': [2.0], 'appDuration_pred': [500]})
    monkeypatch.setattr(qualification, 'predict', Mock(return_value=predictions))
    monkeypatch.setattr(qualification.SparkQualificationStats, 'report_qualification_stats',
                        Mock(side_effect=OSError('cannot write statistics')))

    qual_tool._process_output()  # pylint: disable=protected-access

    assert 'Failed to generate the statistics report: cannot write statistics' in caplog.messages
    assert not (tmp_path / 'qualification_statistics.csv').exists()
    summary = pd.read_csv(tmp_path / 'qualification_summary.csv')
    assert summary['App ID'].tolist() == ['app1']
    assert summary['Estimated GPU Speedup'].tolist() == [2.0]
    assert summary['Estimated GPU Duration'].tolist() == [500]
