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

"""Tests for the optional qualification worker count recommendation."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from spark_rapids_tools.enums import QualGpuClusterReshapeType as Mode
from spark_rapids_tools.tools.gpu_cluster_recommendation import recommend_gpu_workers


def _apps():
    return pd.DataFrame({
        'App ID': ['slow', 'fast', 'other'],
        'App Duration': [1000, 1000, 1000],
        'Estimated GPU Duration': [500, 250, 250],
        'Estimated GPU Speedup': [2., 4., 4.],
        'Estimated GPU Time Saved': [500, 750, 750],
        'Recommended Worker Node Type': ['g5', 'g5', 'g6'],
        'Recommended Num Worker Nodes': [8, 8, 8],
        'Recommended Num GPUs Per Node': [2, 2, 2],
        'Recommended Num Executors': [16, 16, 16],
    })


def test_match_preserves_qualification_output():
    apps = _apps()
    pd.testing.assert_frame_equal(recommend_gpu_workers(apps, Mode.MATCH, {}), _apps())


def test_job_sizes_individual_apps_and_updates_estimates():
    apps = _apps()
    result = recommend_gpu_workers(apps, Mode.JOB, {})
    # The original scaling factor is 0.8. Round up to whole workers.
    assert result['Recommended Cluster Shape'].tolist() == [4, 2, 2]
    assert result['Recommended Num Worker Nodes'].tolist() == [4, 2, 2]
    assert result['Recommended Num Executors'].tolist() == [8, 4, 4]
    assert result['Estimated GPU Duration'].tolist() == [800, 800, 800]
    assert result['Estimated GPU Speedup'].tolist() == [1.25, 1.25, 1.25]
    assert result['Estimated GPU Time Saved'].tolist() == [200, 200, 200]
    pd.testing.assert_frame_equal(apps, _apps())


def test_cluster_uses_largest_required_count_per_worker_shape():
    result = recommend_gpu_workers(_apps(), Mode.CLUSTER, {})
    assert result['Recommended Cluster Shape'].tolist() == [4, 4, 2]
    assert result['Estimated GPU Duration'].tolist() == [800, 400, 800]
    assert result['Estimated GPU Speedup'].tolist() == [1.25, 2.5, 1.25]


def test_platform_minimum_and_factor_never_upsize_a_small_cluster():
    apps = _apps()
    apps.loc[2, 'Recommended Num Worker Nodes'] = 1
    result = recommend_gpu_workers(apps, Mode.JOB, {'minWorkerNodes': 3, 'gpuScaleFactor': 1.0})
    assert result['Recommended Cluster Shape'].tolist() == [4, 3, 1]
    assert result['Estimated GPU Duration'].tolist() == [1000, 667, 250]
    assert result['Estimated GPU Speedup'].iloc[2] == 4.


@pytest.mark.parametrize('speedup', [None, np.inf, 0, -1, 1])
def test_missing_or_non_beneficial_predictions_keep_shared_count(speedup):
    apps = _apps()
    apps.loc[0, 'Estimated GPU Speedup'] = speedup
    result = recommend_gpu_workers(apps, Mode.CLUSTER, {})
    assert result['Recommended Cluster Shape'].tolist() == [8, 8, 2]
    assert result['Estimated GPU Duration'].tolist() == [500, 250, 800]


def test_fallback_prediction_does_not_authorize_a_reduction():
    apps = _apps()
    apps['wasPredicted'] = [False, True, True]
    result = recommend_gpu_workers(apps, Mode.JOB, {})
    assert result['Recommended Cluster Shape'].tolist() == [8, 2, 2]
    assert result['Estimated GPU Duration'].tolist() == [500, 800, 800]


def test_missing_or_nonpositive_target_worker_count_is_not_invented():
    apps = _apps()
    apps['Recommended Num Worker Nodes'] = [None, -1, 0]
    pd.testing.assert_frame_equal(recommend_gpu_workers(apps, Mode.JOB, {}), apps)
    apps.drop(columns=['Recommended Num Worker Nodes'], inplace=True)
    pd.testing.assert_frame_equal(recommend_gpu_workers(apps, Mode.JOB, {}), apps)


def test_summary_round_trip_includes_only_requested_worker_counts(tmp_path):
    # Load the packaged configuration and exercise both the summary projection and report reader.
    # pylint: disable=import-outside-toplevel,protected-access
    from spark_rapids_pytools.rapids.qualification import Qualification
    from spark_rapids_tools.api_v1 import QualWrapper
    from spark_rapids_tools.utils.propmanager import AbstractPropContainer

    config = Path(__file__).resolve().parents[3] / 'src/spark_rapids_pytools/resources/qualification-conf.yaml'
    qual = SimpleNamespace(ctxt=AbstractPropContainer.load_from_file(str(config)))
    apps = _apps()
    apps['App Name'] = apps['App ID']
    for mode in (Mode.MATCH, Mode.JOB):
        sized = recommend_gpu_workers(apps, mode, {})
        summary = Qualification._Qualification__remap_columns_and_prune(qual, sized)
        summary.to_csv(tmp_path / 'qualification_summary.csv', index=False, float_format='%.2f')
        report = QualWrapper(str(tmp_path)).csv('qualWrapperCSVSummary').load()
        assert report.success
        if mode == Mode.MATCH:
            assert 'Recommended Cluster Shape' not in report.data
        else:
            assert report.data['Recommended Cluster Shape'].tolist() == [4, 2, 2]
            assert report.data['Estimated GPU Duration'].tolist() == [800, 800, 800]
