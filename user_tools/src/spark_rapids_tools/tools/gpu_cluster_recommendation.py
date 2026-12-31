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

"""Estimate a smaller GPU worker count for the observed CPU application duration."""

import numpy as np
import pandas as pd

from spark_rapids_tools.enums import QualGpuClusterReshapeType

_WORKERS = 'Recommended Num Worker Nodes'
_SHAPE = 'Recommended Cluster Shape'
_SPEEDUP = 'Estimated GPU Speedup'
_CPU_TIME = 'App Duration'
_GPU_TIME = 'Estimated GPU Duration'


def recommend_gpu_workers(apps: pd.DataFrame,
                          mode: QualGpuClusterReshapeType,
                          specs: dict) -> pd.DataFrame:
    """Apply JOB or CLUSTER sizing before cluster inference and speedup categorization.

    Use the original qualification sizing model and its platform overrides. Only reduce the
    baseline GPU target if a finite speedup and a positive worker count are available. A
    missing prediction must not authorize a reduction for a shared cluster.
    """
    if mode == QualGpuClusterReshapeType.MATCH or not {_WORKERS, _SPEEDUP, _CPU_TIME, _GPU_TIME}.issubset(apps):
        return apps
    workers = pd.to_numeric(apps[_WORKERS], errors='coerce').astype(float)
    workers = workers.where(np.isfinite(workers) & workers.gt(0) & workers.mod(1).eq(0))
    if workers.isna().all():
        return apps

    speedup = pd.to_numeric(apps[_SPEEDUP], errors='coerce').astype(float)
    duration = pd.to_numeric(apps[_CPU_TIME], errors='coerce').astype(float)
    valid = np.isfinite(speedup) & speedup.gt(1) & np.isfinite(duration) & duration.gt(0)
    if 'wasPredicted' in apps:
        valid &= apps['wasPredicted'].eq(True).fillna(False)

    factor = specs.get('gpuScaleFactor', 0.8)
    minimum = specs.get('minWorkerNodes', 2)
    count = np.minimum(workers, np.ceil(workers * factor / speedup.where(valid)).clip(lower=minimum))
    count = count.fillna(workers)
    if mode == QualGpuClusterReshapeType.CLUSTER:
        # Different worker types or baseline sizes need separate recommendations. This
        # prevents an unrelated larger cluster from increasing a smaller target.
        keys = [workers] + [apps[key] for key in ('Recommended Worker Node Type', 'Recommended Num GPUs Per Node')
                            if key in apps]
        count = count.groupby(keys, dropna=False).transform('max')

    result = apps.copy()
    result[_SHAPE] = count.astype('Int64')
    reduced = count.lt(workers)
    if reduced.any():
        result.loc[reduced, _WORKERS] = count[reduced].astype(int)
        if {'Recommended Num Executors', 'Recommended Num GPUs Per Node'}.issubset(apps):
            # Qualification places at most one executor per GPU.
            capacity = count * apps['Recommended Num GPUs Per Node']
            shrink = reduced & capacity.gt(0) & capacity.lt(apps['Recommended Num Executors'])
            result.loc[shrink, 'Recommended Num Executors'] = capacity[shrink].astype(int)
        # Scaling applies only when changing the count. Retain the model estimates otherwise.
        resized_ms = np.ceil(duration[reduced] * factor * workers[reduced] / (speedup[reduced] * count[reduced]))
        result.loc[reduced, _GPU_TIME] = resized_ms.astype('int64')
        result[_SPEEDUP] = speedup
        result.loc[reduced, _SPEEDUP] = duration[reduced] / resized_ms
        if 'Estimated GPU Time Saved' in result:
            result.loc[reduced, 'Estimated GPU Time Saved'] = duration[reduced] - resized_ms
    return result
