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

"""Test the default qualx featurizer (SQL/app aggregation and data source loading)."""

import os
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import pytest  # pylint: disable=import-error

from spark_rapids_tools.api_v1.report_loader import ReportLoader
from spark_rapids_tools.tools.qualx.config import get_config
from spark_rapids_tools.tools.qualx.featurizers.default import DS_KEY_COLS, DS_METRIC_COLS, extract_raw_features
from spark_rapids_tools.tools.qualx.util import get_abs_path, load_plugin
from ..conftest import SparkRapidsToolsUT

# the task metrics that the profiler sums over the tasks of a job or a stage
SUM_METRICS = [
    'duration',
    'diskBytesSpilled',
    'memoryBytesSpilled',
    'input_bytesRead',
    'output_bytesWritten',
    'sr_localBytesRead',
    'sr_remoteBytesRead',
    'sr_remoteBytesReadToDisk',
    'sr_totalBytesRead',
    'sw_bytesWritten',
    'executorCPUTime',
    'executorDeserializeCPUTime',
    'executorDeserializeTime',
    'executorRunTime',
    'jvmGCTime',
    'sr_fetchWaitTime',
    'sw_writeTime',
    'input_recordsRead',
    'output_recordsWritten',
    'resultSerializationTime',
    'sr_localBlocksFetched',
    'sr_remoteBlocksFetched',
    'sw_recordsWritten',
]

# the attributes of an app, which are the same in each of its rows
APP_ATTRIBUTES = {
    'appDuration': 500000,
    'startTime': 1,
    'sparkRuntime': 'SPARK',
    'sparkVersion': '3.5.0',
    'pluginEnabled': False,
    'resourceProfileId': 0,
    'numExecutors': 8,
    'executorCores': 16,
    'maxMem': 1,
    'maxOnHeapMem': 1,
    'maxOffHeapMem': 0,
    'executorMemory': 64,
    'numGpusPerExecutor': 0,
    'executorOffHeap': 0,
    'taskCpu': 1.0,
    'taskGpu': 0.0,
}

# the operators of the nodes of each SQL of an app: a scan is named with its table, and a SQL can repeat an operator
SQL_OPS = [
    ['Scan parquet db.sales', 'Filter', 'Project'],
    ['Scan parquet db.items', 'Filter', 'Filter', 'Exchange', 'SortMergeJoin'],
    ['HashAggregate', 'Exchange', 'HashAggregate'],
    ['Scan parquet db.sales', 'Project', 'Exchange'],
]
# the number of the SQLs above that have each operator
SQL_OPS_COUNTS = {
    'sqlOp_Scan parquet': 3,
    'sqlOp_Filter': 2,
    'sqlOp_Project': 2,
    'sqlOp_Exchange': 3,
    'sqlOp_SortMergeJoin': 1,
    'sqlOp_HashAggregate': 1,
}

# synthetic CSV test constants for data_source_information loading
DS_FEATURES = ['scan_bw'] + DS_METRIC_COLS
SQL_IDS = [0, 1]
TASK_METRICS = [
    'diskBytesSpilled_sum', 'duration_sum', 'executorCPUTime_sum', 'executorDeserializeCPUTime_sum',
    'executorDeserializeTime_sum', 'executorRunTime_sum', 'input_bytesRead_sum', 'jvmGCTime_sum',
    'memoryBytesSpilled_sum', 'output_bytesWritten_sum', 'sr_fetchWaitTime_sum', 'sr_localBytesRead_sum',
    'sr_remoteBytesRead_sum', 'sr_remoteBytesReadToDisk_sum', 'sr_totalBytesRead_sum', 'sw_bytesWritten_sum',
    'sw_writeTime_sum'
]
# sqlID 0 has two scan nodes: (sqlID, nodeId, scan_time, data_size, decode_time)
SCANS = [(0, 3, 10, 100, 5), (0, 4, 30, 300, 7)]
SCAN_SQL0 = {'scan_bw': 400 / 40, 'scan_time': 40.0, 'decode_time': 12.0, 'data_size': 400.0}
NO_SCAN = dict.fromkeys(DS_FEATURES, 0.0)


def make_app(
    rng: np.random.Generator,
    app_id: str,
    sql_ops: Sequence[Sequence[str]],
    *,
    with_cache: bool = False,
    with_support: bool = False,
    zero_metrics: Sequence[str] = (),
) -> Dict[str, pd.DataFrame]:
    """The tables that the featurizer loads for an app: its SQLs, their jobs, operators, data sources and failed
    tasks.

    The app has one SQL for each list of operators in sql_ops. It also has jobs that belong to no SQL, with the
    sqlID -1, and the jobs of one more SQL that is not in the app table, as when the loader drops a failed SQL.
    with_cache adds the cache metrics of a Databricks app to each SQL. with_support marks each row of task metrics
    as supported or not, as when the rows are the stages of a SQL. zero_metrics are summed metrics that are zero
    in every job.
    """
    num_sqls = len(sql_ops)
    jobs, ops, data_sources, failed_tasks, sqls = [], [], [], [], []
    for sql_id in [-1] + list(range(num_sqls + 1)):
        for job_index in range(int(rng.integers(2, 5))):
            job = {
                'appId': app_id,
                'appName': 'app',
                'sqlID': sql_id,
                'hasSqlID': sql_id != -1,
                'numTasks_sum': int(rng.integers(1, 400)),
                'jobStartTime_min': int(rng.integers(1, 10**6)),
                'duration_min': float(rng.integers(1, 50)),
                'duration_max': float(rng.integers(50, 9000)),
                'duration_mean': float(rng.integers(50, 900)),
                'peakExecutionMemory_max': int(rng.integers(1, 10**9)),
                'resultSize_max': int(rng.integers(1, 10**5)),
            }
            for metric in SUM_METRICS:
                # some totals of a job are zero, but not its task time
                is_zero = metric in zero_metrics or (metric != 'duration' and rng.random() < 0.15)
                job[f'{metric}_sum'] = 0 if is_zero else int(rng.integers(1, 10**9))
            if with_support:
                # each SQL has supported and unsupported rows
                job['Exec Is Supported'] = job_index % 2 == 0
            jobs.append(job)

    for sql_id, node_names in enumerate(sql_ops):
        for node_id, node_name in enumerate(node_names):
            ops.append({'appId': app_id, 'sqlID': sql_id, 'nodeID': node_id, 'nodeName': node_name,
                        'metricType': 'sum', 'max': 0, 'name': 'number of output rows', 'total': 1})
        if with_cache:
            for name in ['cache hits size', 'cache misses size']:
                # the sizes are over and under the bytes that the jobs of a SQL read
                ops.append({'appId': app_id, 'sqlID': sql_id, 'nodeID': 0, 'nodeName': node_names[0],
                            'metricType': 'size', 'max': 0, 'name': name, 'total': int(rng.integers(1, 10**9))})
        for _ in range(int(rng.integers(1, 3))):
            scan_time = 0 if 'scan_time' in zero_metrics else int(rng.integers(1, 10**4))
            data_sources.append({'appId': app_id, 'sqlID': sql_id, 'data_size': int(rng.integers(1, 10**9)),
                                 'scan_time': scan_time, 'decode_time': int(rng.integers(0, 10**4))})
        if sql_id % 2 == 0:
            failed_tasks.append({'appName': 'app', 'appId': app_id, 'sqlID': sql_id,
                                 'failed_tasks': int(rng.integers(1, 9))})
        sqls.append({'appId': app_id, 'sqlID': sql_id, 'Duration': int(rng.integers(100, 10**5)),
                     'description': f'query {sql_id}', **APP_ATTRIBUTES})

    failed_tasks_tbl = pd.DataFrame(failed_tasks, columns=['appName', 'appId', 'sqlID', 'failed_tasks'])
    return {
        'app_tbl': pd.DataFrame(sqls),
        'ops_tbl': pd.DataFrame(ops),
        'job_stage_agg_tbl': pd.DataFrame(jobs),
        'wholestage_tbl': pd.DataFrame(),
        'ds_tbl': pd.DataFrame(data_sources),
        'failed_tasks_tbl': failed_tasks_tbl.astype({'sqlID': int, 'failed_tasks': int}),
    }


def make_apps(seed: int = 0, **kwargs) -> Dict[str, Dict[str, pd.DataFrame]]:
    """The tables of three apps, by app: of one SQL, of the four SQLs of SQL_OPS, and of twelve SQLs."""
    rng = np.random.default_rng(seed)
    many_sql_ops = [SQL_OPS[i % len(SQL_OPS)][:1 + i % 3] for i in range(12)]
    return {
        'app-one': make_app(rng, 'app-one', SQL_OPS[:1], **kwargs),
        'app-four': make_app(rng, 'app-four', SQL_OPS, **kwargs),
        'app-twelve': make_app(rng, 'app-twelve', many_sql_ops, **kwargs),
    }


def sql_jobs(app_tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The rows of task metrics that belong to the SQLs of an app's table."""
    jobs = app_tables['job_stage_agg_tbl']
    return jobs[jobs['sqlID'].isin(app_tables['app_tbl']['sqlID'])]


def ratio(numerator: float, denominator: float) -> float:
    """A ratio as the featurizer derives one: zero where it is undefined."""
    return numerator / denominator if denominator else 0.0


def _rows(**cols) -> pd.DataFrame:
    """One row per sqlID; callables receive the sqlID."""
    return pd.DataFrame([{k: v(sql_id) if callable(v) else v for k, v in cols.items()} for sql_id in SQL_IDS])


def _write_app(root: str, app_id: str, ds_mode: str, edit=None) -> list:
    """Write minimal profiler CSVs for one app (one job, stage and plan node per SQL); return its toc rows.

    edit, when given, is called with the dict of tables (name -> DataFrame) before they are written.
    ds_mode controls data_source_information.csv: 'absent', 'zero_byte', 'header_only', 'scans', 'malformed'
    (missing scan_time), 'unparseable' (a row with extra fields) or 'truncated' (a row missing decode_time).
    """
    metrics = {col: 10 for col in TASK_METRICS}
    tables = {
        'application_information': pd.DataFrame([{
            'appName': 'app', 'appId': app_id, 'startTime': 1000, 'sparkRuntime': 'SPARK',
            'sparkVersion': '3.5.1', 'pluginEnabled': False}]),
        'executor_information': pd.DataFrame([{
            'resourceProfileId': 0, 'numExecutors': 2, 'executorCores': 4, 'maxMem': 1024, 'maxOnHeapMem': 1024,
            'maxOffHeapMem': 0, 'executorMemory': 2048, 'numGpusPerExecutor': 0, 'executorOffHeap': 0,
            'taskCpu': 1.0, 'taskGpu': 0.0}]),
        'sql_duration_and_executor_cpu_time_percent': _rows(**{
            'App ID': app_id, 'sqlID': lambda s: s, 'App Duration': 60000, 'Potential Problems': '',
            'Contains Dataset or RDD Op': False}),
        'sql_level_aggregated_task_metrics': _rows(
            appID=app_id, sqlID=lambda s: s, description=lambda s: f'query {s}', Duration=5000, **metrics),
        'sql_to_stage_information': _rows(**{'sqlID': lambda s: s, 'jobID': lambda s: s, 'stageId': lambda s: s,
                                             'SQL Nodes(IDs)': 'Project(1)'}),
        'job_information': _rows(jobID=lambda s: s, sqlID=lambda s: s, startTime=2000),
        'sql_plan_metrics_for_application': _rows(
            sqlID=lambda s: s, nodeID=1, nodeName='Project', name='number of output rows', max=1, total=4,
            metricType='sum', stageIds=str),
        'job_level_aggregated_task_metrics': _rows(jobId=lambda s: s, numTasks=4, Duration=4000, **metrics),
        'stage_level_aggregated_task_metrics': _rows(stageId=lambda s: s, numTasks=4, Duration=4000, **metrics),
    }
    if ds_mode in ('scans', 'malformed'):
        tables['data_source_information'] = pd.DataFrame(
            SCANS, columns=['sqlID', 'nodeId', 'scan_time', 'data_size', 'decode_time']).assign(format='Parquet')
        if ds_mode == 'malformed':
            tables['data_source_information'] = tables['data_source_information'].drop(columns=['scan_time'])
    elif ds_mode == 'header_only':
        tables['data_source_information'] = pd.DataFrame(columns=['sqlID', 'scan_time', 'data_size', 'decode_time'])

    if edit is not None:
        edit(tables)

    app_dir = os.path.join(root, app_id.strip())
    os.makedirs(app_dir)
    paths = {name: os.path.join(app_dir, f'{name}.csv') for name in tables}
    for name, tbl in tables.items():
        tbl.to_csv(paths[name], index=False)
    header = 'sqlID,scan_time,data_size,decode_time\n0,10,100,5\n'
    raw_ds = {'zero_byte': '', 'unparseable': header + '1,10,100,5,EXTRA,FIELD\n', 'truncated': header + '1,10,100\n'}
    if ds_mode in raw_ds:
        paths['data_source_information'] = os.path.join(app_dir, 'data_source_information.csv')
        with open(paths['data_source_information'], 'w', encoding='utf-8') as f:
            f.write(raw_ds[ds_mode])
    return [{'filepath': p, 'ds_name': 'test', 'appId': app_id, 'table_name': n} for n, p in paths.items()]


def _extract(tmp_path, apps: dict, qualtool_filter: str = None, level: str = 'sql', edit=None) -> pd.DataFrame:
    toc = pd.DataFrame([row for app_id, mode in apps.items()
                        for row in _write_app(str(tmp_path), app_id, mode, edit=edit)])
    node_level_supp = None
    if qualtool_filter == 'stage':
        # the qualification path: every plan node (nodeID 1) is supported
        node_level_supp = pd.DataFrame([{'App ID': app_id.strip(), 'SQL ID': sql_id, 'SQL Node Id': 1,
                                         'Exec Is Supported': True} for app_id in apps for sql_id in SQL_IDS])
    return extract_raw_features(toc, node_level_supp=node_level_supp, qualtool_filter=qualtool_filter, level=level)


def _ds_features(features: pd.DataFrame) -> dict:
    """Data source features keyed by (appId, sqlID), after checking they are unique per key and finite numbers."""
    assert not features.duplicated(DS_KEY_COLS).any()
    for col in DS_FEATURES:
        assert pd.api.types.is_numeric_dtype(features[col]), col
        assert np.isfinite(features[col].to_numpy(dtype=float)).all(), col
    return {(row.appId, row.sqlID): {col: float(getattr(row, col)) for col in DS_FEATURES}
            for row in features.itertuples()}


def _drop_table_for(app_id: str, table: str):
    """Return an edit hook that removes one table from the CSVs written for the given app only."""
    def edit(tables):
        if tables['application_information']['appId'].iloc[0] == app_id:
            del tables[table]
    return edit


@pytest.fixture(name='default')
def _default():
    """The default featurizer, as the config loads it."""
    get_config(reload=True)
    return load_plugin(get_abs_path('default.py', 'featurizers'))


@pytest.fixture(name='featurize')
def _featurize(default, monkeypatch):
    """Extract the raw features of apps from their tables, in place of the profiler's CSV files."""
    def featurize(apps: Dict[str, Dict[str, pd.DataFrame]], level: Optional[str] = None,
                  qualtool_filter: Optional[str] = None) -> pd.DataFrame:
        def load_csv_files(toc, app_id, **_):  # pylint: disable=unused-argument
            return {name: table.copy() for name, table in apps[app_id].items()}

        monkeypatch.setattr(default, 'load_csv_files', load_csv_files)
        toc = pd.DataFrame({'appId': list(apps)})
        # the featurizer checks that there is support information, and reads it from the tables
        node_level_supp = pd.DataFrame() if qualtool_filter == 'stage' else None
        level_args = {'level': level} if level else {}
        features = default.extract_raw_features(toc, node_level_supp, qualtool_filter, **level_args)
        return features.reset_index(drop=True)

    return featurize


@pytest.mark.filterwarnings('error::FutureWarning')
class TestDefaultFeaturizer(SparkRapidsToolsUT):
    """Test class for the default featurizer"""

    def test_sql_level(self, featurize, default):
        """Test that there is one row per SQL by default, with the features of the SQL"""
        apps = make_apps()
        sql_df = featurize(apps)
        pd.testing.assert_frame_equal(featurize(apps, level='sql'), sql_df)

        num_sqls = {'app-one': 1, 'app-four': 4, 'app-twelve': 12}
        assert sql_df.groupby('appId', sort=False).size().to_dict() == num_sqls
        for app_id, app_tables in apps.items():
            app_rows = sql_df[sql_df['appId'] == app_id]
            assert sorted(app_rows['sqlID']) == list(range(num_sqls[app_id]))
            assert sorted(app_rows['description']) == sorted(f'query {i}' for i in range(num_sqls[app_id]))
            jobs = sql_jobs(app_tables)
            for _, row in app_rows.iterrows():
                totals = jobs[jobs['sqlID'] == row['sqlID']].sum(numeric_only=True)
                assert row['numTasks_sum'] == totals['numTasks_sum']
                assert row['duration_sum'] == totals['duration_sum']
                assert row['duration_mean'] == pytest.approx(totals['duration_sum'] / totals['numTasks_sum'])
                assert row['input_bytesRead_mean'] == pytest.approx(
                    totals['input_bytesRead_sum'] / totals['numTasks_sum'])
                assert row['sw_bytesWrittenRatio'] == pytest.approx(
                    ratio(totals['sw_bytesWritten_sum'], totals['input_bytesRead_sum']))
                assert row['jvmGCTime_mean'] == pytest.approx(totals['jvmGCTime_sum'] / totals['numTasks_sum'])
        # an operator is a flag of the SQL, however many of its nodes have the operator
        ops_cols = [col for col in sql_df.columns if col.startswith('sqlOp_')]
        assert set(ops_cols) == set(SQL_OPS_COUNTS)
        assert set(np.unique(sql_df[ops_cols].to_numpy())) == {0, 1}
        assert (sql_df['cache_hit_ratio'] == 0.0).all()
        assert 'fraction_supported' not in sql_df
        # the sums that the features are derived from are not features
        assert not {f'{name}_sum' for name in default.BYTE_FEATURES + default.TIME_FEATURES} & set(sql_df.columns)

    def test_app_level_rows(self, featurize):
        """Test that there is one row per app at the app level, with the columns of the SQL-level rows"""
        apps = make_apps()
        sql_df = featurize(apps)
        app_df = featurize(apps, level='app')

        # one row per app, in the order of the SQL-level rows
        assert app_df['appId'].tolist() == ['app-four', 'app-one', 'app-twelve']
        assert app_df['appId'].tolist() == sql_df['appId'].unique().tolist()
        # an app-level row describes no single SQL
        assert app_df['sqlID'].tolist() == [-1, -1, -1]
        assert app_df['description'].tolist() == ['', '', '']
        assert app_df['appName'].tolist() == ['app', 'app', 'app']
        assert app_df['hasSqlID'].tolist() == [True, True, True]
        # the columns are those of the SQL-level rows, in their order and with their types
        assert app_df.columns.tolist() == sql_df.columns.tolist()
        assert app_df.dtypes.to_dict() == sql_df.dtypes.to_dict()
        assert not app_df.isna().any(axis=None)

        # the attributes of an app are those of each of its SQLs
        for name, value in APP_ATTRIBUTES.items():
            if name != 'startTime':
                assert (app_df[name] == value).all()

        # the app of one SQL has the features of its SQL
        one_sql = sql_df[sql_df['appId'] == 'app-one'].reset_index(drop=True)
        one_app = app_df[app_df['appId'] == 'app-one'].reset_index(drop=True)
        pd.testing.assert_frame_equal(one_app.drop(columns=['sqlID', 'description']),
                                      one_sql.drop(columns=['sqlID', 'description']))

    def test_app_level_totals(self, featurize):
        """Test that the totals of an app are the sums, minima and maxima over its SQL rows"""
        apps = make_apps()
        sql_rows = featurize(apps).groupby('appId', sort=False)
        app_df = featurize(apps, level='app').set_index('appId')

        reducers = {'sum': 0, 'min': 0, 'max': 0}
        for col in app_df.columns:
            reducer = col.rsplit('_', 1)[-1]
            if reducer in reducers:
                reducers[reducer] += 1
                expected = sql_rows[col].agg(reducer)
                pd.testing.assert_series_equal(app_df[col], expected, check_dtype=False)
        # the sums of the task and record counts, and the minima and maxima of the task metrics
        assert reducers == {'sum': 8, 'min': 2, 'max': 3}
        for col in ['Duration', 'failed_tasks', 'scan_time', 'decode_time', 'data_size']:
            pd.testing.assert_series_equal(app_df[col], sql_rows[col].sum(), check_dtype=False)

        # and so the totals of the app's jobs that belong to its SQLs
        for app_id, app_tables in apps.items():
            app, jobs = app_df.loc[app_id], sql_jobs(app_tables)
            for col in ['numTasks_sum', 'duration_sum', 'input_recordsRead_sum', 'sw_recordsWritten_sum']:
                assert app[col] == jobs[col].sum()
            assert app['duration_min'] == jobs['duration_min'].min()
            assert app['duration_max'] == jobs['duration_max'].max()
            assert app['jobStartTime_min'] == jobs['jobStartTime_min'].min()
            assert app['peakExecutionMemory_max'] == jobs['peakExecutionMemory_max'].max()
            assert app['resultSize_max'] == jobs['resultSize_max'].max()
            assert app['Duration'] == app_tables['app_tbl']['Duration'].sum()
            assert app['failed_tasks'] == app_tables['failed_tasks_tbl']['failed_tasks'].sum()
            for col in ['scan_time', 'decode_time', 'data_size']:
                assert app[col] == app_tables['ds_tbl'][col].sum()

    def test_app_level_operators(self, featurize):
        """Test that an operator of an app is the number of its SQLs that have the operator"""
        apps = make_apps()
        sql_df = featurize(apps)
        app_df = featurize(apps, level='app').set_index('appId')

        ops_cols = [col for col in app_df.columns if col.startswith('sqlOp_')]
        assert set(ops_cols) == set(SQL_OPS_COUNTS)
        assert app_df.loc['app-four', ops_cols].to_dict() == SQL_OPS_COUNTS
        assert app_df.loc['app-one', ops_cols].to_dict() == {
            **dict.fromkeys(SQL_OPS_COUNTS, 0), 'sqlOp_Scan parquet': 1, 'sqlOp_Filter': 1, 'sqlOp_Project': 1}
        pd.testing.assert_frame_equal(app_df[ops_cols], sql_df.groupby('appId', sort=False)[ops_cols].sum())
        for app_id, app_tables in apps.items():
            # the operator of a scan is named without its table
            nodes = app_tables['ops_tbl'].assign(
                op=app_tables['ops_tbl']['nodeName'].str.replace(r'^(Scan parquet) .*', r'\1', regex=True))
            expected = nodes.groupby('op')['sqlID'].nunique()
            for op, num_sqls in expected.items():
                assert app_df.loc[app_id, f'sqlOp_{op}'] == num_sqls

    def test_app_level_derived_features(self, featurize, default):
        """Test that the means, ratios and bandwidths of an app are derived from the totals of the app"""
        apps = make_apps()
        sql_df = featurize(apps)
        app_df = featurize(apps, level='app').set_index('appId')

        for app_id, app_tables in apps.items():
            app, totals = app_df.loc[app_id], sql_jobs(app_tables).sum(numeric_only=True)
            num_tasks, input_bytes = totals['numTasks_sum'], totals['input_bytesRead_sum']
            assert app['input_bytesRead_mean'] == pytest.approx(input_bytes / num_tasks)
            for name in default.BYTE_FEATURES:
                assert app[f'{name}_mean'] == pytest.approx(totals[f'{name}_sum'] / num_tasks)
                assert app[f'{name}Ratio'] == pytest.approx(ratio(totals[f'{name}_sum'], input_bytes))
            for name in default.TIME_FEATURES:
                assert app[f'{name}_mean'] == pytest.approx(totals[f'{name}_sum'] / num_tasks)
            assert app['duration_mean'] == pytest.approx(totals['duration_sum'] / num_tasks)
            assert app['duration_ratio'] == pytest.approx(
                totals['duration_sum'] / app_tables['app_tbl']['Duration'].sum())
            assert app['failed_tasks_ratio'] == pytest.approx(
                app_tables['failed_tasks_tbl']['failed_tasks'].sum() / num_tasks)
            assert app['scan_bw'] == pytest.approx(
                app_tables['ds_tbl']['data_size'].sum() / app_tables['ds_tbl']['scan_time'].sum())
            assert app['shuffle_read_bw'] == pytest.approx(
                ratio(totals['sr_totalBytesRead_sum'], totals['sr_fetchWaitTime_sum']))
            assert app['shuffle_write_bw'] == pytest.approx(
                ratio(totals['sw_bytesWritten_sum'], totals['sw_writeTime_sum']))
            assert app['cache_hit_ratio'] == 0.0

        # a feature that is derived from the totals of an app is not the mean of the feature over its SQLs
        many = app_df.drop(index='app-one')
        sql_means = sql_df.groupby('appId', sort=False).mean(numeric_only=True).drop(index='app-one')
        for col in ['input_bytesRead_mean', 'sw_bytesWrittenRatio', 'jvmGCTime_mean', 'duration_ratio', 'scan_bw']:
            assert not np.isclose(many[col], sql_means[col], rtol=1e-3).any()

    def test_app_level_zero_totals(self, featurize, default):
        """Test that the features of an app are zero where its totals leave them undefined"""
        apps = make_apps(zero_metrics=['input_bytesRead', 'sr_fetchWaitTime', 'sw_writeTime', 'scan_time'])
        app_df = featurize(apps, level='app')

        assert not app_df.isna().any(axis=None)
        zero_cols = [f'{name}Ratio' for name in default.BYTE_FEATURES]
        zero_cols += ['input_bytesRead_mean', 'sr_fetchWaitTime_mean', 'sw_writeTime_mean', 'shuffle_read_bw',
                      'shuffle_write_bw', 'scan_bw', 'scan_time']
        assert (app_df[zero_cols] == 0).all(axis=None)
        # the other totals of the same features are not zero
        many = app_df[app_df['appId'] == 'app-twelve']
        assert (many[['sr_totalBytesRead_mean', 'sw_bytesWritten_mean', 'data_size']] > 0).all(axis=None)

    def test_app_level_excludes_jobs_outside_sqls(self, featurize):
        """Test that the jobs that belong to no SQL, or to a SQL that is not in the app table, do not contribute to
        the features of the app"""
        apps = make_apps()
        only_sql_jobs = {
            app_id: {**app_tables, 'job_stage_agg_tbl': sql_jobs(app_tables)} for app_id, app_tables in apps.items()
        }
        for app_id, app_tables in apps.items():
            other_sql_ids = set(app_tables['job_stage_agg_tbl']['sqlID']) - set(app_tables['app_tbl']['sqlID'])
            assert other_sql_ids == {-1, len(app_tables['app_tbl'])}
            assert len(only_sql_jobs[app_id]['job_stage_agg_tbl']) < len(app_tables['job_stage_agg_tbl'])

        app_df = featurize(apps, level='app')
        expected = featurize(only_sql_jobs, level='app')

        pd.testing.assert_frame_equal(app_df, expected)

    def test_app_level_cache_hit_ratio(self, featurize):
        """Test that the cache hit ratio of an app is of the total cache sizes of its SQLs, and that the bytes read
        are corrected with the cache sizes of each SQL"""
        apps = make_apps(with_cache=True)
        sql_df = featurize(apps)
        app_df = featurize(apps, level='app')
        assert app_df.columns.tolist() == sql_df.columns.tolist()
        assert app_df.dtypes.to_dict() == sql_df.dtypes.to_dict()
        sql_df = sql_df.set_index(['appId', 'sqlID'])
        app_df = app_df.set_index('appId')

        num_corrected = 0
        for app_id, app_tables in apps.items():
            ops = app_tables['ops_tbl']
            hits = ops[ops['name'] == 'cache hits size'].groupby('sqlID')['total'].sum()
            misses = ops[ops['name'] == 'cache misses size'].groupby('sqlID')['total'].sum()
            app = app_df.loc[app_id]
            assert app['cache_hit_ratio'] == pytest.approx(hits.sum() / (hits.sum() + misses.sum()))
            # the ratio of each SQL
            for sql_id in hits.index:
                assert sql_df.loc[(app_id, sql_id), 'cache_hit_ratio'] == pytest.approx(
                    hits[sql_id] / (hits[sql_id] + misses[sql_id]))

            # each SQL read at least as many bytes as it looked up in the cache
            jobs = sql_jobs(app_tables)
            read = jobs.groupby('sqlID')['input_bytesRead_sum'].sum()
            corrected = np.maximum(read, hits + misses)
            num_corrected += (corrected > read).sum()
            assert app['input_bytesRead_mean'] == pytest.approx(corrected.sum() / jobs['numTasks_sum'].sum())
            assert app['sw_bytesWrittenRatio'] == pytest.approx(jobs['sw_bytesWritten_sum'].sum() / corrected.sum())
            assert app['input_bytesReadRatio'] == 1.0
        # some SQLs are corrected, and some are not
        assert 0 < num_corrected < len(sql_df)

    def test_app_level_fraction_supported(self, featurize):
        """Test that the supported fraction of an app is of the task time of the stages of its SQLs, when the
        featurizer is given the stage filter. load_profiles gives it the filter 'none' at the app level."""
        apps = make_apps(with_support=True)
        sql_df = featurize(apps, qualtool_filter='stage')
        app_df = featurize(apps, level='app', qualtool_filter='stage')
        assert app_df.columns.tolist() == sql_df.columns.tolist()
        assert app_df.dtypes.to_dict() == sql_df.dtypes.to_dict()
        sql_df = sql_df.set_index(['appId', 'sqlID'])
        app_df = app_df.set_index('appId')

        for app_id, app_tables in apps.items():
            stages = sql_jobs(app_tables)
            supported = stages[stages['Exec Is Supported']]
            assert 0 < len(supported) < len(stages)
            assert app_df.loc[app_id, 'fraction_supported'] == pytest.approx(
                supported['duration_sum'].sum() / stages['duration_sum'].sum())
            # the fraction of each SQL
            for sql_id, sql_stages in stages.groupby('sqlID'):
                sql_supported = sql_stages[sql_stages['Exec Is Supported']]
                assert sql_df.loc[(app_id, sql_id), 'fraction_supported'] == pytest.approx(
                    ratio(sql_supported['duration_sum'].sum(), sql_stages['duration_sum'].sum()))
        assert app_df['fraction_supported'].between(0.0, 1.0, inclusive='neither').all()

    def test_reduce_to_app(self, default):
        """Test that each total is reduced by the function in its name, and that a column without one is an error"""
        sql_totals = pd.DataFrame({
            'appId': ['app1', 'app1', 'app2', 'app1'],
            'appName': ['app', 'app', 'app', 'app'],
            'sqlID': [0, 1, 0, 2],
            'description': ['query 0', 'query 1', 'query 0', 'query 2'],
            'numTasks_sum': [10, 20, 5, 30],
            'duration_sum': [100, 500, 70, 300],
            'duration_min': [3.0, 1.0, 7.0, 2.0],
            'duration_max': [30.0, 90.0, 20.0, 50.0],
            'duration_mean': [10.0, 25.0, 14.0, 10.0],
            'sqlOp_Filter': [1, 0, 1, 1],
            'sqlOp_Scan parquet': [0, 0, 1, 0],
            'Duration': [1000, 2000, 400, 3000],
            'failed_tasks': [0.0, 2.0, 0.0, 1.0],
            'scan_time': [5, 6, 7, 8],
            'decode_time': [1, 0, 2, 3],
            'data_size': [100, 200, 300, 400],
            'cacheHitsSize_sum': [10.0, np.nan, 5.0, 30.0],
            'hasSqlID': [True, True, True, True],
            'appDuration': [9000, 9000, 800, 9000],
            'executorCores': [16, 16, 8, 16],
        })
        app_cols = ['appId', 'sqlID', 'Duration', 'description', 'appDuration', 'executorCores']

        app_totals = default._reduce_to_app(sql_totals, app_cols)  # pylint: disable=protected-access

        expected = pd.DataFrame({
            'appId': ['app1', 'app2'],
            'appName': ['app', 'app'],
            'numTasks_sum': [60, 5],
            'duration_sum': [900, 70],
            'duration_min': [1.0, 7.0],
            'duration_max': [90.0, 20.0],
            'sqlOp_Filter': [2, 1],
            'sqlOp_Scan parquet': [0, 1],
            'Duration': [6000, 400],
            'failed_tasks': [3.0, 0.0],
            'scan_time': [19, 7],
            'decode_time': [4, 2],
            'data_size': [700, 300],
            'cacheHitsSize_sum': [40.0, 5.0],
            'hasSqlID': [True, True],
            'appDuration': [9000, 800],
            'executorCores': [16, 8],
            'sqlID': [-1, -1],
            'description': ['', ''],
        })
        pd.testing.assert_frame_equal(app_totals, expected)

        # a column that is neither a total nor an attribute of the app
        for col in ['input_bytesRead_avg', 'executorRunTime_mean', 'stageIds', 'duration_ratio']:
            with pytest.raises(ValueError, match=f'No app-level reducer for the column {col}'):
                default._reduce_to_app(sql_totals.assign(**{col: 1.0}), app_cols)  # pylint: disable=protected-access

    def test_unknown_mean_column_ignored_at_both_levels(self, featurize):
        """An extra *_mean column from the profiler is ignored at both SQL and app levels instead of
        being averaged across unequal groups or raising in _reduce_to_app."""
        apps = make_apps()
        with_extra_mean = {
            app_id: {
                **tables,
                'job_stage_agg_tbl': tables['job_stage_agg_tbl'].assign(peakExecutionMemory_mean=123.0),
            }
            for app_id, tables in apps.items()
        }
        for level in ['sql', 'app']:
            expected = featurize(apps, level=level)
            actual = featurize(with_extra_mean, level=level)
            assert 'peakExecutionMemory_mean' not in actual.columns
            pd.testing.assert_frame_equal(actual, expected)

    def test_invalid_level(self, featurize):
        apps = make_apps()
        for level in ['stage', 'job', 'App']:
            with pytest.raises(ValueError, match="level must be 'sql' or 'app'"):
                featurize(apps, level=level)


@pytest.mark.filterwarnings('error::FutureWarning')
class TestDefaultFeaturizerDataSource(SparkRapidsToolsUT):
    """Test data source features produced by extract_raw_features using small synthetic profiler CSVs."""

    @pytest.fixture(autouse=True)
    def reload_config(self, monkeypatch):
        # Restore the previous cached config along with any environment changes.
        monkeypatch.setattr('spark_rapids_tools.tools.qualx.config._config', None)
        get_config(reload=True)

    @pytest.mark.parametrize('plugin', ['rapids-4-spark_2.12-25.08.0', 'cudf-spark_2.13-26.10.0-SNAPSHOT'])
    def test_plugin_and_cudf_jar_versions(self, tmp_path, default, plugin):
        def add_jars(tables):
            tables['rapids_accelerator_jar_and_cudf_jar'] = pd.DataFrame({'Rapids4Spark jars': [
                '/jars/cudf-25.08.0-cuda12.jar', f'/jars/com.nvidia_{plugin}.jar',
                'cudf-spark-private_2.13-26.10.0.jar', 'cudf-spark-jni-26.10.0.jar',
                'rapids-4-spark-benchmarks_2.12-0.4.0.jar',
            ]})

        toc = pd.DataFrame(_write_app(str(tmp_path), 'app-1', 'absent', edit=add_jars))
        app = default.load_csv_files(toc, 'app-1', None, None, None)['app_tbl'].iloc[0]
        assert app['rapids4sparkVersion'] == plugin
        assert app['cudfVersion'] == 'cudf-25.08.0-cuda12'
        assert app['bmRunnerVersion'] == 'rapids-4-spark-benchmarks_2.12-0.4.0'

    def test_data_source_columns_match_core_report(self):
        # guards against an upstream rename/removal of a column the featurizer aggregates
        # (appId is added by the featurizer, it is not a data_source_information column)
        table = ReportLoader().report_defs['coreRawMetrics'].get_table_defs()['coreRawDataSourceInformationCSV']
        report_columns = {col.name for col in table.columns}
        required = (set(DS_KEY_COLS) - {'appId'}) | set(DS_METRIC_COLS)
        assert required <= report_columns, f'missing from core report: {required - report_columns}'

    def test_reduce_to_app_handles_core_job_stage_columns(self, tmp_path):
        """Verify app-level extraction handles every column defined in the core job/stage task metrics reports."""
        report_tables = ReportLoader().report_defs['coreRawMetrics'].get_table_defs()
        job_cols = [col.name for col in report_tables['coreRawJobLevelAggregatedTaskMetricsCSV'].columns]
        stage_cols = [col.name for col in report_tables['coreRawStageLevelAggregatedTaskMetricsCSV'].columns]

        def use_core_report_columns(tables):
            for table_name, cols in (
                ('job_level_aggregated_task_metrics', job_cols),
                ('stage_level_aggregated_task_metrics', stage_cols),
            ):
                tbl = tables[table_name]
                for col in cols:
                    if col not in tbl.columns:
                        tbl[col] = 10
                tables[table_name] = tbl[cols]

        features = _extract(tmp_path, {'app-1': 'scans'}, level='app', edit=use_core_report_columns)
        assert list(features['appId']) == ['app-1']
        assert list(features['sqlID']) == [-1]

    @pytest.mark.parametrize('qualtool_filter', [None, 'stage'])
    @pytest.mark.parametrize('level', ['sql', 'app'])
    def test_apps_without_data_source_rows(self, tmp_path, qualtool_filter, level):
        # no app in the batch has scans: previously failed with KeyError: 'appId'
        apps = {'app-1': 'absent', 'app-2': 'zero_byte', 'app-3': 'header_only'}
        features = _ds_features(_extract(tmp_path, apps, qualtool_filter, level=level))
        expected_sql_ids = SQL_IDS if level == 'sql' else [-1]
        assert features == {(app_id, sql_id): NO_SCAN for app_id in apps for sql_id in expected_sql_ids}

    @pytest.mark.parametrize('scan_first', [True, False])
    def test_mixed_scan_and_no_scan_apps(self, tmp_path, scan_first):
        apps = {'app-scan': 'scans', 'app-noscan': 'header_only'}
        if not scan_first:
            apps = dict(reversed(apps.items()))
        features = _ds_features(_extract(tmp_path, apps))
        assert features == {
            ('app-scan', 0): SCAN_SQL0, ('app-scan', 1): NO_SCAN,
            ('app-noscan', 0): NO_SCAN, ('app-noscan', 1): NO_SCAN,
        }

    @pytest.mark.parametrize('bad_mode', ['malformed', 'unparseable', 'truncated'])
    def test_bad_data_source_file_falls_back(self, tmp_path, caplog, bad_mode):
        # a bad data_source_information.csv makes its app fall back to 1.0 instead of getting zero scan features
        features = _ds_features(_extract(tmp_path / 'mixed', {'app-bad': bad_mode, 'app-noscan': 'absent'}))
        assert features == {('app-noscan', sql_id): NO_SCAN for sql_id in SQL_IDS}
        assert _extract(tmp_path / 'alone', {'app-bad': bad_mode}).empty
        fallbacks = [r.getMessage() for r in caplog.records if 'Predicted speedup will be 1.0' in r.getMessage()]
        assert len(fallbacks) == 2
        assert all('for app-bad. Reason:' in msg and 'data_source_information' in msg for msg in fallbacks)
        if bad_mode == 'unparseable':
            assert all('Expected 4 fields in line 3, saw 6' in msg for msg in fallbacks)

    def test_missing_app_info_falls_back_per_app(self, tmp_path, caplog):
        # previously KeyError: 'appId' for the whole batch
        features = _extract(tmp_path, {'app-ok': 'absent', 'app-bad': 'absent'},
                            edit=_drop_table_for('app-bad', 'application_information'))
        assert set(features['appId']) == {'app-ok'}
        assert any('app-bad' in r.getMessage() and 'application_information' in r.getMessage()
                   for r in caplog.records)

    def test_header_only_app_info_falls_back_per_app(self, tmp_path):
        # previously IndexError at app_info['appId'].iloc[0]
        def edit(tables):
            tables['application_information'] = tables['application_information'].iloc[0:0]

        features = _extract(tmp_path, {'app-ok': 'absent'})
        assert set(features['appId']) == {'app-ok'}
        assert _extract(tmp_path / 'bad', {'app-bad': 'absent'}, edit=edit).empty

    def test_empty_failure_reason_is_not_aborted(self, tmp_path):
        # previously ValueError: Cannot mask with non-boolean array containing NA / NaN values
        def edit(tables):
            tables['failed_jobs'] = pd.DataFrame([
                {'jobID': 0, 'jobResult': 'JobFailed', 'failureReason': None},
                {'jobID': 1, 'jobResult': 'JobFailed', 'failureReason': 'Job aborted due to stage failure'}])

        features = _extract(tmp_path, {'app-1': 'absent'}, edit=edit)
        # sqlID 1 belongs to the aborted job and is dropped, sqlID 0 has an empty reason and stays
        assert list(features['sqlID']) == [0]

    def test_all_empty_failure_reasons_are_not_aborted(self, tmp_path):
        # an all-empty column is read back from csv as float NaN, where .str raises AttributeError
        def edit(tables):
            tables['failed_jobs'] = pd.DataFrame([
                {'jobID': 0, 'jobResult': 'JobFailed', 'failureReason': None},
                {'jobID': 1, 'jobResult': 'JobFailed', 'failureReason': None}])

        features = _extract(tmp_path, {'app-1': 'absent'}, edit=edit)
        assert set(features['appId']) == {'app-1'}
        assert list(features['sqlID']) == [0, 1]

    def test_failed_tasks_without_sql_to_stage(self, tmp_path):
        # previously KeyError on sql_to_stage[['stageId', 'sqlID']]
        def edit(tables):
            tables['failed_tasks'] = pd.DataFrame([{'stageId': 0, 'attempt': 1}])
            del tables['sql_to_stage_information']

        features = _extract(tmp_path, {'app-1': 'absent'}, edit=edit)
        assert set(features['appId']) == {'app-1'}
        assert (features['failed_tasks'] == 0).all()

    @pytest.mark.parametrize('label, qualtool_filter', [(None, None), (None, 'stage'), ('duration_sum', None)])
    @pytest.mark.parametrize('padded_tables', [
        ('application_information',), ('sql_level_aggregated_task_metrics',),
        ('sql_duration_and_executor_cpu_time_percent',),
        ('application_information', 'sql_level_aggregated_task_metrics', 'sql_duration_and_executor_cpu_time_percent')])
    def test_app_id_with_whitespace(self, tmp_path, monkeypatch, label, qualtool_filter, padded_tables):
        # an appId padded with spaces must join with the tables that were already stripped
        if label:
            monkeypatch.setenv('QUALX_LABEL', label)
            get_config(reload=True)
        padded = ' app-1 '

        def edit(tables):
            id_columns = {'application_information': 'appId', 'sql_level_aggregated_task_metrics': 'appID',
                          'sql_duration_and_executor_cpu_time_percent': 'App ID'}
            for table in padded_tables:
                tables[table][id_columns[table]] = padded
            tables['failed_tasks'] = pd.DataFrame([{'stageId': 0, 'attempt': 0}, {'stageId': 0, 'attempt': 1}])
            tables['data_source_information'] = pd.DataFrame(
                SCANS, columns=['sqlID', 'nodeId', 'scan_time', 'data_size', 'decode_time']).assign(format='Parquet')

        features = _extract(tmp_path, {'app-1': 'absent'}, qualtool_filter, edit=edit)
        assert set(features['appId']) == {'app-1'}
        by_sql = features.set_index('sqlID')
        assert by_sql.loc[0, 'failed_tasks'] == 2
        assert by_sql.loc[0, 'scan_time'] == 40.0
        assert features['appDuration'].notna().all()

    @pytest.mark.parametrize('level', ['sql', 'app'])
    def test_deduplicates_multi_row_executor_info(self, tmp_path, level):
        """Multiple executor_information rows must not duplicate SQL rows or double-count app-level metrics."""
        single = _extract(tmp_path / 'single', {'app-1': 'scans'}, level=level)

        def add_second_exec_profile(tables):
            second = tables['executor_information'].copy()
            second['resourceProfileId'] = 1
            second['numExecutors'] = 4
            tables['executor_information'] = pd.concat(
                [tables['executor_information'], second], ignore_index=True
            )

        multi = _extract(tmp_path / 'multi', {'app-1': 'scans'}, level=level, edit=add_second_exec_profile)

        pd.testing.assert_frame_equal(multi, single)
