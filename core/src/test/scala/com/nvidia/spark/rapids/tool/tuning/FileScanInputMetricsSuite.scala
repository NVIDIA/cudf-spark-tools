/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids.tool.tuning

import scala.collection.mutable

import com.nvidia.spark.rapids.tool.{AppSummaryInfoBaseProvider, EventLogPathProcessor,
  PlatformFactory, PlatformNames, ToolTestUtils}
import com.nvidia.spark.rapids.tool.analysis.AggRawMetricsResult
import com.nvidia.spark.rapids.tool.profiling.{ApplicationSummaryInfo, CollectInformation,
  DataSourceProfileResult, DriverAccumCase, ProfileArgs, PySparkMemoryEvidence,
  ShuffleInputProvenance, ShuffleStageInputAnalysis, SingleAppSummaryInfoProvider,
  SQLExecutionInfoClass, StageAggTaskMetricsProfileResult}
import com.nvidia.spark.rapids.tool.tuning.config.TuningConfiguration
import com.nvidia.spark.rapids.tool.tuning.plugins.iceberg.IcebergSplitSizeRule
import com.nvidia.spark.rapids.tool.views.RawMetricProfilerView

import org.apache.spark.scheduler.SparkListenerEvent
import org.apache.spark.sql.rapids.tool.{AccumToStageRetriever, AppBase}
import org.apache.spark.sql.rapids.tool.plangraph.{SparkPlanGraph, SparkPlanGraphNode,
  SQLPlanMetric, ToolsPlanGraph}
import org.apache.spark.sql.rapids.tool.profiling.ApplicationInfo
import org.apache.spark.sql.rapids.tool.util.{PropertiesLoader, RapidsToolsConfUtil}

class FileScanInputMetricsSuite extends ProfilingAutoTunerSuiteBase {
  private val oneMiB = 1024L * 1024L

  private case class GraphNodeSpec(
      id: Long,
      name: String,
      desc: String,
      stageId: Int,
      metricType: String = "sum")

  private def buildGraph(specs: Seq[GraphNodeSpec]): ToolsPlanGraph = {
    val accumIdToStage = specs.map(spec => (1000L + spec.id) -> spec.stageId).toMap
    val nodes = specs.map { spec =>
      new SparkPlanGraphNode(
        spec.id,
        spec.name,
        spec.desc,
        Seq(SQLPlanMetric("number of output rows", 1000L + spec.id, spec.metricType)))
    }
    val retriever = new AccumToStageRetriever {
      override def getStageIDsFromAccumIds(accumIds: Seq[Long]): Set[Int] = {
        accumIds.flatMap(accumIdToStage.get).toSet
      }
    }
    new ToolsPlanGraph(SparkPlanGraph(nodes, Seq.empty), retriever)
  }

  private def dataSource(
      sqlId: Long,
      version: Int,
      nodeId: Long,
      fromFinalPlan: Boolean = true): DataSourceProfileResult = {
    DataSourceProfileResult(
      sqlId, version, nodeId, "Parquet", 0L, 0L, 0L, 0L,
      "file:/input", "", "struct<id:long>", "", "", fromFinalPlan)
  }

  private def stageMetric(
      stageId: Long,
      maxInputBytes: Long,
      numTasks: Int = 1): StageAggTaskMetricsProfileResult = {
    StageAggTaskMetricsProfileResult(
      id = stageId,
      numTasks = numTasks,
      duration = None,
      diskBytesSpilledSum = 0L,
      durationSum = 0L,
      durationMax = 0L,
      durationMin = 0L,
      durationAvg = 0.0,
      executorCPUTimeSum = 0L,
      executorDeserializeCpuTimeSum = 0L,
      executorDeserializeTimeSum = 0L,
      executorRunTimeSum = 0L,
      inputBytesReadSum = maxInputBytes,
      inputBytesReadMax = maxInputBytes,
      inputRecordsReadSum = 0L,
      jvmGCTimeSum = 0L,
      memoryBytesSpilledSum = 0L,
      outputBytesWrittenSum = 0L,
      outputRecordsWrittenSum = 0L,
      peakExecutionMemoryMax = 0L,
      resultSerializationTimeSum = 0L,
      resultSizeMax = 0L,
      srFetchWaitTimeSum = 0L,
      srLocalBlocksFetchedSum = 0L,
      srcLocalBytesReadSum = 0L,
      srRemoteBlocksFetchSum = 0L,
      srRemoteBytesReadSum = 0L,
      srRemoteBytesReadToDiskSum = 0L,
      srTotalBytesReadSum = 0L,
      swBytesWrittenSum = 0L,
      swRecordsWrittenSum = 0L,
      swWriteTimeSum = 0L)
  }

  private def rawMetrics(stages: Seq[StageAggTaskMetricsProfileResult]): AggRawMetricsResult = {
    AggRawMetricsResult(
      jobAggs = Seq.empty,
      stageAggs = stages,
      taskShuffleSkew = Seq.empty,
      sqlAggs = Seq.empty,
      ioAggs = Seq.empty,
      sqlDurAggs = Seq.empty,
      stageDiagnostics = Seq.empty)
  }

  private def appSummary(
      dataSources: Seq[DataSourceProfileResult],
      stages: Seq[StageAggTaskMetricsProfileResult]): ApplicationSummaryInfo = {
    ApplicationSummaryInfo(
      appInfo = Seq.empty,
      dsInfo = dataSources,
      execInfo = Seq.empty,
      jobInfo = Seq.empty,
      rapidsProps = Seq.empty,
      rapidsJar = Seq.empty,
      sqlMetrics = Seq.empty,
      stageMetrics = Seq.empty,
      jobAggMetrics = Seq.empty,
      stageAggMetrics = stages,
      sqlTaskAggMetrics = Seq.empty,
      durAndCpuMet = Seq.empty,
      skewInfo = Seq.empty,
      failedTasks = Seq.empty,
      failedStages = Seq.empty,
      failedJobs = Seq.empty,
      removedBMs = Seq.empty,
      removedExecutors = Seq.empty,
      unsupportedOps = Seq.empty,
      sparkProps = Seq.empty,
      sqlStageInfo = Seq.empty,
      wholeStage = Seq.empty,
      appLogPath = Seq.empty,
      ioMetrics = Seq.empty,
      sysProps = Seq.empty,
      sqlCleanedAlignedIds = Seq.empty,
      sparkRapidsBuildInfo = Seq.empty,
      writeOpsInfo = Seq.empty,
      sqlPlanInfo = Seq.empty)
  }

  private class TestQualProvider(
      dataSources: Seq[DataSourceProfileResult],
      stages: Seq[StageAggTaskMetricsProfileResult],
      graph: Option[ToolsPlanGraph],
      properties: Map[String, String] = Map.empty)
    extends QualAppSummaryInfoProvider(null, None, rawMetrics(stages), dataSources) {
    override protected[tool] def planGraphForSqlVersion(
        sqlId: Long, version: Int): Option[ToolsPlanGraph] = graph
    override def getAllProperties: Map[String, String] = properties
    override def getSparkProperty(propKey: String): Option[String] = properties.get(propKey)
    override def getRapidsProperty(propKey: String): Option[String] = properties.get(propKey)
    override def getSystemProperty(propKey: String): Option[String] = None
    override def getSparkVersion: Option[String] = Some(testSparkVersion)
    override def hasSqlCacheEvidence: Boolean = false
    override def getPySparkMemoryEvidence: Seq[PySparkMemoryEvidence] = Seq.empty
    override def getClassPathEntries: Map[String, String] = Map.empty
  }

  private class TestProfilingProvider(
      dataSources: Seq[DataSourceProfileResult],
      stages: Seq[StageAggTaskMetricsProfileResult],
      graph: Option[ToolsPlanGraph],
      properties: Map[String, String] = Map.empty)
    extends SingleAppSummaryInfoProvider(null, appSummary(dataSources, stages)) {
    override protected[tool] def planGraphForSqlVersion(
        sqlId: Long, version: Int): Option[ToolsPlanGraph] = graph
    override def getAllProperties: Map[String, String] = properties
    override def getSparkProperty(propKey: String): Option[String] = properties.get(propKey)
    override def getRapidsProperty(propKey: String): Option[String] = properties.get(propKey)
    override def getSystemProperty(propKey: String): Option[String] = None
    override def getSparkVersion: Option[String] = Some(testSparkVersion)
    override def hasSqlCacheEvidence: Boolean = false
    override def getPySparkMemoryEvidence: Seq[PySparkMemoryEvidence] = Seq.empty
    override def scanStagesWithGpuOom: Set[Long] = Set.empty
    override def getClassPathEntries: Map[String, String] = Map.empty
    // This stub carries no ApplicationInfo, so the plan analysis it would come from is absent.
    override def getShuffleStageInputAnalysis: ShuffleStageInputAnalysis =
      ShuffleStageInputAnalysis.empty(ShuffleInputProvenance.Measured)
  }

  private def maxInputBytes(
      sources: Seq[DataSourceProfileResult],
      stages: Seq[StageAggTaskMetricsProfileResult],
      graph: (Long, Int) => Option[ToolsPlanGraph]): Option[Double] = {
    FileScanInputMetrics.collect(sources, stages, graph, new TestApp).fileMax
  }

  private def tuner(
      provider: AppSummaryInfoBaseProvider,
      helper: AutoTunerHelper,
      properties: Map[String, String],
      config: Option[TuningConfiguration] = None,
      target: Option[TargetClusterProps] = None): AutoTuner = {
    val platform = PlatformFactory.createInstance(PlatformNames.EMR, target)
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 8,
      execsPerNode = 1,
      numExecs = 2,
      numExecutorNodes = 2,
      sparkProperties = properties,
      systemProperties = Map.empty)
    helper.buildAutoTunerFromProps(provider, platform, userProvidedTuningConfigs = config)
  }

  private def maxPartitionRecommendation(
      provider: AppSummaryInfoBaseProvider,
      helper: AutoTunerHelper,
      properties: Map[String, String]): Option[String] = {
    tuner(provider, helper, properties).getRecommendedProperties()._1
      .find(_.name == "spark.sql.files.maxPartitionBytes")
      .map(_.getTuneValue())
  }

  private class TestApp extends AppBase(None, None) {
    override def processEvent(event: SparkListenerEvent): Boolean = false
  }

  private val splitKey = "spark.sql.iceberg.read.split-size"
  private val mpb = "spark.sql.files.maxPartitionBytes"
  private val metricPrefix = "v2Custom_org.apache.iceberg.spark.source.metrics."
  private val scan = FileScanInputMetrics.IcebergInput(64 * oneMiB, Some(256 * oneMiB), false)
  private val tools = Seq(QualificationAutoTunerHelper, ProfilingAutoTunerHelper)

  private def icebergTuner(
      helper: AutoTunerHelper,
      inputs: FileScanInputMetrics.Inputs,
      settings: Map[String, String] = Map.empty,
      jars: Seq[String] = Nil,
      config: Option[TuningConfiguration] = None,
      target: Option[TargetClusterProps] = None): AutoTuner = {
    val props = Map("spark.master" -> "yarn", "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "2", "spark.executor.memory" -> "16g", mpb -> "256m") ++
      settings
    val paths = jars.map(jar => jar -> "System Classpath").toMap
    val provider = if (helper == QualificationAutoTunerHelper) {
      new TestQualProvider(Nil, Nil, None, props) {
        override lazy val scanInputs = inputs
        override def getClassPathEntries: Map[String, String] = paths
      }
    } else {
      new TestProfilingProvider(Nil, Nil, None, props) {
        override lazy val scanInputs = inputs
        override def getClassPathEntries: Map[String, String] = paths
      }
    }
    tuner(provider, helper, props, config, target)
  }

  private def tune(
      helper: AutoTunerHelper,
      scans: Seq[FileScanInputMetrics.IcebergInput],
      jars: Seq[String] = Seq("iceberg-1.12.0.jar"),
      settings: Map[String, String] = Map.empty,
      skip: Seq[String] = Seq.empty): (Map[String, String], Seq[String]) = {
    val inputs = FileScanInputMetrics.Inputs(None, scans, Set(10L))
    val auto = icebergTuner(helper, inputs, settings, jars)
    val (entries, comments) = auto.getRecommendedProperties(Some(skip),
      showOnlyUpdatedProps = helper == ProfilingAutoTunerHelper)
    val values = entries.map(e => e.name -> e.getTuneValue()).toMap
    assert(!values.contains(mpb))
    val combined = auto.combineSparkProperties(entries).map(e => e.property -> e.value).toMap
    settings.foreach {
      case (k, v) if !values.contains(k) && !skip.contains(k) => assert(combined.get(k).contains(v))
      case _ =>
    }
    (values, comments.map(_.comment).filter(_.contains(splitKey)))
  }

  private val icebergOnly = FileScanInputMetrics.Inputs(None,
    Seq(scan.copy(hasEffectiveSplit = true)), Set(10L))

  test("A scan activates the split rule once even without catalog settings") {
    tools.foreach { helper =>
      val auto = icebergTuner(helper, icebergOnly)
      val entries = auto.getRecommendedProperties()._1
      val rules = auto.pluginManager.getTuningRulesSeq.collect {
        case rule: IcebergSplitSizeRule => rule
      }
      assert(rules.size == 1 && rules.head.applicationCount == 1)
      assert(entries.exists(e => e.name == splitKey && e.getTuneValue() == "536870912"))
    }
  }

  test("A catalog without a scan leaves the split rule inactive") {
    val catalog = Map("spark.sql.catalog.prod" -> "org.apache.iceberg.spark.SparkCatalog")
    val auto = icebergTuner(QualificationAutoTunerHelper,
      FileScanInputMetrics.Inputs(None, Nil, Set.empty), catalog)
    assert(!auto.pluginManager.getTuningRulesSeq.exists(_.isInstanceOf[IcebergSplitSizeRule]))
  }

  Seq("plugin" -> "tuningPlugins: [{name: icebergTuningPlugin, enabled: false}]",
    "rule" -> ("tuningRules: [{name: IcebergSplitSizeRule, " +
      "pluginName: icebergTuningPlugin, enabled: false}]")).foreach { case (kind, overrideYaml) =>
    test(s"Disabling the Iceberg $kind leaves only file scans eligible for MPB") {
      val config = PropertiesLoader[TuningConfiguration]
        .loadFromContent(s"pluginConfigs:\n  $overrideYaml").get
      for (helper <- tools; file <- Seq(None, Some(32.0 * oneMiB))) {
        val auto = icebergTuner(helper, icebergOnly.copy(fileMax = file), config = Some(config))
        val (entries, comments) = auto.getRecommendedProperties()
        assert(!auto.pluginManager.getTuningRulesSeq.exists(_.isInstanceOf[IcebergSplitSizeRule]))
        assert(!entries.exists(_.name == splitKey))
        assert(!comments.exists(_.comment.contains(splitKey)))
        assert(entries.find(_.name == mpb).map(_.getTuneValue()) == file.map(_ => "1g"))
      }
    }
  }

  test("The split rule respects preserved and enforced values") {
    val settings = Map(splitKey -> "268435456")
    val preserve = new TargetClusterProps()
    preserve.sparkProperties.preserve.add(splitKey)
    val enforce = new TargetClusterProps()
    enforce.sparkProperties.enforced.put(splitKey, "134217728")
    val cases = Seq(preserve -> "268435456", enforce -> "134217728")
    for (helper <- tools; (target, expected) <- cases) {
      val auto = icebergTuner(helper, icebergOnly, settings, target = Some(target))
      val (entries, comments) = auto.getRecommendedProperties()
      assert(auto.combineSparkProperties(entries).exists(e =>
        e.property == splitKey && e.value == expected))
      assert(!comments.exists(_.comment.contains("assumed to work")))
    }
  }

  test("Iceberg uses the final driver update for this SQL or its own session split") {
    val app = new TestApp
    val graph = buildGraph(Seq(GraphNodeSpec(10, "BatchScan", "", 10,
      metricPrefix + "EffectiveSplitTargetSize")))
    def read() = FileScanInputMetrics.collect(
      Seq(dataSource(1, 1, 10).copy(format = "unknown")), Seq(stageMetric(10, scan.bytes)),
      (_, _) => Some(graph), app).iceberg.head
    assert(read().split.isEmpty)
    val updates = mutable.ArrayBuffer(DriverAccumCase(1, 1010, 512), DriverAccumCase(1, 1010, 128),
      DriverAccumCase(2, 1010, 32))
    app.driverAccumMap.put(1010, updates)
    assert(read().split.contains(128L) && read().metricOnly)
    app.initialIcebergSplit = Some("256")
    app.mergeModifiedConfigs(Map(splitKey -> "32"))
    assert(read().split.isEmpty)
    assert(FileScanInputMetrics.icebergInput(app, 1, None, 64).split.contains(256L))
    app.sqlIdToInfo.put(1, new SQLExecutionInfoClass(1, None, "", "", 0, None, None,
      hasDatasetOrRDD = false, modifiedConfigs = Map(splitKey -> "128")))
    assert(read().split.contains(128L) && !read().metricOnly)
    assert(FileScanInputMetrics.icebergInput(app, 1, None, 64).split.contains(128L))
    updates += DriverAccumCase(1, 1010, 0)
    assert(read().split.isEmpty)
  }

  test("A mixed job uses each reader's own task input") {
    val app = new TestApp
    app.initialIcebergSplit = Some("268435456")
    val graph = buildGraph(Seq(GraphNodeSpec(10, "GpuBatchScan", "", 10),
      GraphNodeSpec(11, "Scan parquet", "", 11)))
    val result = FileScanInputMetrics.collect(
      Seq(dataSource(1, 1, 10).copy(format = "gpuIceberg"), dataSource(1, 1, 11)),
      Seq(stageMetric(10, scan.bytes), stageMetric(11, 32 * oneMiB)), (_, _) => Some(graph), app)
    assert(result.iceberg == Seq(scan))
    assert(result.fileMax.contains(32.0 * oneMiB))
  }

  test("Shared inputs stay out of MPB and an Iceberg OOM leaves file sizing alone") {
    val graph = buildGraph(Seq(GraphNodeSpec(10, "BatchScan", "", 10, metricPrefix + "NumDeletes"),
      GraphNodeSpec(11, "Scan parquet", "", 10), GraphNodeSpec(12, "Scan parquet", "", 12)))
    val props = Map(mpb -> "256m", "spark.master" -> "yarn", "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "2", "spark.executor.memory" -> "16g")
    val provider = new TestProfilingProvider(Seq(10L, 11L, 12L).map(dataSource(1, 1, _)),
      Seq(stageMetric(10, 512 * oneMiB), stageMetric(12, 192 * oneMiB)), Some(graph), props) {
      override def scanStagesWithGpuOom: Set[Long] = Set(10L)
    }
    assert(provider.scanInputs.iceberg.head.split.isEmpty)
    assert(provider.getMaxFileScanInput.contains(192.0 * oneMiB))
    assert(maxPartitionRecommendation(provider, ProfilingAutoTunerHelper, props).isEmpty)
  }

  test("Without a metric, require one supported version and explain each skip once") {
    val jar = "org.apache.iceberg_iceberg-spark-runtime-3.5_2.12-"
    tools.foreach { helper =>
      def check(jars: String*) = tune(helper, Seq(scan, scan), jars)
      Seq("1.9.2", "1.10.1", "1.11.0", "1.12.0-RC1", "1.12.0-SNAPSHOT").foreach { v =>
        val (values, comments) = check(s"$jar$v.jar")
        assert(!values.contains(splitKey) && comments.size == 1)
        assert(comments.head.endsWith(
          "The session split setting requires Iceberg 1.12.0 or later."))
      }
      Seq("1.12.0", "1.12.1", "1.13.0").foreach { v =>
        val (values, comments) = check(s"/a/$jar$v.jar", s"/b/iceberg-$v.jar")
        assert(values(splitKey) == "536870912" && comments.isEmpty)
      }
      Seq(check("shaded.jar"), check("iceberg-1.11.0.jar", "iceberg-1.12.0.jar")).foreach {
        case (values, comments) => assert(!values.contains(splitKey) && comments.size == 1)
      }
      val unknown = scan.copy(split = None)
      Seq(unknown, scan.copy(split = Some(1L))).foreach { other =>
        val (values, comments) = tune(helper, Seq(scan, other), settings = Map(splitKey -> "12"))
        assert(!values.contains(splitKey) && comments.size == 1)
      }
      val (values, comments) = tune(helper, Seq(unknown),
        settings = Map(splitKey -> "12"), skip = Seq(splitKey))
      assert(!values.contains(splitKey) && comments.isEmpty)
    }
  }

  test("A custom build bypasses only the version check when every scan reports a positive target") {
    val app = new TestApp
    val old = Seq("iceberg-1.11.7.jar")
    val warning = "This Iceberg build reports its split target, so the session split setting " +
      "is assumed to work. Confirm it before relying on this value."
    def read() = FileScanInputMetrics.icebergInput(app, 1, Some(10L), scan.bytes)
    val missing = read()
    val updates = mutable.ArrayBuffer(DriverAccumCase(1, 10, 128 * oneMiB))
    app.driverAccumMap.put(10, updates)
    val metricOnly = read()
    app.initialIcebergSplit = Some((128 * oneMiB).toString)
    val matched = read()
    app.initialIcebergSplit = Some((256 * oneMiB).toString)
    val conflict = read()
    updates += DriverAccumCase(1, 10, 0)
    val cleared = read()

    tools.foreach { helper =>
      Seq(old, Seq.empty[String]).foreach { jars =>
        val (values, comments) = tune(helper, Seq(metricOnly), jars)
        assert(values(splitKey) == "268435456")
        assert(comments.count(_.contains("bypasses adaptive sizing")) == 1)
        assert(comments.count(_.endsWith(warning)) == 1)
        val (matchedValues, matchedComments) = tune(helper, Seq(matched, matched), jars)
        assert(matchedValues(splitKey) == "268435456")
        assert(matchedComments == Seq(s"'$splitKey' $warning"))
      }
      Seq(missing, cleared, scan.copy(split = matched.split)).foreach { unproven =>
        val (values, comments) = tune(helper, Seq(matched, unproven), old)
        assert(!values.contains(splitKey) && comments.exists(_.contains("1.12.0")))
      }
      val (values, comments) = tune(helper, Seq(conflict), old)
      assert(!values.contains(splitKey) && comments.exists(_.contains("No single reliable")))
      val history = Map("spark.rapids.sql.history.scanSplit.enabled" -> " TRUE ",
        "spark.rapids.sql.history.metrics.provider" -> "local")
      val (skipped, reasons) = tune(helper, Seq(matched, matched), old, history)
      assert(!skipped.contains(splitKey))
      assert(reasons == Seq(s"'$splitKey' History-based scan sizing is enabled and may " +
        "override the Iceberg split size."))
      assert(tune(helper, Seq(matched))._2.isEmpty)
      val (excluded, notes) = tune(helper, Seq(matched), old, skip = Seq(splitKey))
      assert(!excluded.contains(splitKey) && notes.isEmpty)
    }
  }

  test("Both tools scale in bytes regardless of adaptive settings and warn once for metric only") {
    val adaptive = "spark.sql.iceberg.read.adaptive-split-size."
    for {
      helper <- tools
      metricOnly <- Seq(false, true)
      enabled <- Seq(None, Some("true"), Some("false"))
      (mb, expected) <- Seq(64L -> "536870912", 512L -> "134217728")
    } {
      val settings = enabled.map(v => Map(adaptive + "enabled" -> v,
        adaptive + "parallelism" -> (if (v == "true") "8" else "4"))).getOrElse(Map.empty)
      val input = scan.copy(bytes = mb * oneMiB, metricOnly = metricOnly)
      val props = if (metricOnly) settings else settings + (splitKey -> input.split.get.toString)
      val (values, comments) = tune(helper, Seq(input, input), settings = props)
      assert(values(splitKey) == expected && !values.keys.exists(_.startsWith(adaptive)))
      assert(comments.size == (if (metricOnly) 1 else 0))
    }
  }

  test("History sizing needs a provider and spark.cudf wins for each setting") {
    val enabled = "spark.cudf.sql.history.scanSplit.enabled"
    val provider = "spark.cudf.sql.history.metrics.provider"
    val legacy = Map("spark.rapids.sql.history.scanSplit.enabled" -> "true",
      "spark.rapids.sql.history.metrics.provider" -> "local")
    def result(settings: Map[String, String]) =
      tune(ProfilingAutoTunerHelper, Seq(scan), settings = settings)._1.get(splitKey)

    assert(result(Map(enabled -> "true", provider -> "local")).isEmpty)
    assert(result(Map(enabled -> "true", "spark.rapids.sql.history.metrics.provider" -> "local"))
      .isEmpty)
    Seq(Map(enabled -> "true"), Map(provider -> "local"), legacy + (enabled -> "false"),
      legacy + (provider -> " NONE ")).foreach { settings =>
      assert(result(settings).contains("536870912"))
    }
  }

  test("Respect both thresholds, the byte cap and higher priority split settings") {
    def result(mb: Long) =
      tune(ProfilingAutoTunerHelper, Seq(scan.copy(bytes = mb * oneMiB)))._1.get(splitKey)
    assert(result(128).isEmpty && result(256).isEmpty)
    assert(result(1).contains("4294967296"))
    Seq("spark.rapids.iceberg.global-setting", "spark.cudf.iceberg.catalog-setting.prod",
      "spark.cudf.iceberg.table-setting.prod.db.events").foreach { prefix =>
      val settings = Map(s"$prefix.read-split-target-size" -> "268435456")
      tools.foreach { helper =>
        val (values, comments) = tune(helper, Seq(scan, scan), settings = settings)
        assert(!values.contains(splitKey))
        assert(comments == Seq(s"'$splitKey' A plugin read override may take precedence " +
          "over the Iceberg split size."))
      }
    }
  }

  test("base provider reports no reliable file scan input") {
    assert(new AppSummaryInfoBaseProvider().getMaxFileScanInput.isEmpty)
  }

  test("AutoTuner test provider can represent an absent reliable input") {
    val provider = getMockInfoProvider(
      maxInput = 3292825256.0,
      spilledMetrics = Seq.empty,
      jvmGCFractions = Seq.empty,
      propsFromLog = mutable.Map.empty[String, String],
      sparkVersion = Some(testSparkVersion),
      maxFileScanInputOverride = Some(None))
    assert(provider.getMaxFileScanInput.isEmpty)
  }

  test("qualification provider rejects the CI34 257 MiB cache-only input") {
    val graph = buildGraph(Seq(
      GraphNodeSpec(10L, "InMemoryTableScan", "InMemoryRelation cached", 20)))
    val properties = Map(
      "spark.master" -> "yarn",
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "16g",
      "spark.sql.files.maxPartitionBytes" -> "256m")
    val provider = new TestQualProvider(
      Seq(dataSource(1L, 1, 10L)), Seq(stageMetric(20L, 269751712L, 500)), Some(graph),
      properties)

    assert(provider.getMaxFileScanInput.isEmpty)
    assert(maxPartitionRecommendation(
      provider, QualificationAutoTunerHelper, properties).isEmpty)
  }

  test("profiling provider rejects the CI34 3140 MiB cache-only input") {
    val graph = buildGraph(Seq(
      GraphNodeSpec(10L, "InMemoryTableScan", "InMemoryRelation cached", 20)))
    val properties = Map(
      "spark.master" -> "yarn",
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "16g",
      "spark.sql.files.maxPartitionBytes" -> "254m")
    val provider = new TestProfilingProvider(
      Seq(dataSource(1L, 1, 10L)), Seq(stageMetric(20L, 3292825256L, 96)), Some(graph),
      properties)

    assert(provider.getMaxFileScanInput.isEmpty)
    assert(maxPartitionRecommendation(provider, ProfilingAutoTunerHelper, properties).isEmpty)
  }

  test("both concrete providers expose genuine file scan input") {
    val graph = buildGraph(Seq(GraphNodeSpec(10L, "Scan parquet", "file scan", 20)))
    val dataSources = Seq(dataSource(1L, 1, 10L))
    val stages = Seq(stageMetric(20L, 512L * oneMiB))

    assert(new TestQualProvider(dataSources, stages, Some(graph))
      .getMaxFileScanInput.contains(512.0 * oneMiB))
    assert(new TestProfilingProvider(dataSources, stages, Some(graph))
      .getMaxFileScanInput.contains(512.0 * oneMiB))
  }

  test("uses the largest genuine final-plan file scan stage input") {
    val graph = buildGraph(Seq(
      GraphNodeSpec(10L, "Scan parquet", "file scan", 10),
      GraphNodeSpec(11L, "BatchScan parquet", "data source scan", 11)))
    val dataSources = Seq(dataSource(1L, 1, 10L), dataSource(1L, 1, 11L))
    val stageMetrics = Seq(stageMetric(10L, 300L * oneMiB), stageMetric(11L, 192L * oneMiB))

    val result = maxInputBytes(
      dataSources, stageMetrics, (_, version) => if (version == 1) Some(graph) else None)

    assert(result.contains(300.0 * oneMiB))
  }

  test("excludes stages containing InMemoryTableScan or InMemoryRelation") {
    val graph = buildGraph(Seq(
      GraphNodeSpec(10L, "Scan parquet", "file scan", 20),
      GraphNodeSpec(12L, "InMemoryTableScan", "InMemoryRelation cached", 20),
      GraphNodeSpec(11L, "Scan parquet", "genuine file scan", 10)))
    val dataSources = Seq(dataSource(1L, 1, 10L), dataSource(1L, 1, 11L))
    val stageMetrics = Seq(stageMetric(20L, 3140L * oneMiB), stageMetric(10L, 300L * oneMiB))

    val result = maxInputBytes(
      dataSources, stageMetrics, (_, _) => Some(graph))

    assert(result.contains(300.0 * oneMiB))
  }

  test("returns None without a trustworthy file scan") {
    val stageMetrics = Seq(stageMetric(20L, 3140L * oneMiB))

    assert(maxInputBytes(
      Seq.empty, stageMetrics, (_, _) => None).isEmpty)
  }

  test("AQE version mismatch cannot reuse a latest-plan node ID") {
    val graph = buildGraph(Seq(GraphNodeSpec(10L, "Scan parquet", "file scan", 20)))
    val staleDataSource = dataSource(1L, 0, 10L)
    val stageMetrics = Seq(stageMetric(20L, 300L * oneMiB))

    assert(maxInputBytes(
      Seq(staleDataSource), stageMetrics,
      (_, version) => if (version == 1) Some(graph) else None).isEmpty)
  }

  test("nullable and empty plan descriptions are safe") {
    val nullDescGraph = buildGraph(Seq(GraphNodeSpec(10L, "Scan parquet", null, 20)))
    val emptyDescGraph = buildGraph(Seq(GraphNodeSpec(10L, "Scan parquet", "", 20)))
    val cacheGraph = buildGraph(Seq(GraphNodeSpec(10L, "InMemoryTableScan", null, 20)))
    val dataSources = Seq(dataSource(1L, 1, 10L))
    val stageMetrics = Seq(stageMetric(20L, 300L * oneMiB))

    assert(maxInputBytes(
      dataSources, stageMetrics, (_, _) => Some(nullDescGraph)).nonEmpty)
    assert(maxInputBytes(
      dataSources, stageMetrics, (_, _) => Some(emptyDescGraph)).nonEmpty)
    assert(maxInputBytes(
      dataSources, stageMetrics, (_, _) => Some(cacheGraph)).isEmpty)
  }

  test("rejects non-final, missing, unmapped, and zero-only scan inputs") {
    val mappedGraph = buildGraph(Seq(GraphNodeSpec(10L, "Scan parquet", "file scan", 20)))
    val unmappedGraph = buildGraph(Seq(GraphNodeSpec(11L, "Scan parquet", "file scan", 20)))
    val positiveStage = Seq(stageMetric(20L, 300L * oneMiB))

    assert(maxInputBytes(
      Seq(dataSource(1L, 1, 10L, fromFinalPlan = false)), positiveStage,
      (_, _) => Some(mappedGraph)).isEmpty)
    assert(maxInputBytes(
      Seq(dataSource(1L, 1, 10L)), positiveStage, (_, _) => None).isEmpty)
    assert(maxInputBytes(
      Seq(dataSource(1L, 1, 10L)), positiveStage,
      (_, _) => Some(unmappedGraph)).isEmpty)
    assert(maxInputBytes(
      Seq(dataSource(1L, 1, 10L)), Seq(stageMetric(20L, 0L)),
      (_, _) => Some(mappedGraph)).isEmpty)
  }

  test("real AQE final Parquet data source binds to the latest plan version") {
    val hadoopConf = RapidsToolsConfUtil.newHadoopConf()
    val eventLogPath = ToolTestUtils.getTestResourcePath(
      "spark-events-qualification/nds_q72_dataproc_2_2.zstd")
    val appArgs = new ProfileArgs(Array(eventLogPath))
    val eventLogInfo = EventLogPathProcessor
      .getEventLogInfo(appArgs.eventlog().head, hadoopConf).head._1
    val app = new ApplicationInfo(hadoopConf, eventLogInfo)
    val collect = new CollectInformation(Seq(app))
    val dataSources = collect.getDataSourceInfo.filter { ds =>
      ds.fromFinalPlan && ds.format.toLowerCase.contains("parquet")
    }
    val stageMetrics = RawMetricProfilerView.getAggMetrics(Seq(app)).stageAggs

    assert(dataSources.nonEmpty)
    dataSources.foreach { ds =>
      val latestVersion = app.sqlManager.getPlanById(ds.sqlID).map(_.plan.version)
      assert(latestVersion.contains(ds.version))
      assert(FileScanInputMetrics.latestPlanGraph(app, ds.sqlID, ds.version - 1).isEmpty)
    }
    val result = maxInputBytes(
      dataSources, stageMetrics,
      (sqlId, version) => FileScanInputMetrics.latestPlanGraph(app, sqlId, version))
    val mappings = dataSources.map { ds =>
      val stages = FileScanInputMetrics.latestPlanGraph(app, ds.sqlID, ds.version)
        .map { graph =>
          (graph.getNodeStageRawAssignment(ds.nodeId),
            graph.getNodeStageLogicalAssignment(ds.nodeId))
        }.getOrElse((Set.empty, Set.empty))
      (ds.sqlID, ds.version, ds.nodeId, ds.format, stages)
    }
    val graphScanNodes = FileScanInputMetrics.latestPlanGraph(
      app, dataSources.head.sqlID, dataSources.head.version).toSeq.flatMap { graph =>
      graph.allNodes.filter(node => Option(node.name).exists(_.toLowerCase.contains("scan")))
        .map { node =>
          (node.id, node.name, graph.getNodeStageRawAssignment(node.id),
            graph.getNodeStageLogicalAssignment(node.id), node.metrics.map(_.accumulatorId))
        }
    }
    assert(result.nonEmpty, s"dataSources=$mappings stageInputs=" +
      stageMetrics.map(metric => metric.id -> metric.inputBytesReadMax) +
      s" graphScanNodes=$graphScanNodes")
  }
}
