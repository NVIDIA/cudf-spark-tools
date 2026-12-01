/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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

import java.nio.file.Paths

import scala.collection.mutable
import scala.jdk.CollectionConverters._

import com.nvidia.spark.rapids.tool.{ConstantGpuCountStrategy, ConstantTotalCoresStrategy, DynamicAllocationInfo, EventLogPathProcessor, GpuTypes, Platform, PlatformFactory, PlatformNames, SourceCoresPreservingStrategy, ToolTestUtils}
import com.nvidia.spark.rapids.tool.analysis.{AppSQLPlanAnalyzer, QualSparkMetricsAggregator}
import com.nvidia.spark.rapids.tool.profiling.{Profiler, PySparkMemoryEvidence, ShuffleInputProvenance, ShuffleStageInputAnalysis}
import com.nvidia.spark.rapids.tool.qualification.{PluginTypeChecker, QualificationArgs, QualificationMain}
import com.nvidia.spark.rapids.tool.tuning.config.{CategoryEnum, ConfTypeEnum, LevelEnum, TuningConfigEntry, TuningEntryDefinition}
import com.nvidia.spark.rapids.tool.views.CLUSTER_INFORMATION_LABEL
import com.nvidia.spark.rapids.tool.views.qualification.QualReportGenConfProvider
import org.scalatest.exceptions.TestFailedException
import org.scalatest.matchers.should.Matchers._
import org.scalatest.prop.{TableFor3, TableFor5}
import org.scalatest.prop.TableDrivenPropertyChecks._

import org.apache.spark.sql.TrampolineUtil
import org.apache.spark.sql.rapids.tool.{MatchingInstanceTypeNotFoundException, RecommendedClusterInfo}
import org.apache.spark.sql.rapids.tool.qualification.QualificationAppInfo
import org.apache.spark.sql.rapids.tool.util.{FSUtils, RapidsToolsConfUtil, SparkRuntime}

/**
 * Suite to test the Qualification Tool's AutoTuner
 */
class QualificationAutoTunerSuite extends BaseAutoTunerSuite {
  val qualLogDir: String = ToolTestUtils.getTestResourcePath("spark-events-qualification")
  val autoTunerHelper: AutoTunerHelper = QualificationAutoTunerHelper

  private val skipMergeConnectionsComment =
    "'spark.shuffle.io.numConnectionsPerPeer' is set to 4 for RAPIDS multithreaded " +
      "skipMerge with a configured host memory limit."

  /**
   * Default Spark properties to be used when building the Qualification AutoTuner
   */
  private def defaultSparkProps: mutable.Map[String, String] = {
    mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "32",
      "spark.executor.instances" -> "1",
      "spark.executor.memory" -> "80g",
      "spark.executor.instances" -> "1"
    )
  }

  /**
   * Helper method to return an instance of the Qualification AutoTuner with default properties
   */
  private def buildDefaultAutoTuner(
      logEventsProps: mutable.Map[String, String] = defaultSparkProps,
      hasSqlCache: Boolean = false): AutoTuner = {
    val sparkPropsWithMemory = logEventsProps + ("spark.executor.memory" -> "212992MiB")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      sparkPropsWithMemory, Some(testSparkVersion), hasSqlCache = hasSqlCache)
    val platform = PlatformFactory.createInstance(PlatformNames.EMR)

    // Configure cluster info: 32 cores, 5 workers, 4 GPUs per worker = 20 total executors
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 32,
      execsPerNode = 4,
      numExecs = 20, // 5 workers * 4 GPUs per worker
      numExecutorNodes = 5,
      sparkProperties = sparkPropsWithMemory.toMap,
      systemProperties = Map.empty
    )

    buildAutoTunerForTests(infoProvider, platform)
  }

  test("Qualification recommends cache serializer for InMemoryTableScan") {
    val autoTuner = buildDefaultAutoTuner(hasSqlCache = true)
    val (properties, _) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps = false)

    properties.find(_.name == AutoTuner.CACHE_SERIALIZER_PROPERTY).map(_.getTuneValue()) shouldBe
      Some("com.nvidia.spark.ParquetCachedBatchSerializer")
  }

  test("Qualification reduces pinned memory only for a budgeted heavy skipMerge shuffle") {
    val pinned = "spark.rapids.memory.pinnedPool.size"
    val hostLimit = "spark.rapids.memory.host.offHeapLimit.size"
    val hostLimitEnabled = "spark.rapids.memory.host.offHeapLimit.enabled"
    val skipMerge = "spark.rapids.shuffle.multithreaded.skipMerge"
    val connections = "spark.shuffle.io.numConnectionsPerPeer"
    val shufflePartitions = "spark.sql.shuffle.partitions"
    val aqeInitial = "spark.sql.adaptive.coalescePartitions.initialPartitionNum"
    val defaults = Map(
      "spark.executor.instances" -> "2",
      hostLimitEnabled -> "true")
    def qualify(shuffleGiB: Option[Long], overrides: Map[String, String] = Map.empty,
        excluded: List[String] = Nil, platformName: String = PlatformNames.ONPREM,
        omitHostEnabled: Boolean = false,
        parquetP95: Option[Long] = None,
        sourcePartitions: Int = 1000,
        sourceSkipMerge: Option[String] = None): (Map[String, String], String) = {
      val props = mutable.LinkedHashMap(
        "spark.executor.cores" -> "4",
        "spark.executor.instances" -> "84",
        "spark.executor.memory" -> "16g",
        "spark.sql.files.maxPartitionBytes" -> "128m",
        shufflePartitions -> sourcePartitions.toString)
      sourceSkipMerge.foreach(value => props(skipMerge) = value)
      val peak = if (parquetP95.isDefined) 107.0 * 1024 * 1024 else 0.0
      val info = getMockInfoProvider(peak, Seq(0L), Seq(0.0), props, Some(testSparkVersion),
        largestCpuShuffleReadStage = shuffleGiB.map(n => (1032L, n * 1024 * 1024 * 1024)),
        parquetFileScanInputP95 = parquetP95)
      val enforced = if (omitHostEnabled) defaults - hostLimitEnabled else defaults
      val target = ToolTestUtils.buildTargetClusterInfo(cpuCores = Some(32), memoryGB = Some(128L),
        gpuCount = Some(1), gpuDevice = Some("l20"), enforcedSparkProperties = enforced ++ overrides,
        excludeSparkProperties = excluded)
      val platform = PlatformFactory.createInstance(platformName, Some(target))
      configureEventLogClusterInfoForTest(platform, numCores = 4, numWorkers = 1,
        gpuCount = 1, sparkProperties = props.toMap)
      val (values, comments) = buildAutoTunerForTests(info, platform)
        .getRecommendedProperties(showOnlyUpdatedProps = false)
      (values.map(p => p.name -> p.getTuneValue()).toMap, comments.map(_.comment).mkString("\n"))
    }

    val (recommended, comments) = qualify(Some(74L))
    recommended(skipMerge) shouldBe "true"
    recommended(pinned) shouldBe "16g"
    recommended(hostLimit) shouldBe "56g"
    recommended(connections) shouldBe "4"
    comments should include("CPU shuffle stage 1032")

    qualify(None)._1(skipMerge) shouldBe "true"
    qualify(Some(74L), Map(skipMerge -> "false"))._1(skipMerge) shouldBe "false"
    qualify(Some(74L), sourceSkipMerge = Some("false"))._1(skipMerge) shouldBe "false"
    qualify(Some(74L), Map("spark.rapids.shuffle.mode" -> "UCX"))._1.get(skipMerge) shouldBe None
    qualify(Some(74L), Map("spark.shuffle.service.enabled" -> "true"))._1
      .get(skipMerge) shouldBe None
    qualify(Some(74L), Map("spark.shuffle.manager" -> "sort"))._1.get(skipMerge) shouldBe None
    qualify(Some(74L), Map(hostLimitEnabled -> "false"))._1.get(skipMerge) shouldBe None
    qualify(Some(74L), excluded = List(skipMerge))._1.get(skipMerge) shouldBe None

    val explicit = qualify(Some(74L), Map(hostLimit -> "59g"))._1
    explicit(hostLimit) shouldBe "59g"
    explicit(pinned) shouldBe "15g"

    qualify(None)._1(pinned) shouldBe "32g"
    qualify(Some(8L))._1(pinned) shouldBe "32g"
    qualify(Some(74L), Map(skipMerge -> "false"))._1(pinned) shouldBe "32g"
    qualify(Some(74L), Map("spark.shuffle.service.enabled" -> "true"))._1(pinned) shouldBe "32g"
    qualify(Some(74L), Map("spark.dynamicAllocation.enabled" -> "true"))._1(pinned) shouldBe "32g"
    qualify(Some(74L), Map("spark.shuffle.manager" -> "sort"))._1(pinned) shouldBe "32g"
    qualify(Some(74L), Map("spark.sql.files.maxPartitionBytes" -> "600m"))._1(pinned) shouldBe "32g"
    qualify(Some(74L), Map(pinned -> "40g"))._1(pinned) shouldBe "40g"
    qualify(Some(74L), excluded = List(hostLimit))._1(pinned) shouldBe "32g"
    qualify(Some(74L), Map(connections -> "2"))._1(connections) shouldBe "2"
    qualify(Some(74L), Map(skipMerge -> "false"))._1.get(connections) shouldBe None
    qualify(Some(74L), Map("spark.shuffle.service.enabled" -> "true"))._1
      .get(connections) shouldBe None
    qualify(Some(74L), Map("spark.shuffle.manager" -> "sort"))._1
      .get(connections) shouldBe None
    qualify(Some(74L), excluded = List(hostLimit))._1.get(connections) shouldBe None
    qualify(Some(74L), excluded = List(connections))._1.get(connections) shouldBe None

    recommended(aqeInitial) shouldBe "8"
    recommended(shufflePartitions) shouldBe "1000"
    qualify(None)._1.get(aqeInitial) should not contain "8"
    qualify(Some(100L))._1.get(aqeInitial) should not contain "8"
    qualify(Some(74L), Map(aqeInitial -> "15"))._1(aqeInitial) shouldBe "15"
    qualify(Some(74L), Map("spark.dynamicAllocation.enabled" -> "true"))._1
      .get(aqeInitial) should not contain "8"
    qualify(Some(74L), Map("spark.sql.adaptive.coalescePartitions.enabled" -> "false"))._1
      .get(aqeInitial) shouldBe None
    val lowPartitions = qualify(None, Map(skipMerge -> "false"), sourcePartitions = 4)._1
    lowPartitions(aqeInitial) shouldBe "8"
    lowPartitions(shufflePartitions) shouldBe "4"

    val fileSplit = "spark.sql.files.maxPartitionBytes"
    val p95 = Some(21L * 1024 * 1024)
    val (budgetedScan, scanComments) = qualify(Some(74L), parquetP95 = p95)
    budgetedScan(pinned) shouldBe "16g"
    budgetedScan(fileSplit) shouldBe "256m"
    scanComments should include("CPU Parquet scan task input P95")
    qualify(Some(74L), Map(pinned -> "16g"), parquetP95 = p95)._1(fileSplit) shouldBe "2g"
    qualify(Some(74L), Map(fileSplit -> "512m"), parquetP95 = p95)._1(fileSplit) shouldBe "512m"

    val cloudOverrides = Map("spark.executor.cores" -> "16",
      "spark.executor.memoryOverhead" -> "16g", "spark.sql.files.maxPartitionBytes" -> "64m")
    Seq(PlatformNames.EMR, PlatformNames.DATAPROC_GKE).foreach { platformName =>
      val cloud = qualify(Some(74L), cloudOverrides, platformName = platformName,
        omitHostEnabled = true)._1
      cloud(hostLimitEnabled) shouldBe "true"
      cloud(hostLimit) shouldBe "13926m"
      cloud(skipMerge) shouldBe "true"
      cloud(connections) shouldBe "4"
      cloud(pinned) shouldBe "4g"
    }
  }

  test("Qualification preserves a custom cache serializer with an advisory") {
    val customSerializer = "example.ExistingCachedBatchSerializer"
    val logEventsProps =
      defaultSparkProps + (AutoTuner.CACHE_SERIALIZER_PROPERTY -> customSerializer)
    val autoTuner = buildDefaultAutoTuner(
      logEventsProps, hasSqlCache = true)
    val (properties, comments) =
      autoTuner.getRecommendedProperties(showOnlyUpdatedProps = false)
    val commentText = comments.map(_.comment).mkString("\n")

    properties.find(_.name == AutoTuner.CACHE_SERIALIZER_PROPERTY).map(_.getTuneValue()) shouldBe
      Some(customSerializer)
    commentText should include("custom cache serializer")
    commentText should include("preserving")
    commentText should include("GPU InMemoryTableScan")
  }

  test("Qualification skips cache serializer when GPU cache scans are disabled") {
    val logEventsProps = defaultSparkProps +
      (AutoTuner.IN_MEMORY_TABLE_SCAN_PROPERTY -> "false")
    val autoTuner = buildDefaultAutoTuner(logEventsProps, hasSqlCache = true)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val commentText = comments.map(_.comment).mkString("\n")

    properties.find(_.name == AutoTuner.CACHE_SERIALIZER_PROPERTY) shouldBe None
    commentText should include("is not recommended")
    commentText should include(AutoTuner.IN_MEMORY_TABLE_SCAN_PROPERTY)
  }

  /**
   * Helper method to check if the expected lines exist in the AutoTuner output.
   */
  private def assertExpectedLinesExist(
      expectedResults: Seq[String], autoTunerOutput: String): Unit = {
    val missingLines = expectedResults.filterNot(autoTunerOutput.contains)

    if (missingLines.nonEmpty) {
      val errorMessage =
        s"""|=== Missing Lines ===
            |${missingLines.mkString("\n")}
            |
            |=== Actual Output ===
            |$autoTunerOutput
            |""".stripMargin
      fail(errorMessage)
    }
  }

  private def maxPartitionRecommendation(
      globalMaxInput: Double,
      reliableFileScanInput: Option[Double],
      currentValue: String): Option[String] = {
    val props = defaultSparkProps ++ mutable.Map(
      "spark.sql.files.maxPartitionBytes" -> currentValue)
    val provider = getMockInfoProvider(
      globalMaxInput,
      Seq(0L),
      Seq(0.0),
      props,
      Some(testSparkVersion),
      maxFileScanInputOverride = Some(reliableFileScanInput))
    val platform = PlatformFactory.createInstance(PlatformNames.EMR)
    configureEventLogClusterInfoForTest(
      platform,
      numCores = 32,
      numWorkers = 5,
      gpuCount = 4,
      sparkProperties = props.toMap)
    buildAutoTunerForTests(provider, platform).getRecommendedProperties()._1
      .find(_.name == "spark.sql.files.maxPartitionBytes")
      .map(_.getTuneValue())
  }

  test("qualification does not derive maxPartitionBytes from CI34 cache-only input") {
    val ci34CacheInput = 269751712.0

    // The previous global-input calculation turned this cache read into 254m.
    assert(maxPartitionRecommendation(ci34CacheInput, None, "256m").isEmpty)
    assert(maxPartitionRecommendation(ci34CacheInput, Some(512.0 * 1024 * 1024), "1g")
      .contains("512m"))
  }

  test("qualification preserves EMR tuning for a mapped final Parquet scan fixture") {
    val eventLog = s"$qualLogDir/nds_q72_dataproc_2_2.zstd"

    TrampolineUtil.withTempDir { tempDir =>
      val targetClusterInfoFile = ToolTestUtils.createTargetClusterInfoFile(
        tempDir.getAbsolutePath,
        cpuCores = Some(16),
        memoryGB = Some(64L),
        gpuCount = Some(1),
        gpuDevice = Some(GpuTypes.L4))
      val result = QualificationMain.mainInternal(new QualificationArgs(Array(
        "--platform",
        PlatformNames.EMR,
        "--target-cluster-info",
        targetClusterInfoFile.toString,
        "--output-directory",
        tempDir.getAbsolutePath,
        "--auto-tuner",
        eventLog)))

      assert(!result.isFailed)
      val appId = result.appSummaries.headOption.map(_.appId)
        .getOrElse(throw new TestFailedException("No appId found in the result", 0))
      val tuningResultPath = Paths.get(
        QualReportGenConfProvider.getTuningReportPath(tempDir.getAbsolutePath),
        s"$appId.log").toString
      val tuningResults = FSUtils.readFileContentAsUTF8(tuningResultPath)

      assert(tuningResults.contains("--conf spark.sql.files.maxPartitionBytes=1644m"))
    }
  }

  test("qualification sizes GPU executor memory without Photon off-heap") {
    // The event log has the Databricks Photon default of 16191 MB spark.memory.offHeap.size.
    val eventLog = s"$qualLogDir/nds_q88_photon_db_13_3.zstd"

    TrampolineUtil.withTempDir { tempDir =>
      val result = QualificationMain.mainInternal(new QualificationArgs(Array(
        "--platform",
        PlatformNames.DATABRICKS_AWS,
        "--output-directory",
        tempDir.getAbsolutePath,
        "--auto-tuner",
        eventLog)))

      assert(!result.isFailed)
      val appId = result.appSummaries.headOption.map(_.appId)
        .getOrElse(throw new TestFailedException("No appId found in the result", 0))
      val tuningReportPath = QualReportGenConfProvider.getTuningReportPath(tempDir.getAbsolutePath)
      val tuningResults =
        FSUtils.readFileContentAsUTF8(Paths.get(tuningReportPath, s"$appId.log").toString)
      val combinedConf =
        FSUtils.readFileContentAsUTF8(Paths.get(tuningReportPath, s"$appId.conf").toString)

      assertExpectedLinesExist(Seq(
        "--conf spark.executor.memory=64g",
        "--conf spark.rapids.memory.pinnedPool.size=6553m",
        s"- ${photonOffHeapExcludedComment(16191)}"
      ), tuningResults)
      assertExpectedLinesExist(Seq(
        "--conf spark.executor.memory=64g",
        "--conf spark.rapids.memory.pinnedPool.size=6553m"
      ), combinedConf)
      assert(!combinedConf.contains("spark.memory.offHeap"))
    }
  }

  test("off-heap enabled flag with surrounding whitespace is parsed like Spark") {
    val props = Map(
      "spark.memory.offHeap.enabled" -> " true ",
      "spark.memory.offHeap.size" -> "1g")
    PlatformFactory.createInstance(PlatformNames.DATABRICKS_AZURE)
      .getSparkOffHeapMemoryMB(props.get) shouldBe Some(1024L)
  }

  /** Runs Qualification tuning and returns the tuning output and the combined configuration. */
  private def runQualificationTuning(platform: Platform, props: mutable.Map[String, String]):
      (String, Map[String, String]) = {
    val autoTuner = buildAutoTunerForTests(
      getMockInfoProvider(0, Seq(0), Seq(0.0), props, Some(testSparkVersion)), platform)
    val (properties, comments) = autoTuner.getRecommendedProperties(
      showOnlyUpdatedProps = QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
    (Profiler.getAutoTunerResultsAsString(properties, comments),
      autoTuner.combineSparkProperties(properties).map(r => r.property -> r.value).toMap)
  }

  private val excludeOffHeapSize = ToolTestUtils.buildTargetClusterInfo(
    excludeSparkProperties = List("spark.memory.offHeap.size"))

  test("excluded off-heap size drops both off-heap properties when sizing is skipped") {
    // No cluster information, so executor memory is not sized.
    val props = mutable.LinkedHashMap[String, String](
      "spark.memory.offHeap.enabled" -> "true",
      "spark.memory.offHeap.size" -> "36974886912")
    val platform = PlatformFactory.createInstance(PlatformNames.DATABRICKS_AZURE,
      Some(excludeOffHeapSize))
    val (_, combined) = runQualificationTuning(platform, props)
    combined.keySet.intersect(AutoTuner.OFF_HEAP_PROPERTIES.toSet) shouldBe empty
  }

  test("excluded off-heap size drops both off-heap properties with hybrid scan") {
    val props = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.memory.offHeap.enabled" -> "true",
      "spark.memory.offHeap.size" -> "8g",
      "spark.sql.sources.useV1SourceList" -> "parquet",
      "spark.rapids.sql.hybrid.parquet.enabled" -> "true")
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM,
      Some(ToolTestUtils.buildTargetClusterInfo(cpuCores = Some(8), memoryGB = Some(64L),
        gpuCount = Some(1), gpuDevice = Some(GpuTypes.L4.toString),
        excludeSparkProperties = List("spark.memory.offHeap.size"))))
    configureEventLogClusterInfoForTest(platform, numCores = 8, numWorkers = 2,
      sparkProperties = props.toMap)
    val (output, combined) = runQualificationTuning(platform, props)
    combined.keySet.intersect(AutoTuner.OFF_HEAP_PROPERTIES.toSet) shouldBe empty
    output should not include "--conf spark.memory.offHeap"
  }

  /** Runs Qualification on Databricks Azure with Photon default memory settings. */
  private def runWithPhotonDefaultMemory(targetCluster: TargetClusterProps):
      (String, Map[String, String]) = {
    val props = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.memory" -> "11754m",
      "spark.memory.offHeap.enabled" -> "true",
      "spark.memory.offHeap.size" -> "36974886912")
    val platform = PlatformFactory.createInstance(PlatformNames.DATABRICKS_AZURE,
      Some(targetCluster))
    configureEventLogClusterInfoForTest(platform, numCores = 8,
      sparkProperties = props.toMap)
    runQualificationTuning(platform, props)
  }

  test("enforced off-heap disabled with excluded size keeps the enforced value") {
    val (output, combined) = runWithPhotonDefaultMemory(ToolTestUtils.buildTargetClusterInfo(
      enforcedSparkProperties = Map("spark.memory.offHeap.enabled" -> "false"),
      excludeSparkProperties = List("spark.memory.offHeap.size")))
    output should include("--conf spark.executor.memory=16g")
    combined.get("spark.memory.offHeap.enabled") shouldBe Some("false")
    combined.get("spark.memory.offHeap.size") shouldBe None
  }

  Seq(
    ("enforced", "spark.memory.offHeap.enabled", "true", "spark.memory.offHeap.size"),
    ("preserved", "spark.memory.offHeap.enabled", "true", "spark.memory.offHeap.size"),
    ("enforced", "spark.memory.offHeap.size", "35g", "spark.memory.offHeap.enabled"),
    ("preserved", "spark.memory.offHeap.size", "35g", "spark.memory.offHeap.enabled")
  ).foreach { case (control, keptKey, enforcedValue, excludedKey) =>
    test(s"$control $keptKey with $excludedKey excluded drops both off-heap properties") {
      val targetCluster = if (control == "enforced") {
        ToolTestUtils.buildTargetClusterInfo(enforcedSparkProperties =
          Map(keptKey -> enforcedValue), excludeSparkProperties = List(excludedKey))
      } else {
        ToolTestUtils.buildTargetClusterInfo(preserveSparkProperties = List(keptKey),
          excludeSparkProperties = List(excludedKey))
      }
      val (output, combined) = runWithPhotonDefaultMemory(targetCluster)
      output should include("--conf spark.executor.memory=16g")
      output should include(offHeapDroppedComment(keptKey))
      combined.keySet.intersect(AutoTuner.OFF_HEAP_PROPERTIES.toSet) shouldBe empty
    }
  }

  private def offHeapEnabledTuningDefinition(bootstrapEntry: Boolean): TuningEntryDefinition =
    TuningEntryDefinition(label = "spark.memory.offHeap.enabled",
      confType = ConfTypeEnum.Boolean, level = LevelEnum.Cluster, bootstrapEntry = bootstrapEntry)

  // scalastyle:off line.size.limit
  val photonOffHeapTestData: TableFor5[String, Option[SparkRuntime.SparkRuntime], TargetClusterProps, Boolean, Boolean] = Table(
    ("testName", "sourceRuntime", "targetCluster", "offHeapDropped", "expectComment"),
    ("Photon", Some(SparkRuntime.PHOTON), ToolTestUtils.buildTargetClusterInfo(), true, true),
    ("non-Photon", None, ToolTestUtils.buildTargetClusterInfo(), false, false),
    ("Photon with off-heap enforced", Some(SparkRuntime.PHOTON),
      ToolTestUtils.buildTargetClusterInfo(
        enforcedSparkProperties = Map("spark.memory.offHeap.enabled" -> "true")), false, false),
    ("Photon with off-heap preserved", Some(SparkRuntime.PHOTON),
      ToolTestUtils.buildTargetClusterInfo(preserveSparkProperties =
        List("spark.memory.offHeap.enabled", "spark.memory.offHeap.size")), false, false),
    ("Photon with off-heap tuning definition", Some(SparkRuntime.PHOTON),
      ToolTestUtils.buildTargetClusterInfo(tuningDefinitions = List(TuningEntryDefinition(
        label = "spark.memory.offHeap.size", confType = ConfTypeEnum.Byte,
        defaultUnit = Some("Byte"), level = LevelEnum.Cluster)).asJava), false, false),
    ("Photon with off-heap excluded", Some(SparkRuntime.PHOTON),
      ToolTestUtils.buildTargetClusterInfo(
        excludeSparkProperties = List("spark.memory.offHeap.size")), true, false),
    ("non-Photon with off-heap excluded", None,
      ToolTestUtils.buildTargetClusterInfo(
        excludeSparkProperties = List("spark.memory.offHeap.size")), true, false),
    ("Photon with off-heap excluded and an enabled tuning definition", Some(SparkRuntime.PHOTON),
      ToolTestUtils.buildTargetClusterInfo(
        excludeSparkProperties = List("spark.memory.offHeap.size"),
        tuningDefinitions = List(offHeapEnabledTuningDefinition(bootstrapEntry = false)).asJava), true, false),
    ("Photon with off-heap excluded and an enabled bootstrap tuning definition", Some(SparkRuntime.PHOTON),
      ToolTestUtils.buildTargetClusterInfo(
        excludeSparkProperties = List("spark.memory.offHeap.size"),
        tuningDefinitions = List(offHeapEnabledTuningDefinition(bootstrapEntry = true)).asJava), true, false)
  )
  // scalastyle:on line.size.limit

  forAll(photonOffHeapTestData) {
      (testName, sourceRuntime, targetCluster, offHeapDropped, expectComment) =>
    test(s"Databricks off-heap sizing for case: $testName") {
      // Databricks defaults for a Photon application on Standard_E8_v3.
      val logEventsProps = mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "8",
        "spark.executor.memory" -> "11754m",
        "spark.memory.offHeap.enabled" -> "true",
        "spark.memory.offHeap.size" -> "36974886912")
      val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
        logEventsProps, Some(testSparkVersion))
      infoProvider.sourceSparkRuntime = sourceRuntime
      val platform = PlatformFactory.createInstance(PlatformNames.DATABRICKS_AZURE,
        Some(targetCluster))
      configureEventLogClusterInfoForTest(platform, numCores = 8,
        sparkProperties = logEventsProps.toMap)
      val autoTuner = buildAutoTunerForTests(infoProvider, platform)
      val (properties, comments) = autoTuner.getRecommendedProperties(
        showOnlyUpdatedProps = QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
      val output = Profiler.getAutoTunerResultsAsString(properties, comments)
      val combinedKeys = autoTuner.combineSparkProperties(properties).map(_.property)

      assert(output.contains("--conf spark.executor.memory=16g") == offHeapDropped)
      assert(output.contains(photonOffHeapExcludedComment(35262)) == expectComment)
      Seq("spark.memory.offHeap.enabled", "spark.memory.offHeap.size").foreach { key =>
        assert(combinedKeys.contains(key) == !offHeapDropped, key)
      }
    }
  }

  test("test AutoTuner for Qualification sets batch size to 1GB") {
    val autoTuner = buildDefaultAutoTuner()
    val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps =
      QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    val expectedResults = Seq(
        "--conf spark.rapids.sql.batchSizeBytes=1g",
        "- 'spark.rapids.sql.batchSizeBytes' was not set."
    )
    assertExpectedLinesExist(expectedResults, autoTunerOutput)
  }

  test("test AutoTuner for Qualification should not change shuffle partitions") {
    // Set shuffle partitions to 100. The AutoTuner should recommend the same value
    // because currently shuffle.partitions is one of the limitedLogicRecommendations.
    // It will not be added to the recommendations because the value has not changed.
    val autoTuner = buildDefaultAutoTuner(
      defaultSparkProps ++ mutable.Map("spark.sql.shuffle.partitions" -> "100")
    )
    val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps =
      QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    val expectedResults = Seq(
      "--conf spark.sql.shuffle.partitions=100"
    )
    assertExpectedLinesExist(expectedResults, autoTunerOutput)
  }

  test("test AutoTuner for Qualification preserves disabled AQE broadcast threshold") {
    val autoTuner = buildDefaultAutoTuner(
      defaultSparkProps ++ mutable.Map(
        "spark.sql.adaptive.autoBroadcastJoinThreshold" -> "-1"))
    val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps =
      QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
    val output = Profiler.getAutoTunerResultsAsString(properties, comments)

    assertExpectedLinesExist(
      Seq("--conf spark.sql.adaptive.autoBroadcastJoinThreshold=-1"),
      output)
  }

  // scalastyle:off line.size.limit
  val testData: TableFor3[String, String, Seq[String]] = Table(
    ("testName", "workerMemory", "expectedResults"),
    ("less memory available for executors",
      "16g",
      Seq(
        "--conf spark.executor.memory=[FILL_IN_VALUE]",
        "--conf spark.executor.memoryOverhead=[FILL_IN_VALUE]",
        "--conf spark.rapids.memory.pinnedPool.size=[FILL_IN_VALUE]",
        s"- ${notEnoughMemCommentForKey("spark.executor.memory")}",
        s"- ${notEnoughMemCommentForKey("spark.executor.memoryOverhead")}",
        s"- ${notEnoughMemCommentForKey("spark.rapids.memory.pinnedPool.size")}",
        s"- ${notEnoughMemComment(22118, includeOffHeapAdvice = false)}"
      )),
    ("sufficient memory available for executors",
      "44g",
      Seq(
        "--conf spark.executor.memory=16g",
        "--conf spark.executor.memoryOverhead=30g",
        "--conf spark.rapids.memory.pinnedPool.size=8g"
      ))
  )
  // scalastyle:on line.size.limit

  forAll(testData) { (testName: String, workerMemory: String, expectedResults: Seq[String]) =>
    test(s"test memory warnings for case: $testName") {
      val logEventsProps: mutable.Map[String, String] =
        mutable.LinkedHashMap[String, String](
          "spark.executor.cores" -> "8",
          "spark.executor.instances" -> "4",
          "spark.executor.memory" -> "8g",
          "spark.executor.memoryOverhead" -> "2g"
        )
      val sparkPropsWithMemory = logEventsProps + ("spark.executor.memory" -> workerMemory)
      val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
        logEventsProps, Some(testSparkVersion))
      val platform = PlatformFactory.createInstance(PlatformNames.ONPREM)
      // Configure cluster info: 16 cores, 2 workers, 2 GPUs per worker = 4 total executors
      platform.configureClusterInfoFromEventLog(
        coresPerExecutor = 16,
        execsPerNode = 2,
        numExecs = 4, // 2 workers * 2 GPUs per worker
        numExecutorNodes = 2,
        sparkProperties = sparkPropsWithMemory.toMap,
        systemProperties = Map.empty
      )
      val autoTuner = buildAutoTunerForTests(infoProvider, platform, Some(Yarn))
      val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps =
        QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
      val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
      assertExpectedLinesExist(expectedResults, autoTunerOutput)
    }
  }

  /**
   * Test to validate the cluster shape recommendation with enforced spark properties.
   * This tests that if the user has enforced `spark.executor.instances`, this will
   * affect the recommended cluster shape.
   *
   * Target Cluster YAML file:
   * {{{
   * driverInfo:
   *  instanceType: n1-standard-8
   * workerInfo:
   *  instanceType: g2-standard-8
   * sparkProperties:
   *  enforced:
   *    spark.executor.cores: 8
   *    spark.executor.instances: 4
   *    spark.executor.memory: 12g
   * }}}
   */
  test(s"test valid cluster shape recommendation with enforced spark properties on dataproc " +
    s"affecting the cluster shape") {
    val testEventLog = s"$qualLogDir/nds_q72_dataproc_2_2.zstd"
    val testEnforcedSparkProperties = Map(
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "4",
      "spark.rapids.sql.batchSizeBytes" -> "3g"
    )
    val expectedClusterInfo = RecommendedClusterInfo(
      vendor = PlatformNames.DATAPROC,
      coresPerExecutor = 8,
      numWorkerNodes = 4,
      numGpusPerNode = 1,
      numExecutors = 4,
      gpuDevice = "nvidia-l4",
      dynamicAllocationEnabled = false,
      dynamicAllocationMaxExecutors = "N/A",
      dynamicAllocationMinExecutors = "N/A",
      dynamicAllocationInitialExecutors = "N/A",
      driverNodeType = Some("n1-standard-8"),
      workerNodeType = Some("g2-standard-8")
    )
    TrampolineUtil.withTempDir { tempDir =>
      val targetClusterInfoFile = ToolTestUtils.createTargetClusterInfoFile(
        tempDir.getAbsolutePath,
        driverNodeInstanceType = expectedClusterInfo.driverNodeType,
        workerNodeInstanceType = expectedClusterInfo.workerNodeType,
        enforcedSparkProperties = testEnforcedSparkProperties)

      val appArgs = new QualificationArgs(Array(
        "--platform",
        PlatformNames.DATAPROC,
        "--target-cluster-info",
        targetClusterInfoFile.toString,
        "--output-directory",
        tempDir.getAbsolutePath,
        "--auto-tuner",
        testEventLog
        ))

      val result = QualificationMain.mainInternal(appArgs)
      assert(!result.isFailed)
      val appId = result.appSummaries.headOption.map(_.appId)
        .getOrElse(throw new TestFailedException("No appId found in the result", 0))

      // 1. Verify the recommended cluster info
      val clusterInfoFileName = s"${CLUSTER_INFORMATION_LABEL.replace(" ", "_").toLowerCase}.json"
      val actualClusterInfoFile = Paths.get(
        QualReportGenConfProvider.getPerAppReportPath(tempDir.getAbsolutePath),
        appId, clusterInfoFileName
      ).toFile
      assertRecommendedClusterInfo(actualClusterInfoFile, expectedClusterInfo)

      // 2. Verify the enforced spark properties
      val tuningResultPath = Paths.get(
        QualReportGenConfProvider.getTuningReportPath(tempDir.getAbsolutePath),
        s"$appId.log"
      ).toString
      val actualTuningResults = FSUtils.readFileContentAsUTF8(tuningResultPath)

      // scalastyle:off line.size.limit
      val expectedResults =
        s"""|
            |### Recommended SPARK Configuration on GPU Cluster for App: $appId ###
            |
            |Spark Properties:
            |--conf spark.dataproc.enhanced.execution.enabled=true
            |--conf spark.dataproc.enhanced.optimizer.enabled=true
            |--conf spark.executor.cores=8
            |--conf spark.executor.instances=4
            |--conf spark.executor.memory=16g
            |--conf spark.executor.memoryOverhead=9830m
            |--conf spark.executor.resource.gpu.amount=1
            |--conf spark.locality.wait=0
            |--conf spark.plugins=com.nvidia.spark.SQLPlugin
            |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
            |--conf spark.rapids.memory.host.offHeapLimit.size=8355m
            |--conf spark.rapids.memory.pinnedPool.size=4g
            |--conf spark.rapids.shuffle.multiThreaded.reader.threads=20
            |--conf spark.rapids.shuffle.multiThreaded.writer.threads=20
            |--conf spark.rapids.sql.batchSizeBytes=3g
            |--conf spark.rapids.sql.concurrentGpuTasks=3
            |--conf spark.rapids.sql.enabled=true
            |--conf spark.rapids.sql.multiThreadedRead.numThreads=40
            |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
            |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=128
            |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
            |--conf spark.sql.adaptive.coalescePartitions.parallelismFirst=false
            |--conf spark.sql.adaptive.enabled=true
            |--conf spark.sql.files.maxPartitionBytes=1644m
            |--conf spark.sql.shuffle.partitions=128
            |--conf spark.task.resource.gpu.amount=0.001
            |
            |Comments:
            |- ${getEnforcedPropertyComment("spark.executor.cores")}
            |- ${getEnforcedPropertyComment("spark.executor.instances")}
            |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
            |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
            |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
            |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
            |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
            |- 'spark.rapids.memory.pinnedPool.size' was not set.
            |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
            |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
            |- ${getEnforcedPropertyComment("spark.rapids.sql.batchSizeBytes")}
            |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
            |- $shuffleManagerCommentForQualification
            |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
            |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
            |- 'spark.sql.files.maxPartitionBytes' was not set.
            |- 'spark.task.resource.gpu.amount' was not set.
            |- ${classPathComments("rapids.jars.missing")}
            |- ${classPathComments("rapids.shuffle.jars")}
            |- $additionalSparkPluginsComment
            |""".stripMargin.trim
      // scalastyle:on line.size.limit
      compareOutput(expectedResults, actualTuningResults)
    }
  }

  // This test validates that user-provided tuning configurations specific to Qualification
  // are honored by the AutoTuner.
  // AutoTuner is expected to:
  // - Recommend `spark.executor.memory` to a value:
  //     1.2g/core * 8cores = 9824m
  // - Recommend `spark.rapids.sql.concurrentGpuTasks` to a value:
  //     max(CONC_GPU_TASKS (8), gpuMemory (24g) / GPU_MEM_PER_TASK (4g) = 6
  test("AutoTuner honours user provided tuning configurations specific to Qualification") {
    val logEventsProps: mutable.Map[String, String] =
      mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "8",
        "spark.executor.instances" -> "4",
        "spark.executor.memory" -> "8g",
        "spark.executor.memoryOverhead" -> "2g"
      )
    // 2. Mock the user-provided tuning configurations. Equivalent YAML snippet:
    // tuningConfigs:
    //   default:
    //   - name: GPU_MEM_PER_TASK
    //     default: 4g
    //   - name: CONC_GPU_TASKS
    //     max: 8
    //   qualification:
    //   - name: HEAP_PER_CORE
    //     default: 1.2g
    val defaultTuningConfigsEntries = List(
      TuningConfigEntry(name = "GPU_MEM_PER_TASK", default = "4g"),
      TuningConfigEntry(name = "CONC_GPU_TASKS", max = "8")
    )
    val qualificationTuningConfigEntries = List(
      TuningConfigEntry(name = "HEAP_PER_CORE", default = "1.2g")
    )
    val userProvidedTuningConfigs = ToolTestUtils.buildTuningConfigs(
      default = defaultTuningConfigsEntries, qualification = qualificationTuningConfigEntries)
    val sparkPropsWithMemory = logEventsProps + ("spark.executor.memory" -> "32g")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM)

    // Configure cluster info: 8 cores, 2 workers, 2 GPUs per worker = 4 total executors
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 8,
      execsPerNode = 2,
      numExecs = 4, // 2 workers * 2 GPUs per worker
      numExecutorNodes = 2,
      sparkProperties = sparkPropsWithMemory.toMap,
      systemProperties = Map.empty
    )

    val autoTuner =
      buildAutoTunerForTests(infoProvider, platform, Some(Yarn), Some(userProvidedTuningConfigs))
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.executor.memory=9824m
          |--conf spark.executor.memoryOverhead=24992m
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=21243m
          |--conf spark.rapids.memory.pinnedPool.size=8g
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=20
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=20
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=6
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=20
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.sql.files.maxPartitionBytes=512m
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
          |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.sql.files.maxPartitionBytes' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- ${classPathComments("rapids.jars.missing")}
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $missingGpuDiscoveryScriptComment
          |- $additionalSparkPluginsComment
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  // Test to validate that Bootstrap sets the appropriate GPU resource properties (i.e. amount,
  // discovery script and vendor) based on the Spark master type.
  // scalastyle:off line.size.limit
  val gpuResourcePropertiesTestData: TableFor3[String, SparkMaster, Seq[String]] = Table(
    ("testName", "sparkMaster", "expectedResults"),
    ("Standalone",
      Standalone,
      Seq(
        "--conf spark.executor.resource.gpu.amount=1",
        "- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.",
        s"- $missingGpuDiscoveryScriptComment"
      )),
    ("Yarn",
      Yarn,
      Seq(
        "--conf spark.executor.resource.gpu.amount=1",
        "- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.",
        s"- $missingGpuDiscoveryScriptComment"
      )),
    ("Kubernetes",
      Kubernetes,
      Seq(
        "--conf spark.executor.resource.gpu.amount=1",
        "--conf spark.executor.resource.gpu.vendor=nvidia.com",
        "- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.",
        "- 'spark.executor.resource.gpu.vendor' was not set.",
        s"- $missingGpuDiscoveryScriptComment"
      ))
  )
  // scalastyle:on line.size.limit

  forAll(gpuResourcePropertiesTestData) {
    (testName: String, sparkMaster: SparkMaster, expectedResults: Seq[String]) =>
      test(s"test AutoTuner for Qualification sets GPU resource properties for $testName") {
        val sparkPropsWithMemory = defaultSparkProps + ("spark.executor.memory" -> "122880MiB")
        val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
          defaultSparkProps, Some(testSparkVersion))
        val platform = PlatformFactory.createInstance(PlatformNames.ONPREM)

        // Configure cluster info: 32 cores, 4 workers, 2 GPUs per worker = 8 total executors
        platform.configureClusterInfoFromEventLog(
          coresPerExecutor = 32,
          execsPerNode = 2,
          numExecs = 8, // 4 workers * 2 GPUs per worker
          numExecutorNodes = 4,
          sparkProperties = sparkPropsWithMemory.toMap,
          systemProperties = Map.empty
        )

        val autoTuner = buildAutoTunerForTests(infoProvider, platform, Some(sparkMaster))
        val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps =
          QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
        val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
        assertExpectedLinesExist(expectedResults, autoTunerOutput)
      }
  }

  // This test ensures that AutoTuner honours enforced values for the GPU discovery script
  // and does not include a missing discovery script comment when spark master
  // is YARN
  test("test AutoTuner honours enforced gpu discovery script and" +
    " skips the missing comment when spark master is YARN") {
    // mock the properties loaded from eventLog
    val logEventsProps: mutable.Map[String, String] =
      mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "8",
        "spark.executor.instances" -> "1",
        "spark.executor.memory" -> "32g",
        "spark.sql.shuffle.partitions" -> "200",
        "spark.sql.files.maxPartitionBytes" -> "1g")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    // Define 'spark.executor.resource.gpu.discoveryScript' as an enforced property
    val enforcedSparkProperties = Map(
      "spark.executor.resource.gpu.discoveryScript" -> "/opt/sparkPlugin/gpuDiscoveryScript.sh"
    )

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      enforcedSparkProperties = enforcedSparkProperties
    )
    val sparkPropsWithMemory = defaultSparkProps + ("spark.executor.memory" -> "122880MiB")
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 32,
      execsPerNode = 2,
      numExecs = 8,
      numExecutorNodes = 4,
      sparkProperties = sparkPropsWithMemory.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform,
      sparkMaster = Some(Yarn))
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.executor.memory=16g
          |--conf spark.executor.memoryOverhead=109772m
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.executor.resource.gpu.discoveryScript=/opt/sparkPlugin/gpuDiscoveryScript.sh
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=101580m
          |--conf spark.rapids.memory.pinnedPool.size=8g
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=20
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=20
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=3
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=20
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.executor.memoryOverhead' was not set.
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- 'spark.executor.resource.gpu.discoveryScript' was user-enforced in the target cluster properties.
          |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
          |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- ${classPathComments("rapids.jars.missing")}
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $additionalSparkPluginsComment
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  /**
   * Test to validate that enforced properties from target cluster info are included in bootstrap.
   * This tests that properties specified in sparkProperties.enforced section appear in both
   * the .log file and the -bootstrap.conf file (regardless of whether they are in tuning table).
   */
  test("test enforced properties are included in bootstrap config") {
    val testEventLog = s"$qualLogDir/nds_q72_dataproc_2_2.zstd"
    // Include both tuning table properties and non-tuning table properties
    val testEnforcedSparkProperties = Map(
      "spark.executor.cores" -> "8",              // In tuning table
      "spark.sql.shuffle.partitions" -> "400",    // In tuning table
      "spark.custom.property" -> "customValue",   // Not in tuning table
      "spark.app.name" -> "TestApp"               // Not in tuning table
    )

    TrampolineUtil.withTempDir { tempDir =>
      val targetClusterInfoFile = ToolTestUtils.createTargetClusterInfoFile(
        tempDir.getAbsolutePath,
        driverNodeInstanceType = Some("n1-standard-8"),
        workerNodeInstanceType = Some("g2-standard-8"),
        enforcedSparkProperties = testEnforcedSparkProperties)

      val appArgs = new QualificationArgs(Array(
        "--platform",
        PlatformNames.DATAPROC,
        "--target-cluster-info",
        targetClusterInfoFile.toString,
        "--output-directory",
        tempDir.getAbsolutePath,
        "--auto-tuner",
        testEventLog
      ))

      val result = QualificationMain.mainInternal(appArgs)
      assert(!result.isFailed)
      val appId = result.appSummaries.headOption.map(_.appId)
        .getOrElse(throw new TestFailedException("No appId found in the result", 0))

      // 1. Verify that enforced properties appear in the main tuning log
      val tuningResultPath = Paths.get(
        QualReportGenConfProvider.getTuningReportPath(tempDir.getAbsolutePath),
        s"$appId.log"
      ).toString
      val actualTuningResults = FSUtils.readFileContentAsUTF8(tuningResultPath)

      testEnforcedSparkProperties.keys.foreach { propertyName =>
        assert(actualTuningResults.contains(s"--conf $propertyName="),
          s"Property $propertyName should appear in tuning log")
        assert(actualTuningResults.contains(getEnforcedPropertyComment(propertyName)),
          s"Enforced property comment for $propertyName should appear in tuning log")
      }

      // 2. Verify that ALL enforced properties also appear in the bootstrap config
      val bootstrapConfigPath = Paths.get(
        QualReportGenConfProvider.getTuningReportPath(tempDir.getAbsolutePath),
        s"$appId-bootstrap.conf"
      ).toString
      val bootstrapConfigContent = FSUtils.readFileContentAsUTF8(bootstrapConfigPath)

      testEnforcedSparkProperties.foreach { case (propertyName, propertyValue) =>
        assert(bootstrapConfigContent.contains(s"--conf $propertyName=$propertyValue"),
          s"Enforced property $propertyName=$propertyValue should appear in bootstrap config")
      }
    }
  }

  // CSPs must use budget-aware overhead even when host off-heap limit is enabled.
  forAll(Table(
      ("platform", "offHeapLimitEnabled", "pySparkMemory", "expectedOverhead", "expectedPinned"),
      (PlatformNames.EMR, false, Some("4g"), "12g", "4506m"),
      (PlatformNames.EMR, true, Some("4g"), "12g", "4506m"),
      (PlatformNames.ONPREM, false, None, "16g", "6554m"),
      (PlatformNames.ONPREM, true, None, "16g", "8g"))) {
    (platform: String, offHeapLimitEnabled: Boolean, pySparkMemory: Option[String],
        expectedOverhead: String, expectedPinned: String) =>
      test(s"Qualification uses the correct memory sizing path on $platform when " +
          s"host off-heap limit enabled is $offHeapLimitEnabled") {
        val recommendations = getHostOffHeapLimitMemoryRecommendations(
          platform, offHeapLimitEnabled, pySparkMemory)

        assert(recommendations.get("spark.executor.memoryOverhead").contains(expectedOverhead))
        assert(recommendations.get("spark.rapids.memory.pinnedPool.size").contains(expectedPinned))
      }
  }

  test("Qualification preserves explicit CSP executor overhead with host off-heap limit enabled") {
    val recommendations = getHostOffHeapLimitMemoryRecommendations(
      PlatformNames.EMR,
      offHeapLimitEnabled = true,
      pySparkMemory = Some("4g"),
      explicitExecutorOverhead = Some("6g"))

    assert(recommendations.get("spark.executor.memoryOverhead").contains("6g"))
  }

  test("Qualification derives a RAPIDS host limit with a bounded overhead reserve") {
    val enabled = "spark.rapids.memory.host.offHeapLimit.enabled"
    val size = "spark.rapids.memory.host.offHeapLimit.size"
    val low = getHostOffHeapLimitMemoryRecommendations(PlatformNames.EMR,
      offHeapLimitEnabled = false, pySparkMemory = Some("4g"),
      explicitExecutorOverhead = Some("6144"))
    low(enabled) shouldBe "true"
    low(size) shouldBe "5222m"

    val high = getHostOffHeapLimitMemoryRecommendations(PlatformNames.ONPREM,
      offHeapLimitEnabled = true, explicitExecutorOverhead = Some("64g"), workerMemoryGB = 128L)
    high(enabled) shouldBe "true"
    high(size) shouldBe "56g"

    val disabled = getHostOffHeapLimitMemoryRecommendations(PlatformNames.EMR,
      offHeapLimitEnabled = false, extraEnforced = Map(enabled -> "false"))
    disabled(enabled) shouldBe "false"
    disabled should not contain key (size)

    val explicit = getHostOffHeapLimitMemoryRecommendations(PlatformNames.EMR,
      offHeapLimitEnabled = true, extraEnforced = Map(size -> "7g"))
    explicit(size) shouldBe "7g"
  }

  /**
   * Test to validate onPrem platform with offHeapLimit enabled.
   * This tests the new memory calculation logic with NON_EXECUTOR_MEM and offHeapLimit features.
   */
  test("test onPrem platform with offHeapLimit enabled") {
    // Log events properties
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "4",
      "spark.executor.memory" -> "6144M",
      "spark.executor.instances" -> "20"
    )

    // Enforced Spark properties
    val enforcedSparkProps = Map(
      "spark.executor.cores" -> "20",
      "spark.shuffle.manager" -> "org.apache.spark.shuffle.celeborn.SparkShuffleManager",
      "spark.rapids.sql.multiThreadedRead.numThreads" -> "250",
      "spark.vcore.boost.ratio" -> "4",
      "spark.memory.offHeap.enabled" -> "true",
      "spark.memory.offHeap.size" -> "45g",
      "spark.executor.resource.gpu.amount" -> "1",
      "spark.plugins" -> "com.nvidia.spark.SQLPlugin",
      "spark.rapids.memory.host.offHeapLimit.enabled" -> "true",
      "spark.rapids.memory.host.offHeapLimit.size" -> "80g",
      "spark.sql.adaptive.enabled" -> "true"
    )

      // Build target cluster info with worker configuration and enforced properties
      val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
        cpuCores = Some(20),
        memoryGB = Some(120L), // 120g = 120GB
        gpuCount = Some(1),
        gpuMemory = Some("48g"),
        gpuDevice = Some("l20"),
        enforcedSparkProperties = enforcedSparkProps
      )

      val infoProvider = getMockInfoProvider(
        maxInput = 0.0,
        spilledMetrics = Seq(0),
        jvmGCFractions = Seq(0.0),
        propsFromLog = logEventsProps,
        sparkVersion = Some(testSparkVersion)
      )

    // tuningConfigs:
    //   default:
    //   - name: HEAP_PER_CORE
    //     default: 1g
    //   - name: CONC_GPU_TASKS
    //     max: 2
    val defaultTuningConfigsEntries = List(
      TuningConfigEntry(name = "HEAP_PER_CORE", default = "1g"),
      TuningConfigEntry(name = "CONC_GPU_TASKS", max = "2"),
      TuningConfigEntry(name = "NON_EXECUTOR_MEM", default = "5g")
    )
    val userProvidedTuningConfigs = ToolTestUtils.buildTuningConfigs(
      default = defaultTuningConfigsEntries)

    // Create platform with target cluster info
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    configureEventLogClusterInfoForTest(
      platform = platform,
      numCores = 20,
      numWorkers = 4,
      gpuCount = 1,
      sparkProperties = logEventsProps.toMap
    )

    // Build AutoTuner
    val autoTuner = buildAutoTunerForTests(infoProvider, platform,
      sparkMaster = Some(Kubernetes), userProvidedTuningConfigs = Some(userProvidedTuningConfigs))
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // Per memory tune logic when offHeapLimit is enabled:
    // totalMemoryMinusReserved = 120(enforced) - 5 = 115g
    // sparkOffHeapMemMB = 45g(enforced)
    // overhead = 115g - 20g - 45g = 50g
    // pinned = min( (45(sparkOffHeapMemMB) + 50(overhead) / 4), 20 * 2(OFFHEAP_PER_CORE))
    //        = 24320m
    // Expected results for onPrem with offHeapLimit enabled
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.executor.cores=20
          |--conf spark.executor.instances=4
          |--conf spark.executor.memory=20g
          |--conf spark.executor.memoryOverhead=50g
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.executor.resource.gpu.vendor=nvidia.com
          |--conf spark.locality.wait=0
          |--conf spark.memory.offHeap.enabled=true
          |--conf spark.memory.offHeap.size=45g
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=80g
          |--conf spark.rapids.memory.pinnedPool.size=40g
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=30
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=30
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=2
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=250
          |--conf spark.shuffle.manager=org.apache.spark.shuffle.celeborn.SparkShuffleManager
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.sql.files.maxPartitionBytes=512m
          |--conf spark.task.resource.gpu.amount=0.001
          |--conf spark.vcore.boost.ratio=4
          |
          |Comments:
          |- ${getEnforcedPropertyComment("spark.executor.cores")}
          |- 'spark.executor.memoryOverhead' was not set.
          |- ${getEnforcedPropertyComment("spark.executor.resource.gpu.amount")}
          |- 'spark.executor.resource.gpu.vendor' was not set.
          |- ${getEnforcedPropertyComment("spark.memory.offHeap.enabled")}
          |- ${getEnforcedPropertyComment("spark.memory.offHeap.size")}
          |- ${getEnforcedPropertyComment("spark.plugins")}
          |- ${getEnforcedPropertyComment("spark.rapids.memory.host.offHeapLimit.enabled")}
          |- ${getEnforcedPropertyComment("spark.rapids.memory.host.offHeapLimit.size")}
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- ${getEnforcedPropertyComment("spark.rapids.sql.multiThreadedRead.numThreads")}
          |- ${getEnforcedPropertyComment("spark.shuffle.manager")}
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- ${getEnforcedPropertyComment("spark.sql.adaptive.enabled")}
          |- 'spark.sql.files.maxPartitionBytes' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- ${getEnforcedPropertyComment("spark.vcore.boost.ratio")}
          |- ${classPathComments("rapids.jars.missing")}
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $missingGpuDiscoveryScriptComment
          |""".stripMargin
    // Verify expected results match output
    compareOutput(expectedResults, autoTunerOutput)
  }

  // This test verifies that AutoTuner recommends the correct value for
  // "spark.plugins" property.
  test("test 'spark.plugins' is recommended correctly") {
    // mock the properties loaded from eventLog
    val logEventsProps: mutable.Map[String, String] =
      mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "8",
        "spark.executor.instances" -> "1",
        "spark.executor.memory" -> "32g",
        "spark.sql.shuffle.partitions" -> "200",
        "spark.sql.files.maxPartitionBytes" -> "1g")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val sparkPropsWithMemory = logEventsProps + ("spark.executor.memory" -> "122880MiB")
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM)
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 32,
      execsPerNode = 2,
      numExecs = 8,
      numExecutorNodes = 4,
      sparkProperties = sparkPropsWithMemory.toMap,
      systemProperties = Map.empty
    )
    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.executor.memory=16g
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=96g
          |--conf spark.rapids.memory.pinnedPool.size=8g
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=20
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=20
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=3
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=20
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
          |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- ${classPathComments("rapids.jars.missing")}
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $additionalSparkPluginsComment
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  // This test verifies that Qualification Bootstrap ignores existing
  // "spark.plugins" property and cuDF plugin is added.
  test("test existing 'spark.plugins' are ignored and cuDF plugin is added") {
    // mock the properties loaded from eventLog
    val logEventsProps: mutable.Map[String, String] =
      mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "8",
        "spark.executor.instances" -> "1",
        "spark.executor.memory" -> "32g",
        "spark.sql.shuffle.partitions" -> "200",
        "spark.sql.files.maxPartitionBytes" -> "1g",
        "spark.plugins" -> "com.existing.plugin1,com.existing.plugin2")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM)
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 32,
      execsPerNode = 2,
      numExecs = 8,
      numExecutorNodes = 4,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )
    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.executor.memory=16g
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=13926m
          |--conf spark.rapids.memory.pinnedPool.size=7373m
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=20
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=20
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=3
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=20
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- 'spark.plugins' should include the class name required for the cuDF plugin.
          |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- ${classPathComments("rapids.jars.missing")}
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $additionalSparkPluginsComment
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  // This test verifies that AutoTuner honours enforced values of spark.plugins
  test("test enforced values of 'spark.plugins' are honoured by AutoTuner") {
    // mock the properties loaded from eventLog
    val logEventsProps: mutable.Map[String, String] =
      mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "8",
        "spark.executor.instances" -> "1",
        "spark.executor.memory" -> "32g",
        "spark.sql.shuffle.partitions" -> "200",
        "spark.sql.files.maxPartitionBytes" -> "1g")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))

    // Define 'spark.plugins' as an enforced property
    val enforcedSparkProperties = Map(
      "spark.plugins" -> "com.existing.plugin1,com.existing.plugin2"
    )

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      enforcedSparkProperties = enforcedSparkProperties
    )

    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 32,
      execsPerNode = 2,
      numExecs = 8,
      numExecutorNodes = 4,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )
    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.executor.memory=16g
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.existing.plugin1,com.existing.plugin2
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=13926m
          |--conf spark.rapids.memory.pinnedPool.size=7373m
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=20
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=20
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=3
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=20
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- ${getEnforcedPropertyComment("spark.plugins")}
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- ${classPathComments("rapids.jars.missing")}
          |- ${classPathComments("rapids.shuffle.jars")}
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  test("test multithread read core multiplier category config is specified" +
    " in the target cluster and defined in tuning definitions") {
    // Mock properties from event log
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "4",
      "spark.executor.memory" -> "16g"
    )

    // Define core multiplier property in enforced section
    val enforcedSparkProperties = Map(
      "com.custom.spark.coreMultiplier" -> "2.0"
    )

    // Create tuning definitions for the core multiplier property in the target cluster
    import scala.jdk.CollectionConverters._
    val coreMultiplierTuningDef = TuningEntryDefinition(
      label = "com.custom.spark.coreMultiplier",
      description = "Core multiplier property",
      confType = ConfTypeEnum.Double,
      level = LevelEnum.Cluster,
      category = CategoryEnum.MultiThreadReadCoreMultiplier
    )

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(32),
      memoryGB = Some(128L),
      gpuCount = Some(1),
      gpuMemory = Some("24g"),
      gpuDevice = Some("a100"),
      enforcedSparkProperties = enforcedSparkProperties,
      tuningDefinitions = List(coreMultiplierTuningDef).asJava
    )

    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))

    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 8,
      execsPerNode = 1,
      numExecs = 4,
      numExecutorNodes = 4,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // With multiplier of 2.0 -> From target cluster
    // Expected results should reflect this multiplier in calculations:
    // - multiThreadedRead.numThreads = 32 * 2.0 = 64
    val expectedResults = Seq(
      "--conf com.custom.spark.coreMultiplier=2.0",
      "--conf spark.rapids.sql.multiThreadedRead.numThreads=64",
      "- 'com.custom.spark.coreMultiplier' was user-enforced in the target cluster properties."
    )

    assertExpectedLinesExist(expectedResults, autoTunerOutput)
  }

  test("test multithread read core multiplier category config is specified" +
    " in the event log and defined in tuning definitions") {
    // Mock properties from event log including the core multiplier property
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "4",
      "spark.executor.instances" -> "8",
      "spark.executor.memory" -> "8g",
      "com.custom.spark.coreMultiplier" -> "3.0"
    )

    // Create tuning definitions for the core multiplier property
    import scala.jdk.CollectionConverters._
    val coreMultiplierTuningDef = TuningEntryDefinition(
      label = "com.custom.spark.coreMultiplier",
      description = "Core multiplier property",
      confType = ConfTypeEnum.Double,
      level = LevelEnum.Cluster,
      category = CategoryEnum.MultiThreadReadCoreMultiplier
    )

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(32),
      memoryGB = Some(128L),
      gpuCount = Some(1),
      gpuMemory = Some("24g"),
      gpuDevice = Some("a100"),
      tuningDefinitions = List(coreMultiplierTuningDef).asJava
    )

    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))

    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 4,
      execsPerNode = 1,
      numExecs = 8,
      numExecutorNodes = 8,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // With multiplier of 3.0 -> From event log
    // Expected results should reflect this multiplier in calculations:
    // - multiThreadedRead.numThreads = 32 * 3.0 = 96
    val expectedResults = Seq(
      "--conf spark.rapids.sql.multiThreadedRead.numThreads=96"
    )

    assertExpectedLinesExist(expectedResults, autoTunerOutput)

    // Verify the multiplier property is not in recommendations since it's unchanged
    assert(!autoTunerOutput.contains("--conf com.custom.spark.coreMultiplier=3.0"),
      "Core multiplier property should not appear in recommendations when unchanged from event log")
  }

  test("test multithread read core multiplier category config is specified" +
    " in the event log and but not defined in tuning definitions") {
    // Mock properties from event log including the core multiplier property
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "6",
      "spark.executor.instances" -> "4",
      "spark.executor.memory" -> "12g",
      "com.custom.spark.coreMultiplier" -> "2.5"
    )

    // Create target cluster info WITHOUT tuning definitions for the multiplier property
    // This means the multiplier should be ignored
    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(32),
      memoryGB = Some(128L),
      gpuCount = Some(1),
      gpuMemory = Some("24g"),
      gpuDevice = Some("a100")
    )

    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))

    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 6,
      execsPerNode = 1,
      numExecs = 4,
      numExecutorNodes = 4,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // With NO multiplier specified as property -> Use default multiplier from tuning configs
    // Expected results should reflect normal core calculations
    // - multiThreadedRead.numThreads = 32 * 2 = 64
    val expectedResults = Seq(
      "--conf spark.rapids.sql.multiThreadedRead.numThreads=64"
    )

    assertExpectedLinesExist(expectedResults, autoTunerOutput)
  }

  test("test multithread read core multiplier config is specified in the tuning configs") {
    // Mock properties from event log
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "6",
      "spark.executor.instances" -> "4",
      "spark.executor.memory" -> "12g"
    )

    // Create target cluster info WITHOUT tuning definitions for the multiplier property
    // This means the multiplier should be ignored
    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(32),
      memoryGB = Some(128L),
      gpuCount = Some(1),
      gpuMemory = Some("24g"),
      gpuDevice = Some("a100")
    )

    val defaultTuningConfigsEntries = List(
      TuningConfigEntry(name = "MULTITHREAD_READ_CORE_MULTIPLIER", default = "5"),
      TuningConfigEntry(name = "MULTITHREAD_READ_NUM_THREADS", max = "100")
    )
    val userProvidedTuningConfigs = ToolTestUtils.buildTuningConfigs(
      default = defaultTuningConfigsEntries)

    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))

    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 6,
      execsPerNode = 1,
      numExecs = 4,
      numExecutorNodes = 4,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform,
      userProvidedTuningConfigs = Some(userProvidedTuningConfigs))
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // Use the multiplier from the user-provided tuning configs
    // Expected results should reflect normal core calculations
    // - multiThreadedRead.numThreads = min(100, 32 * 5) = 100
    val expectedResults = Seq(
      "--conf spark.rapids.sql.multiThreadedRead.numThreads=100"
    )

    assertExpectedLinesExist(expectedResults, autoTunerOutput)
  }

  // This test verifies that an error is raised if there are overlapping keys
  // between exclude, preserve and enforced properties. In this case,
  // 'spark.sql.files.maxPartitionBytes' is in both exclude and preserve lists
  // and 'spark.sql.shuffle.partitions' is in both preserve and enforced lists
  test("test exclude, preserve and enforced properties in target cluster with " +
    "overlapping keys raise error") {
    val excludeProperties = List(
      "spark.rapids.sql.concurrentGpuTasks",
      "spark.rapids.shuffle.multiThreaded.writer.threads",
      "spark.rapids.shuffle.multiThreaded.reader.threads",
      "spark.sql.files.maxPartitionBytes"
    )
    val preserveProperties = List(
      "spark.sql.files.maxPartitionBytes",
      "spark.sql.shuffle.partitions"
    )
    val enforcedSparkProperties = Map(
      "spark.sql.shuffle.partitions" -> "800"
    )
    val exception = intercept[IllegalArgumentException] {
      ToolTestUtils.buildTargetClusterInfo(
        cpuCores = Some(16),
        memoryGB = Some(64L),
        gpuCount = Some(1),
        gpuDevice = Some(GpuTypes.A100),
        preserveSparkProperties = preserveProperties,
        enforcedSparkProperties = enforcedSparkProperties,
        excludeSparkProperties = excludeProperties)
    }

    // Verify the exception message contains the expected overlapping keys
    val expectedOverlappingKeys = Set(
      "spark.sql.files.maxPartitionBytes",  // in both exclude and preserve
      "spark.sql.shuffle.partitions"       // in both preserve and enforced
    )

    expectedOverlappingKeys.foreach { key =>
      assert(exception.getMessage.contains(key),
        s"Exception message should contain overlapping key: $key. Message: ${exception.getMessage}")
    }
  }

  test("test preserve properties not found in source") {
    val logEventsProps: mutable.Map[String, String] =
      mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "16",
        "spark.executor.instances" -> "2",
        "spark.executor.memory" -> "40g"
        // Note: spark.sql.shuffle.partitions is NOT in source properties
      )
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))

    // Try to preserve a property that doesn't exist in source
    val preserveProperties = List(
      "spark.sql.shuffle.partitions" // This doesn't exist in source
    )

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(16),
      memoryGB = Some(64L),
      gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.A100),
      preserveSparkProperties = preserveProperties
    )

    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 16,
      execsPerNode = 1,
      numExecs = 2,
      numExecutorNodes = 2,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.executor.memory=32g
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=27852m
          |--conf spark.rapids.memory.pinnedPool.size=8g
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=24
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=24
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=4
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=32
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.sql.files.maxPartitionBytes=512m
          |--conf spark.sql.shuffle.partitions=200
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
          |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.sql.files.maxPartitionBytes' was not set.
          |- ${getPreservedPropertyNotFoundComment("spark.sql.shuffle.partitions")}
          |- 'spark.task.resource.gpu.amount' was not set.
          |- ${classPathComments("rapids.jars.missing")}
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $additionalSparkPluginsComment
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  test("test e2e exclude, preserve and enforced properties in target cluster") {
    val testEventLog = s"$qualLogDir/nds_q72_dataproc_2_2.zstd"

    val excludeProperties = List(
      // Exclude a property that is set in event log
      "spark.master",
      // Exclude a property that is recommended by AutoTuner
      "spark.rapids.sql.concurrentGpuTasks"
    )
    val preserveProperties = List(
      // Preserve a property that is not present in event log
      "spark.task.resource.gpu.amount",
      // Preserve a property that is present and recommended by AutoTuner
      "spark.executor.memory",
      // Preserve a property that is present but not recommended by AutoTuner
      "spark.dataproc.engine"
    )
    val enforcedSparkProperties = Map(
      "spark.sql.shuffle.partitions" -> "800"
    )

    TrampolineUtil.withTempDir { tempDir =>
      val targetClusterInfoFile = ToolTestUtils.createTargetClusterInfoFile(
        tempDir.getAbsolutePath,
        preserveSparkProperties = preserveProperties,
        enforcedSparkProperties = enforcedSparkProperties,
        excludeSparkProperties = excludeProperties)

      val appArgs = new QualificationArgs(Array(
        "--platform",
        PlatformNames.DATAPROC,
        "--target-cluster-info",
        targetClusterInfoFile.toString,
        "--output-directory",
        tempDir.getAbsolutePath,
        "--auto-tuner",
        testEventLog
      ))

      val result = QualificationMain.mainInternal(appArgs)
      assert(!result.isFailed)
      val appId = result.appSummaries.headOption.map(_.appId)
        .getOrElse(throw new TestFailedException("No appId found in the result", 0))

      // 1. Verify that enforced properties appear in the combined tuning log
      val combinedResultPath = Paths.get(
        QualReportGenConfProvider.getTuningReportPath(tempDir.getAbsolutePath),
        s"$appId.conf"
      ).toString
      val actualCombinedResults = FSUtils.readFileContentAsUTF8(combinedResultPath)

      enforcedSparkProperties.keys.foreach { propertyName =>
        assert(actualCombinedResults.contains(s"--conf $propertyName="),
          s"Property $propertyName should appear in tuning log")
      }

      excludeProperties.foreach { propertyName =>
        assert(!actualCombinedResults.contains(s"--conf $propertyName="),
          s"Excluded Property $propertyName should NOT appear in tuning log")
      }

      // 2. Verify the tuning results contain expected properties and comments
      val tuningResultPath = Paths.get(
        QualReportGenConfProvider.getTuningReportPath(tempDir.getAbsolutePath),
        s"$appId.log"
      ).toString
      val actualTuningResults = FSUtils.readFileContentAsUTF8(tuningResultPath)

      // scalastyle:off line.size.limit
      val expectedResults =
        s"""|
            |### Recommended SPARK Configuration on GPU Cluster for App: $appId ###
            |
            |Spark Properties:
            |--conf spark.dataproc.engine=default
            |--conf spark.dataproc.enhanced.execution.enabled=true
            |--conf spark.dataproc.enhanced.optimizer.enabled=true
            |--conf spark.executor.cores=16
            |--conf spark.executor.instances=8
            |--conf spark.executor.memory=40g
            |--conf spark.executor.memoryOverhead=11468m
            |--conf spark.executor.resource.gpu.amount=1
            |--conf spark.locality.wait=0
            |--conf spark.plugins=com.nvidia.spark.SQLPlugin
            |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
            |--conf spark.rapids.memory.host.offHeapLimit.size=9747m
            |--conf spark.rapids.memory.pinnedPool.size=3686m
            |--conf spark.rapids.shuffle.multiThreaded.reader.threads=28
            |--conf spark.rapids.shuffle.multiThreaded.writer.threads=28
            |--conf spark.rapids.sql.batchSizeBytes=1g
            |--conf spark.rapids.sql.enabled=true
            |--conf spark.rapids.sql.format.parquet.multithreaded.combine.waitTime=1000
            |--conf spark.rapids.sql.multiThreadedRead.numThreads=80
            |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
            |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=800
            |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
            |--conf spark.sql.adaptive.coalescePartitions.parallelismFirst=false
            |--conf spark.sql.adaptive.enabled=true
            |--conf spark.sql.files.maxPartitionBytes=1644m
            |--conf spark.sql.shuffle.partitions=800
            |--conf spark.task.resource.gpu.amount=0.001
            |
            |Comments:
            |- ${getPreservedPropertyComment("spark.dataproc.engine")}
            |- ${getPreservedPropertyComment("spark.executor.memory")}
            |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
            |- ${getExcludedPropertyComment("spark.master")}
            |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
            |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
            |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
            |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
            |- 'spark.rapids.memory.pinnedPool.size' was not set.
            |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
            |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
            |- 'spark.rapids.sql.batchSizeBytes' was not set.
            |- ${getExcludedPropertyComment("spark.rapids.sql.concurrentGpuTasks")}
            |- 'spark.rapids.sql.format.parquet.multithreaded.combine.waitTime' was not set.
            |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
            |- $shuffleManagerCommentForQualification
            |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
            |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
            |- 'spark.sql.files.maxPartitionBytes' was not set.
            |- ${getEnforcedPropertyComment("spark.sql.shuffle.partitions")}
            |- 'spark.task.resource.gpu.amount' was not set.
            |- ${getPreservedPropertyNotFoundComment("spark.task.resource.gpu.amount")}
            |- ${classPathComments("rapids.jars.missing")}
            |- ${classPathComments("rapids.shuffle.jars")}
            |- $additionalSparkPluginsComment
            |""".stripMargin.trim
      // scalastyle:on line.size.limit
      compareOutput(expectedResults, actualTuningResults)
    }
  }

  /**
   * Test that AutoTuner recommends increasing 'spark.sql.shuffle.partitions' when shuffle stage
   * spilling is detected. For example, if the original value is 200 and spilling occurs, the
   * recommended value should be higher (e.g., 400).
   */
  test("test AutoTuner increases shuffle partitions recommendation when shuffle stage" +
    " spilling is detected") {
    // mock the properties loaded from eventLog
    val logEventsProps: mutable.Map[String, String] =
      mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "8",
        "spark.executor.instances" -> "1",
        "spark.executor.memory" -> "32g",
        "spark.sql.shuffle.partitions" -> "200",
        "spark.sql.files.maxPartitionBytes" -> "1g")
    val infoProvider = getMockInfoProvider(3.7449728E7, Seq(1000L, 1000L), Seq(0.4, 0.4),
      logEventsProps, Some(testSparkVersion), shuffleStagesWithPosSpilling = Set(1))

    // Define 'spark.plugins' as an enforced property
    val enforcedSparkProperties = Map(
      "spark.plugins" -> "com.existing.plugin1,com.existing.plugin2"
    )

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      enforcedSparkProperties = enforcedSparkProperties
    )

    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 32,
      execsPerNode = 2,
      numExecs = 8,
      numExecutorNodes = 4,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )
    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.executor.memory=16g
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.existing.plugin1,com.existing.plugin2
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=13926m
          |--conf spark.rapids.memory.pinnedPool.size=7373m
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=20
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=20
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=3
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=20
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=400
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.sql.files.maxPartitionBytes=3669m
          |--conf spark.sql.shuffle.partitions=400
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- ${getEnforcedPropertyComment("spark.plugins")}
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- Average JVM GC time is very high. Other Garbage Collectors can be used for better performance.
          |- ${classPathComments("rapids.jars.missing")}
          |- $shufflePartitionsCommentForSpilling
          |- ${classPathComments("rapids.shuffle.jars")}
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  // Test AutoTuner recommends adjusting dynamic allocation properties when dynamic allocation
  // is enabled based on the formula:  max(1, floor(CPU_value × CPU_cores / GPU_cores)).
  test("test AutoTuner recommends dynamic allocation properties when enabled") {
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "20",
      "spark.executor.memory" -> "16g",
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.dynamicAllocation.initialExecutors" -> "12",
      "spark.dynamicAllocation.minExecutors" -> "12",
      "spark.dynamicAllocation.maxExecutors" -> "30"
    )

    val expectedAdjustedProperties = List(
      // 'spark.dynamicAllocation.initialExecutors' is excluded from this list since in this
      // case its final value is not determined by the formula but by the recommended value
      // from 'executor.instances'.
      "spark.dynamicAllocation.minExecutors",
      "spark.dynamicAllocation.maxExecutors"
    )

    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val platform = PlatformFactory.createInstance(PlatformNames.EMR)
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 8,
      execsPerNode = 4,
      numExecs = 20,
      numExecutorNodes = 5,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.driver.extraJavaOptions=-XX:-UseTransparentHugePages
          |--conf spark.dynamicAllocation.initialExecutors=10
          |--conf spark.dynamicAllocation.maxExecutors=15
          |--conf spark.dynamicAllocation.minExecutors=6
          |--conf spark.executor.cores=16
          |--conf spark.executor.extraJavaOptions=-XX:-UseTransparentHugePages
          |--conf spark.executor.instances=10
          |--conf spark.executor.memory=32g
          |--conf spark.executor.memoryOverhead=13107m
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=11140m
          |--conf spark.rapids.memory.pinnedPool.size=4915m
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=28
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=28
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=3
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.format.parquet.multithreaded.combine.waitTime=1000
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=80
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.sql.files.maxPartitionBytes=512m
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.driver.extraJavaOptions' was not set.
          |- 'spark.executor.extraJavaOptions' was not set.
          |- 'spark.executor.memoryOverhead' was not set.
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
          |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.format.parquet.multithreaded.combine.waitTime' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.sql.files.maxPartitionBytes' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- Set 'spark.driver.extraJavaOptions=-XX:-UseTransparentHugePages' to disable Transparent Huge Pages (THP) for EMR. This recommendation does not preserve existing driver JVM options; append any additional options manually. To view the source extraJavaOptions, please refer to spark_properties.csv in the tool output.
          |- Set 'spark.executor.extraJavaOptions=-XX:-UseTransparentHugePages' to disable Transparent Huge Pages (THP) for EMR. This recommendation does not preserve existing executor JVM options; append any additional options manually. To view the source extraJavaOptions, please refer to spark_properties.csv in the tool output.
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $additionalSparkPluginsComment
          |- ${commentForDynamicAllocationAdjustment(expectedAdjustedProperties, 8, 16)}
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  test("test AutoTuner does not recommend dynamic allocation properties when disabled") {
    val logEventsProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "4",
      "spark.executor.memory" -> "16g",
      "spark.dynamicAllocation.enabled" -> "false",
      "spark.dynamicAllocation.initialExecutors" -> "10",
      "spark.dynamicAllocation.minExecutors" -> "5",
      "spark.dynamicAllocation.maxExecutors" -> "20"
    )

    val infoProviderDisabled = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val platformDisabled = PlatformFactory.createInstance(PlatformNames.ONPREM)
    platformDisabled.configureClusterInfoFromEventLog(
      coresPerExecutor = 32,
      execsPerNode = 2,
      numExecs = 8,
      numExecutorNodes = 4,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProviderDisabled, platformDisabled)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    // scalastyle:off line.size.limit
    val expectedResults =
      s"""
        |Spark Properties:
        |--conf spark.executor.memory=[FILL_IN_VALUE]
        |--conf spark.executor.resource.gpu.amount=1
        |--conf spark.locality.wait=0
        |--conf spark.plugins=com.nvidia.spark.SQLPlugin
        |--conf spark.rapids.memory.pinnedPool.size=[FILL_IN_VALUE]
        |--conf spark.rapids.shuffle.multiThreaded.reader.threads=20
        |--conf spark.rapids.shuffle.multiThreaded.writer.threads=20
        |--conf spark.rapids.sql.batchSizeBytes=1g
        |--conf spark.rapids.sql.concurrentGpuTasks=3
        |--conf spark.rapids.sql.enabled=true
        |--conf spark.rapids.sql.multiThreadedRead.numThreads=20
        |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
        |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
        |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
        |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
        |--conf spark.sql.files.maxPartitionBytes=512m
        |--conf spark.task.resource.gpu.amount=0.001
        |
        |Comments:
        |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
        |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
        |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
        |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
        |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
        |- 'spark.rapids.sql.batchSizeBytes' was not set.
        |- 'spark.rapids.sql.enabled' was not set.
        |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
        |- 'spark.shuffle.manager' is not recommended because the Spark version on the GPU cluster is unknown during Qualification.
        |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
        |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
        |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
        |- 'spark.sql.files.maxPartitionBytes' was not set.
        |- 'spark.task.resource.gpu.amount' was not set.
        |- ${notEnoughMemCommentForKey("spark.executor.memory")}
        |- ${notEnoughMemCommentForKey("spark.rapids.memory.pinnedPool.size")}
        |- ${classPathComments("rapids.jars.missing")}
        |- ${classPathComments("rapids.shuffle.jars")}
        |- ${notEnoughMemComment(22118, includeOffHeapAdvice = false)}
        |- $additionalSparkPluginsComment
        |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  // Test AutoTuner honours target cluster values for dynamic allocation properties
  // enforced properties: initialExecutors and minExecutors
  // preserve properties from source: maxExecutors
  test("test AutoTuner honours target cluster values for dynamic allocation properties") {
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "20",
      "spark.executor.memory" -> "16g",
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.dynamicAllocation.initialExecutors" -> "12",
      "spark.dynamicAllocation.minExecutors" -> "12",
      "spark.dynamicAllocation.maxExecutors" -> "30"
    )

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      enforcedSparkProperties = Map(
        "spark.dynamicAllocation.initialExecutors" -> "10",
        "spark.dynamicAllocation.minExecutors" -> "5"
      ),
      preserveSparkProperties = List(
        "spark.dynamicAllocation.maxExecutors"
      )
    )
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val platform = PlatformFactory.createInstance(PlatformNames.EMR, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 8,
      execsPerNode = 4,
      numExecs = 20,
      numExecutorNodes = 5,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.driver.extraJavaOptions=-XX:-UseTransparentHugePages
          |--conf spark.dynamicAllocation.initialExecutors=10
          |--conf spark.dynamicAllocation.maxExecutors=30
          |--conf spark.dynamicAllocation.minExecutors=5
          |--conf spark.executor.cores=16
          |--conf spark.executor.extraJavaOptions=-XX:-UseTransparentHugePages
          |--conf spark.executor.instances=10
          |--conf spark.executor.memory=32g
          |--conf spark.executor.memoryOverhead=13107m
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=11140m
          |--conf spark.rapids.memory.pinnedPool.size=4915m
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=28
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=28
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=3
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.format.parquet.multithreaded.combine.waitTime=1000
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=80
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.sql.files.maxPartitionBytes=512m
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.driver.extraJavaOptions' was not set.
          |- ${getEnforcedPropertyComment("spark.dynamicAllocation.initialExecutors")}
          |- ${getPreservedPropertyComment("spark.dynamicAllocation.maxExecutors")}
          |- ${getEnforcedPropertyComment("spark.dynamicAllocation.minExecutors")}
          |- 'spark.executor.extraJavaOptions' was not set.
          |- 'spark.executor.memoryOverhead' was not set.
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
          |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.format.parquet.multithreaded.combine.waitTime' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.sql.files.maxPartitionBytes' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- Set 'spark.driver.extraJavaOptions=-XX:-UseTransparentHugePages' to disable Transparent Huge Pages (THP) for EMR. This recommendation does not preserve existing driver JVM options; append any additional options manually. To view the source extraJavaOptions, please refer to spark_properties.csv in the tool output.
          |- Set 'spark.executor.extraJavaOptions=-XX:-UseTransparentHugePages' to disable Transparent Huge Pages (THP) for EMR. This recommendation does not preserve existing executor JVM options; append any additional options manually. To view the source extraJavaOptions, please refer to spark_properties.csv in the tool output.
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $additionalSparkPluginsComment
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  // Test AutoTuner bumps executor instances when dynamic allocation minExecutors is enforced
  test("test AutoTuner bumps executor instances when dynamic allocation minExecutor is enforced") {
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "20",
      "spark.executor.memory" -> "16g",
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.dynamicAllocation.initialExecutors" -> "12",
      "spark.dynamicAllocation.minExecutors" -> "12"
    )

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      enforcedSparkProperties = Map(
        "spark.dynamicAllocation.minExecutors" -> "14"
      )
    )
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val platform = PlatformFactory.createInstance(PlatformNames.EMR, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 8,
      execsPerNode = 4,
      numExecs = 20,
      numExecutorNodes = 5,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    val autoTuner = buildAutoTunerForTests(infoProvider, platform)
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)

    // scalastyle:off line.size.limit
    val expectedResults =
      s"""|
          |Spark Properties:
          |--conf spark.driver.extraJavaOptions=-XX:-UseTransparentHugePages
          |--conf spark.dynamicAllocation.initialExecutors=14
          |--conf spark.dynamicAllocation.minExecutors=14
          |--conf spark.executor.cores=16
          |--conf spark.executor.extraJavaOptions=-XX:-UseTransparentHugePages
          |--conf spark.executor.instances=14
          |--conf spark.executor.memory=32g
          |--conf spark.executor.memoryOverhead=13107m
          |--conf spark.executor.resource.gpu.amount=1
          |--conf spark.locality.wait=0
          |--conf spark.plugins=com.nvidia.spark.SQLPlugin
          |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
          |--conf spark.rapids.memory.host.offHeapLimit.size=11140m
          |--conf spark.rapids.memory.pinnedPool.size=4915m
          |--conf spark.rapids.shuffle.multiThreaded.reader.threads=28
          |--conf spark.rapids.shuffle.multiThreaded.writer.threads=28
          |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
          |--conf spark.rapids.sql.batchSizeBytes=1g
          |--conf spark.rapids.sql.concurrentGpuTasks=3
          |--conf spark.rapids.sql.enabled=true
          |--conf spark.rapids.sql.format.parquet.multithreaded.combine.waitTime=1000
          |--conf spark.rapids.sql.multiThreadedRead.numThreads=80
          |--conf spark.shuffle.io.numConnectionsPerPeer=4
          |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
          |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
          |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
          |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
          |--conf spark.sql.files.maxPartitionBytes=512m
          |--conf spark.task.resource.gpu.amount=0.001
          |
          |Comments:
          |- 'spark.driver.extraJavaOptions' was not set.
          |- ${getEnforcedPropertyComment("spark.dynamicAllocation.minExecutors")}
          |- 'spark.executor.extraJavaOptions' was not set.
          |- 'spark.executor.memoryOverhead' was not set.
          |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
          |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
          |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
          |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
          |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
          |- 'spark.rapids.memory.pinnedPool.size' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
          |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
          |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
          |- 'spark.rapids.sql.batchSizeBytes' was not set.
          |- 'spark.rapids.sql.enabled' was not set.
          |- 'spark.rapids.sql.format.parquet.multithreaded.combine.waitTime' was not set.
          |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
          |- $skipMergeConnectionsComment
          |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
          |- $shuffleManagerCommentForQualification
          |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
          |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
          |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
          |- 'spark.sql.files.maxPartitionBytes' was not set.
          |- 'spark.task.resource.gpu.amount' was not set.
          |- Set 'spark.driver.extraJavaOptions=-XX:-UseTransparentHugePages' to disable Transparent Huge Pages (THP) for EMR. This recommendation does not preserve existing driver JVM options; append any additional options manually. To view the source extraJavaOptions, please refer to spark_properties.csv in the tool output.
          |- Set 'spark.executor.extraJavaOptions=-XX:-UseTransparentHugePages' to disable Transparent Huge Pages (THP) for EMR. This recommendation does not preserve existing executor JVM options; append any additional options manually. To view the source extraJavaOptions, please refer to spark_properties.csv in the tool output.
          |- ${classPathComments("rapids.shuffle.jars")}
          |- $additionalSparkPluginsComment
          |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  // Test multiple scenarios with different core ratios
  private val dynamicAllocationTestCases = Table[
    Int, Int, DynamicAllocationInfo, Option[DynamicAllocationInfo]
  ](
    (
      "cpuCores", "gpuCores",
      "cpuInfo", "gpuInfoOpt"
    ),
    // Case 1: CPU cores > GPU cores: Increase number of executors
    // Source: initial=10, min=2, max=20 -> adjustRatio=2.0 -> initial=20, min=4, max=40
    (
      16, 8,
      DynamicAllocationInfo(enabled = true, "20", "2", "10"),
      Some(DynamicAllocationInfo(enabled = true, "40", "4", "20"))
    ),
    // Case 2: CPU cores < GPU cores: Decrease number of executors
    // Source: initial=8, min=4, max=16 -> adjustRatio=0.25 -> initial=2, min=1, max=4
    (
      4, 16,
      DynamicAllocationInfo(enabled = true, "16", "4", "8"),
      Some(DynamicAllocationInfo(enabled = true, "4", "1", "2"))
    ),
    // Case 3: CPU cores = GPU cores: No change in number of executors
    (
      8, 8,
      DynamicAllocationInfo(enabled = true, "12", "3", "6"),
      None
    )
  )

  forAll(dynamicAllocationTestCases) {
    (cpuCores: Int, gpuCores: Int, cpuInfo: DynamicAllocationInfo,
     gpuInfoOpt: Option[DynamicAllocationInfo]) => {
      def getMemoryGbFromCores(cores: Int, heapPerCoreGb: Double = 3.0): Int = {
        math.floor(cores * heapPerCoreGb).toInt
      }
      val execsPerNode = 2
      val testName = s"CPU $cpuCores cores to GPU $gpuCores cores"
      test(s"test dynamic allocation formula calculation for $testName") {
        val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
          "spark.executor.cores" -> cpuCores.toString,
          "spark.executor.instances" -> cpuInfo.initial,
          "spark.executor.memory" -> s"${getMemoryGbFromCores(cpuCores)}g",
          "spark.dynamicAllocation.enabled" -> "true",
          "spark.dynamicAllocation.initialExecutors" -> cpuInfo.initial,
          "spark.dynamicAllocation.minExecutors" -> cpuInfo.min,
          "spark.dynamicAllocation.maxExecutors" -> cpuInfo.max
        )

        val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
          cpuCores = Some(gpuCores),
          memoryGB = Some(getMemoryGbFromCores(gpuCores)),
          gpuCount = Some(1),
          gpuDevice = Some("a100")
        )
        val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
          logEventsProps, Some(testSparkVersion))
        val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
        platform.configureClusterInfoFromEventLog(
          coresPerExecutor = cpuCores,
          execsPerNode = execsPerNode,
          numExecs = cpuInfo.initial.toInt,
          numExecutorNodes = math.floor(cpuInfo.initial.toDouble / execsPerNode).toInt,
          sparkProperties = logEventsProps.toMap,
          systemProperties = Map.empty
        )

        val autoTuner = buildAutoTunerForTests(infoProvider, platform)
        val (properties, comments) = autoTuner.getRecommendedProperties()
        gpuInfoOpt match {
          case Some(gpuInfo) =>
            val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
            val expectedProperties = Seq(
              ("spark.dynamicAllocation.initialExecutors", gpuInfo.initial),
              ("spark.dynamicAllocation.minExecutors", gpuInfo.min),
              ("spark.dynamicAllocation.maxExecutors", gpuInfo.max)
            )
            val expectedResults = expectedProperties.map { case (k, v) => s"--conf $k=$v" } :+
              commentForDynamicAllocationAdjustment(expectedProperties.map(_._1).toList, cpuCores,
                gpuCores)
            assertExpectedLinesExist(expectedResults, autoTunerOutput)
          case None =>
            assert(!properties.exists(_.name.contains("spark.dynamicAllocation")),
              "Dynamic allocation properties should not be recommended for this test case")
        }
      }
    }
  }

  test("source cores preserving strategy keeps dynamic allocation executor counts") {
    val sourceProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "32",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "64g",
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.dynamicAllocation.initialExecutors" -> "2",
      "spark.dynamicAllocation.minExecutors" -> "1",
      "spark.dynamicAllocation.maxExecutors" -> "4")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0), sourceProps,
      Some(testSparkVersion))
    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(16), memoryGB = Some(128L), gpuCount = Some(2),
      gpuDevice = Some(GpuTypes.L4))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 32,
      execsPerNode = 2,
      numExecs = 2,
      numExecutorNodes = 1,
      sparkProperties = sourceProps.toMap,
      systemProperties = Map.empty)
    val tuningConfigs = ToolTestUtils.buildTuningConfigs(qualification = List(
      TuningConfigEntry(name = "CLUSTER_SIZING_STRATEGY",
        default = SourceCoresPreservingStrategy.getNameAsString)))
    val autoTuner = buildAutoTunerForTests(infoProvider, platform,
      userProvidedTuningConfigs = Some(tuningConfigs))
    val (properties, comments) = autoTuner.getRecommendedProperties(
      showOnlyUpdatedProps = false)
    val values = properties.map(p => p.name -> p.getTuneValue()).toMap

    assert(values("spark.executor.cores") == "8")
    assert(values("spark.executor.instances") == "2")
    assert(values("spark.dynamicAllocation.initialExecutors") == "2")
    assert(values("spark.dynamicAllocation.minExecutors") == "1")
    assert(values("spark.dynamicAllocation.maxExecutors") == "4")
    assert(!comments.exists(_.comment.contains("Tuned dynamic allocation properties")))
  }

  test("constant GPU count strategy keeps dynamic allocation executor counts") {
    val sourceProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "2",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "8g",
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.dynamicAllocation.initialExecutors" -> "2",
      "spark.dynamicAllocation.minExecutors" -> "1",
      "spark.dynamicAllocation.maxExecutors" -> "2")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0), sourceProps,
      Some(testSparkVersion))
    val target = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(4), memoryGB = Some(64L), gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.L4))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(target))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 2, execsPerNode = 1, numExecs = 2, numExecutorNodes = 2,
      sparkProperties = sourceProps.toMap, systemProperties = Map.empty)
    val config = ToolTestUtils.buildTuningConfigs(qualification = List(
      TuningConfigEntry(name = "CLUSTER_SIZING_STRATEGY",
        default = ConstantGpuCountStrategy.getNameAsString)))
    val tuner = buildAutoTunerForTests(infoProvider, platform,
      userProvidedTuningConfigs = Some(config))
    val (properties, _) = tuner.getRecommendedProperties(showOnlyUpdatedProps = false)
    val values = properties.map(p => p.name -> p.getTuneValue()).toMap

    platform.recommendedClusterInfo.get.numExecutors shouldBe 2
    values("spark.executor.cores") shouldBe "4"
    values("spark.executor.instances") shouldBe "2"
    values("spark.dynamicAllocation.initialExecutors") shouldBe "2"
    values("spark.dynamicAllocation.minExecutors") shouldBe "1"
    values("spark.dynamicAllocation.maxExecutors") shouldBe "2"
  }

  test("constant GPU count keeps an enforced executor count above the source allocation max") {
    val sourceProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "2",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "8g",
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.dynamicAllocation.initialExecutors" -> "2",
      "spark.dynamicAllocation.minExecutors" -> "1",
      "spark.dynamicAllocation.maxExecutors" -> "2")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0), sourceProps,
      Some(testSparkVersion))
    val target = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(4), memoryGB = Some(64L), gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.L4),
      enforcedSparkProperties = Map("spark.executor.instances" -> "5"))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(target))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 2, execsPerNode = 1, numExecs = 2, numExecutorNodes = 2,
      sparkProperties = sourceProps.toMap, systemProperties = Map.empty)
    val config = ToolTestUtils.buildTuningConfigs(qualification = List(
      TuningConfigEntry(name = "CLUSTER_SIZING_STRATEGY",
        default = ConstantGpuCountStrategy.getNameAsString)))
    val tuner = buildAutoTunerForTests(infoProvider, platform,
      userProvidedTuningConfigs = Some(config))
    val (properties, _) = tuner.getRecommendedProperties(showOnlyUpdatedProps = false)
    val values = properties.map(p => p.name -> p.getTuneValue()).toMap

    platform.recommendedClusterInfo.get.numExecutors shouldBe 5
    values("spark.executor.instances") shouldBe "5"
    values("spark.dynamicAllocation.initialExecutors") shouldBe "5"
    values("spark.dynamicAllocation.maxExecutors") shouldBe "5"
  }

  test("test dynamic allocation recommendations handle zero and negative values") {
    // Test case with edge values
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "4",
      "spark.executor.instances" -> "4",
      "spark.executor.memory" -> "16g",
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.dynamicAllocation.initialExecutors" -> "0",
      "spark.dynamicAllocation.minExecutors" -> "-1",
      "spark.dynamicAllocation.maxExecutors" -> "8"
    )

    val adjustedProperties = List(
      // Only 'spark.dynamicAllocation.maxExecutors' will be adjusted
      // based on the ratio calculation since the other values are zero or negative.
      "spark.dynamicAllocation.maxExecutors"
    )

    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(16), memoryGB = Some(64L), gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.L4))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 4,
      execsPerNode = 2,
      numExecs = 8,
      numExecutorNodes = 4,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    // Keep total cores fixed to test scaling from 4 to 16 cores, including zero and
    // negative allocation settings. The target worker supplies enough memory for 16 cores.
    val tuningConfigs = ToolTestUtils.buildTuningConfigs(qualification = List(
      TuningConfigEntry(name = "CLUSTER_SIZING_STRATEGY",
        default = ConstantTotalCoresStrategy.getNameAsString)))
    val autoTuner = buildAutoTunerForTests(infoProvider, platform,
      userProvidedTuningConfigs = Some(tuningConfigs))
    val (properties, comments) = autoTuner.getRecommendedProperties()
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    // scalastyle:off line.size.limit
    val expectedResults =
      s"""
         |Spark Properties:
         |--conf spark.dynamicAllocation.initialExecutors=2
         |--conf spark.dynamicAllocation.maxExecutors=2
         |--conf spark.dynamicAllocation.minExecutors=1
         |--conf spark.executor.cores=16
         |--conf spark.executor.instances=2
         |--conf spark.executor.memory=32g
         |--conf spark.executor.resource.gpu.amount=1
         |--conf spark.locality.wait=0
         |--conf spark.plugins=com.nvidia.spark.SQLPlugin
         |--conf spark.rapids.memory.host.offHeapLimit.enabled=true
         |--conf spark.rapids.memory.host.offHeapLimit.size=27852m
         |--conf spark.rapids.memory.pinnedPool.size=8g
         |--conf spark.rapids.shuffle.multiThreaded.reader.threads=24
         |--conf spark.rapids.shuffle.multiThreaded.writer.threads=24
         |--conf spark.rapids.shuffle.multithreaded.skipMerge=true
         |--conf spark.rapids.sql.batchSizeBytes=1g
         |--conf spark.rapids.sql.concurrentGpuTasks=3
         |--conf spark.rapids.sql.enabled=true
         |--conf spark.rapids.sql.multiThreadedRead.numThreads=32
         |--conf spark.shuffle.io.numConnectionsPerPeer=4
         |--conf spark.sql.adaptive.advisoryPartitionSizeInBytes=128m
         |--conf spark.sql.adaptive.autoBroadcastJoinThreshold=[FILL_IN_VALUE]
         |--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=200
         |--conf spark.sql.adaptive.coalescePartitions.minPartitionSize=4m
         |--conf spark.sql.files.maxPartitionBytes=512m
         |--conf spark.task.resource.gpu.amount=0.001
         |
         |Comments:
         |- 'spark.executor.resource.gpu.amount' should be set to allow Spark to schedule GPU resources.
         |- 'spark.plugins' should be set to the class name required for the cuDF plugin.
         |  Refer to: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
         |- 'spark.rapids.memory.host.offHeapLimit.enabled' was not set.
         |- 'spark.rapids.memory.host.offHeapLimit.size' was not set.
         |- 'spark.rapids.memory.pinnedPool.size' was not set.
         |- 'spark.rapids.shuffle.multiThreaded.reader.threads' was not set.
         |- 'spark.rapids.shuffle.multiThreaded.writer.threads' was not set.
         |- 'spark.rapids.shuffle.multithreaded.skipMerge' was not set.
         |- 'spark.rapids.sql.batchSizeBytes' was not set.
         |- 'spark.rapids.sql.enabled' was not set.
         |- 'spark.rapids.sql.multiThreadedRead.numThreads' was not set.
         |- $skipMergeConnectionsComment
         |- 'spark.shuffle.io.numConnectionsPerPeer' was not set.
         |- 'spark.shuffle.manager' is not recommended because the Spark version on the GPU cluster is unknown during Qualification.
         |- 'spark.sql.adaptive.advisoryPartitionSizeInBytes' was not set.
         |- 'spark.sql.adaptive.autoBroadcastJoinThreshold' was not set.
         |- 'spark.sql.adaptive.coalescePartitions.initialPartitionNum' was not set.
         |- 'spark.sql.files.maxPartitionBytes' was not set.
         |- 'spark.task.resource.gpu.amount' was not set.
         |- ${classPathComments("rapids.jars.missing")}
         |- ${classPathComments("rapids.shuffle.jars")}
         |- $additionalSparkPluginsComment
         |- ${commentForDynamicAllocationAdjustment(adjustedProperties, 4, 16)}
         |""".stripMargin
    // scalastyle:on line.size.limit
    compareOutput(expectedResults, autoTunerOutput)
  }

  // Source: 8 cores, 18 executors (from event log),
  // target: a supplied worker with 16 cores and 64 GB memory.
  // ConstantTotalCoresStrategy preserves total core count:
  //   ceil(8*18/16) = 9 executor instances.
  // initialExecutors is boosted to match executor.instances
  //   max(floor(8*0.5),9)=9.
  // maxExecutors is independently scaled by core ratio
  //   floor(9*0.5)=4.
  // Violation: initial(9) > max(4). Enforcement caps to 4.
  test("dynamic allocation enforces invariant " +
      "with ConstantTotalCoresStrategy") {
    val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "18",
      "spark.executor.memory" -> "16g",
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.dynamicAllocation.initialExecutors" -> "8",
      "spark.dynamicAllocation.minExecutors" -> "4",
      "spark.dynamicAllocation.maxExecutors" -> "9"
    )

    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
      logEventsProps, Some(testSparkVersion))
    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(16), memoryGB = Some(64L), gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.L4))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(targetClusterInfo))
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 8,
      execsPerNode = 2,
      numExecs = 18,
      numExecutorNodes = 9,
      sparkProperties = logEventsProps.toMap,
      systemProperties = Map.empty
    )

    // Keep total cores fixed so scaling from 8 to 16 cores puts initialExecutors above
    // maxExecutors. The supplied target worker keeps the memory recommendation feasible.
    val tuningConfigs = ToolTestUtils.buildTuningConfigs(qualification = List(
      TuningConfigEntry(name = "CLUSTER_SIZING_STRATEGY",
        default = ConstantTotalCoresStrategy.getNameAsString)))
    val autoTuner = buildAutoTunerForTests(infoProvider, platform,
      userProvidedTuningConfigs = Some(tuningConfigs))
    val (properties, comments) =
      autoTuner.getRecommendedProperties()
    properties.find(_.name == "spark.executor.memory").map(_.getTuneValue()) shouldBe Some("32g")
    // After enforcement: initial capped from 9 to 4,
    // max=floor(9*0.5)=4, min=max(1,floor(4*0.5))=2
    assertDynamicAllocationRecommendations(properties, comments,
      DynamicAllocationInfo(
        enabled = true, max = "4", min = "2",
        initial = "4"))
  }

  test("test CSP platform with OnPrem-style target cluster specs") {
    // Verify that CSP platforms can accept OnPrem-style target cluster specifications
    // (cpuCores/memoryGB/GPU) as a fallback when instanceType is not provided.
    TrampolineUtil.withTempDir { tempDir =>
      val targetClusterInfoFile = ToolTestUtils.createTargetClusterInfoFile(
        tempDir.getAbsolutePath,
        cpuCores = Some(16),
        memoryGB = Some(64L),
        gpuCount = Some(1),
        gpuDevice = Some(GpuTypes.L4))

      val appArgs = new QualificationArgs(Array(
        "--platform",
        PlatformNames.DATAPROC,
        "--target-cluster-info",
        targetClusterInfoFile.toString,
        "--output-directory",
        tempDir.getAbsolutePath,
        qualLogDir))

      // Qualification should run with success status
      val result = QualificationMain.mainInternal(appArgs)
      val appStatus = result.appStatus.head
      // Using hardcoded string since we do not have an enum for app statuses
      assert(appStatus.status == "SUCCESS")
    }
  }

  test("test CSP platform with invalid instance type results in failure") {
    // Verify that providing an invalid instance type on a CSP platform results in a failure.
    TrampolineUtil.withTempDir { tempDir =>
      val targetClusterInfoFile = ToolTestUtils.createTargetClusterInfoFile(
        tempDir.getAbsolutePath,
        workerNodeInstanceType = Some("invalid-instance-type-99"),
        gpuCount = Some(1))

      val appArgs = new QualificationArgs(Array(
        "--platform",
        PlatformNames.DATAPROC,
        "--target-cluster-info",
        targetClusterInfoFile.toString,
        "--output-directory",
        tempDir.getAbsolutePath,
        qualLogDir))

      // Qualification should fail with failure status
      val result = QualificationMain.mainInternal(appArgs)
      val appStatus = result.appStatus.head
      // Using hardcoded string since we do not have an enum for app statuses
      assert(appStatus.status == "FAILURE")
      assert(appStatus.message.contains(
        classOf[MatchingInstanceTypeNotFoundException].getSimpleName))
    }
  }

  // Regression test for https://github.com/NVIDIA/cudf-spark-tools/issues/2040
  // GPU device type check should be case insensitive. Mixed-case names like "A10G"
  // should resolve correctly through the full AutoTuner pipeline.
  forAll(Table("gpuDevice", "A10G", "a10g", "T4", "t4")) { (gpuName: String) =>
    test(s"GPU device lookup is case insensitive for $gpuName") {
      val logEventsProps: mutable.Map[String, String] = mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "16",
        "spark.executor.instances" -> "2",
        "spark.executor.memory" -> "32g"
      )
      val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0),
        logEventsProps, Some(testSparkVersion))
      val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
        cpuCores = Some(16),
        memoryGB = Some(64L),
        gpuCount = Some(1),
        gpuDevice = Some(gpuName)
      )
      val platform = PlatformFactory.createInstance(PlatformNames.ONPREM,
        Some(targetClusterInfo))
      platform.configureClusterInfoFromEventLog(
        coresPerExecutor = 16,
        execsPerNode = 1,
        numExecs = 2,
        numExecutorNodes = 2,
        sparkProperties = logEventsProps.toMap,
        systemProperties = Map.empty
      )
      val autoTuner = buildAutoTunerForTests(infoProvider, platform)
      val (properties, _) = autoTuner.getRecommendedProperties()
      assert(properties.nonEmpty,
        s"AutoTuner should produce recommendations for GPU device '$gpuName'")
    }
  }

  //
  // Downward shuffle partition pass on CPU event logs
  //

  private val QUAL_GiB = 1024L * 1024L * 1024L

  /**
   * Builds a Qualification AutoTuner over a CPU application whose normal recommendation is 8000
   * shuffle partitions and whose worst consumer stage carries the given uncompressed input.
   *
   * The downward pass ships disabled, so every test here opts in explicitly. Extra entries the
   * caller supplies are merged on top of that opt-in.
   */
  private def buildDownwardPassAutoTuner(
      shuffleStageInputAnalysis: ShuffleStageInputAnalysis,
      extraDefaultConfigs: List[TuningConfigEntry] = List.empty,
      extraQualificationConfigs: List[TuningConfigEntry] = List.empty): AutoTuner = {
    val userProvidedTuningConfigs = Some(ToolTestUtils.buildTuningConfigs(
      default = TuningConfigEntry(name = "DOWNWARD_SHUFFLE_ENABLED", default = "true") ::
        extraDefaultConfigs,
      qualification = extraQualificationConfigs))
    val sparkProps = defaultSparkProps ++ mutable.Map(
      "spark.executor.memory" -> "212992MiB",
      "spark.sql.adaptive.enabled" -> "true",
      "spark.sql.shuffle.partitions" -> "8000")
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0), sparkProps,
      Some(testSparkVersion), shuffleStageInputAnalysis = shuffleStageInputAnalysis)
    val platform = PlatformFactory.createInstance(PlatformNames.EMR)
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor = 32, execsPerNode = 4, numExecs = 20, numExecutorNodes = 5,
      sparkProperties = sparkProps.toMap, systemProperties = Map.empty)
    buildAutoTunerForTests(infoProvider, platform, None, userProvidedTuningConfigs)
  }

  private def cpuStageInput(bytes: Long): ShuffleStageInputAnalysis = {
    completeShuffleStageInputs(Seq(4 -> bytes), provenance = ShuffleInputProvenance.Estimated)
  }

  /** Task slots of the cluster this fixture recommends: one executor of 32 cores. */
  private val QUAL_SLOTS = 32

  test("test AutoTuner for Qualification lowers shuffle partitions using the CPU input factor") {
    // 1000 GiB of CPU exchange data at the qualification factor of 0.8 estimates 800 GiB of GPU
    // input, which needs 800 partitions: exactly 25 whole waves of 32 slots.
    val autoTuner = buildDownwardPassAutoTuner(cpuStageInput(1000L * QUAL_GiB))
    val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps =
      QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    assertExpectedLinesExist(
      Seq("--conf spark.sql.shuffle.partitions=800",
        "--conf spark.sql.adaptive.coalescePartitions.initialPartitionNum=800"),
      autoTunerOutput)
    // The comment must say the input was estimated, not measured, for a CPU event log, and it must
    // name the wave arithmetic so the recommendation can be audited without re-running the tool.
    val applied = comments.map(_.comment).filter(_.contains("lowered from 8000 to 800"))
    assert(applied.size == 1,
      s"expected exactly one applied comment in: ${comments.map(_.comment)}")
    assert(applied.head.contains("estimated"))
    assert(applied.head.contains("input size factor 0.8"))
    assert(applied.head.contains(s"25 execution wave(s) of $QUAL_SLOTS cluster task slots"))
  }

  test("test AutoTuner for Qualification honours a custom input size factor") {
    // A factor of 0.4 estimates 400 GiB, which needs 400 partitions and rounds up to 13 waves.
    val autoTuner = buildDownwardPassAutoTuner(cpuStageInput(1000L * QUAL_GiB),
      extraQualificationConfigs = List(
        TuningConfigEntry(name = "DOWNWARD_SHUFFLE_INPUT_SIZE_FACTOR", default = "0.4")))
    val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps =
      QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    assertExpectedLinesExist(Seq("--conf spark.sql.shuffle.partitions=416"), autoTunerOutput)
    val applied = comments.map(_.comment).filter(_.contains("lowered from 8000 to 416"))
    assert(applied.size == 1,
      s"expected exactly one applied comment in: ${comments.map(_.comment)}")
    assert(applied.head.contains("input size factor 0.4"))
    assert(applied.head.contains("raw requirement 400 partitions"))
    assert(applied.head.contains(s"13 execution wave(s) of $QUAL_SLOTS cluster task slots"))
  }

  test("test AutoTuner for Qualification keeps the recommendation when evidence is incomplete") {
    val autoTuner = buildDownwardPassAutoTuner(
      incompleteShuffleStageInputs(ShuffleInputProvenance.Estimated))
    val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps =
      QualificationAutoTunerRunner.filterByUpdatedPropsEnabled)
    val autoTunerOutput = Profiler.getAutoTunerResultsAsString(properties, comments)
    assertExpectedLinesExist(Seq("--conf spark.sql.shuffle.partitions=8000"), autoTunerOutput)
    assert(comments.map(_.comment).count(_.contains("could not be measured")) == 1)
  }

  test("test AutoTuner for Qualification provider reuses the existing SQL plan analyzer") {
    val hadoopConf = RapidsToolsConfUtil.newHadoopConf()
    val (_, allEventLogs) = EventLogPathProcessor.processAllPaths(
      None, None, List(s"$qualLogDir/nds_q86_test"), hadoopConf)
    val app = QualificationAppInfo.createApp(allEventLogs.head, hadoopConf,
      new PluginTypeChecker(), reportSqlLevel = false, mlOpsEnabled = false,
      penalizeTransitions = true, PlatformFactory.createInstance()) match {
      case Right(a) => a
      case Left(_) => fail("could not build the qualification application")
    }
    val sqlAnalyzer = AppSQLPlanAnalyzer(app)
    val rawAggMetrics = QualSparkMetricsAggregator.getAggRawMetrics(app, 1, Some(sqlAnalyzer))

    val withAnalyzer =
      new QualAppSummaryInfoProvider(app, None, rawAggMetrics, Seq.empty, Some(sqlAnalyzer))
    val analysis = withAnalyzer.getShuffleStageInputAnalysis
    // The provider must hand back the analyzer's own cached analysis, not a fresh traversal.
    assert(analysis eq sqlAnalyzer.shuffleStageInputAnalysis)
    assert(analysis.isComplete)
    assert(analysis.provenance == ShuffleInputProvenance.Estimated)
    assert(analysis.records.nonEmpty)

    // Without an analyzer there is no evidence at all, which must fail closed.
    val withoutAnalyzer =
      new QualAppSummaryInfoProvider(app, None, rawAggMetrics, Seq.empty, None)
    assert(!withoutAnalyzer.getShuffleStageInputAnalysis.analyzed)
  }

  test("Qualification PySpark evidence atomically rebalances executor heap") {
    val sourceProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "32g",
      "spark.executor.pyspark.memory" -> "4g",
      "spark.executor.resource.gpu.amount" -> "1",
      "spark.plugins" -> "com.nvidia.spark.SQLPlugin")
    val peakBytes = (BigDecimal("5.5") * BigDecimal(1024L * 1024L * 1024L)).toLong
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0), sourceProps,
      Some(reliableProcessTreeMetricsSparkVersion),
      pySparkMemoryEvidence = Seq(PySparkMemoryEvidence(1, 0, Seq(peakBytes))))
    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(8), memoryGB = Some(128), gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.L4.toString),
      preserveSparkProperties = List(
        "spark.executor.memory", "spark.executor.pyspark.memory", "spark.executor.cores"))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM,
      Some(targetClusterInfo))
    configureEventLogClusterInfoForTest(platform, numCores = 8, numWorkers = 2,
      sparkProperties = sourceProps.toMap)

    val autoTuner = buildAutoTunerForTests(infoProvider, platform, Some(Kubernetes))
    val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps = false)
    val values = properties.map(property => property.name -> property.getTuneValue()).toMap

    assert(values("spark.executor.memory") == "29g")
    assert(values("spark.executor.pyspark.memory") == "7g")
    assert(values("spark.kubernetes.resource.type") == "python")
    assert(!values.contains("spark.yarn.isPython"))
    assert(properties.find(_.name == "spark.executor.pyspark.memory").exists(_.isTuned()))
    assert(!comments.exists(_.comment.contains("constraint=")), comments.mkString("\n"))
  }

  forAll(Table("sourcePySparkMemory", None, Some("0"))) { sourcePySparkMemory =>
    test(s"Qualification PySpark evidence with $sourcePySparkMemory source limit " +
        "enables opted-in telemetry only") {
      val sourceProps = mutable.LinkedHashMap[String, String](
        "spark.executor.cores" -> "8",
        "spark.executor.instances" -> "2",
        "spark.executor.memory" -> "32g",
        "spark.executor.resource.gpu.amount" -> "1",
        "spark.plugins" -> "com.nvidia.spark.SQLPlugin")
      sourcePySparkMemory.foreach(value =>
        sourceProps.put("spark.executor.pyspark.memory", value))
      val peakBytes = 6L * 1024L * 1024L * 1024L
      val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0), sourceProps,
        Some(reliableProcessTreeMetricsSparkVersion),
        pySparkMemoryEvidence = Seq(PySparkMemoryEvidence(1, 0, Seq(peakBytes))))
      val platform = PlatformFactory.createInstance(PlatformNames.ONPREM)
      configureEventLogClusterInfoForTest(platform, numCores = 8, numWorkers = 2,
        sparkProperties = sourceProps.toMap)

      val tuningConfigs = ToolTestUtils.buildTuningConfigs(qualification = List(
        TuningConfigEntry(
          name = "PYSPARK_MEMORY_RECOMMEND_TELEMETRY_CONFIGS", default = "true")))
      val autoTuner = buildAutoTunerForTests(infoProvider, platform, Some(Kubernetes),
        Some(tuningConfigs))
      val (properties, comments) =
        autoTuner.getRecommendedProperties(showOnlyUpdatedProps = false)

      assert(!properties.exists { property =>
        property.name == "spark.executor.pyspark.memory" && property.isTuned()
      })
      val values = properties.map(property => property.name -> property.getTuneValue()).toMap
      assert(values("spark.executor.processTreeMetrics.enabled") == "true")
      assert(values("spark.eventLog.logStageExecutorMetrics") == "true")
      assert(values("spark.executor.metrics.pollingInterval") == "5000")
      val guidance = comments.map(_.comment).mkString("\n")
      assert(guidance.contains("PySpark memory autotuning needs a telemetry-enabled retry"))
    }
  }

  test("Qualification PySpark rebalance rejects enforced heap without a partial pair") {
    val sourceProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "32g",
      "spark.executor.pyspark.memory" -> "4g",
      "spark.executor.resource.gpu.amount" -> "1",
      "spark.plugins" -> "com.nvidia.spark.SQLPlugin")
    val peakBytes = (BigDecimal("5.5") * BigDecimal(1024L * 1024L * 1024L)).toLong
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0), sourceProps,
      Some(reliableProcessTreeMetricsSparkVersion),
      pySparkMemoryEvidence = Seq(PySparkMemoryEvidence(1, 0, Seq(peakBytes))))
    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(8), memoryGB = Some(128), gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.L4.toString),
      enforcedSparkProperties = Map("spark.executor.memory" -> "32g"))
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM,
      Some(targetClusterInfo))
    configureEventLogClusterInfoForTest(platform, numCores = 8, numWorkers = 2,
      sparkProperties = sourceProps.toMap)

    val autoTuner = buildAutoTunerForTests(infoProvider, platform, Some(Kubernetes))
    val (properties, comments) = autoTuner.getRecommendedProperties(showOnlyUpdatedProps = false)
    val values = properties.map(property => property.name -> property.getTuneValue()).toMap

    assert(values("spark.executor.memory") == "32g")
    assert(values.get("spark.executor.pyspark.memory").forall(_ != "7g"))
    val conflicts = comments.map(_.comment).filter(_.contains("constraint=enforced"))
    assert(conflicts.size == 1, comments.mkString("\n"))
  }

  test("non-bootstrap source definition blocks both coordinated PySpark recommendations") {
    import scala.jdk.CollectionConverters._

    val sourceProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "32g",
      "spark.executor.pyspark.memory" -> "4g",
      "spark.executor.resource.gpu.amount" -> "1",
      "spark.plugins" -> "com.nvidia.spark.SQLPlugin")
    val peakBytes = (BigDecimal("5.5") * BigDecimal(1024L * 1024L * 1024L)).toLong
    val infoProvider = getMockInfoProvider(0, Seq(0), Seq(0.0), sourceProps,
      Some(reliableProcessTreeMetricsSparkVersion),
      pySparkMemoryEvidence = Seq(PySparkMemoryEvidence(1, 0, Seq(peakBytes))))
    val nonBootstrapHeap = TuningEntryDefinition(
      label = "spark.executor.memory",
      confType = ConfTypeEnum.Byte,
      defaultUnit = Some("MiB"),
      level = LevelEnum.Cluster,
      bootstrapEntry = false)
    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(8), memoryGB = Some(128), gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.L4.toString),
      tuningDefinitions = List(nonBootstrapHeap).asJava)
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM,
      Some(targetClusterInfo))
    configureEventLogClusterInfoForTest(platform, numCores = 8, numWorkers = 2,
      sparkProperties = sourceProps.toMap)

    val autoTuner = buildAutoTunerForTests(infoProvider, platform, Some(Kubernetes))
    val (properties, comments) =
      autoTuner.getRecommendedProperties(showOnlyUpdatedProps = false)

    assert(!properties.exists(_.name == "spark.executor.memory"))
    assert(properties.find(_.name == "spark.executor.pyspark.memory")
      .forall(_.getTuneValue() != "7g"))
    assert(comments.count(_.comment.contains("constraint=output-eligibility")) == 1)
  }
}
