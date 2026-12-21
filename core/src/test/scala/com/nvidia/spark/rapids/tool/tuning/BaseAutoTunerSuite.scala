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

import java.io.File

import scala.collection.mutable

import com.nvidia.spark.rapids.tool.{DynamicAllocationInfo, GpuTypes, Platform, PlatformFactory, PlatformNames, ToolTestUtils}
import com.nvidia.spark.rapids.tool.profiling._
import com.nvidia.spark.rapids.tool.tuning.config.{TuningConfigEntry, TuningConfiguration}
import org.scalatest.BeforeAndAfterEach
import org.scalatest.exceptions.TestFailedException
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.tool.{RecommendedClusterInfo, ToolUtils}
import org.apache.spark.sql.rapids.tool.util.{CacheablePropsHandler, SparkRuntime}


case class DriverInfoProviderMockTest(unsupportedOps: Seq[DriverLogUnsupportedOperators])
  extends BaseDriverLogInfoProvider() {
  override def getUnsupportedOperators: Seq[DriverLogUnsupportedOperators] = unsupportedOps
}

class AppInfoProviderMockTest(val maxInput: Double,
    val spilledMetrics: Seq[Long],
    val jvmGCFractions: Seq[Double],
    val propsFromLog: mutable.Map[String, String],
    val sparkVersion: Option[String],
    val rapidsJars: Seq[String],
    val distinctLocationPct: Double,
    val redundantReadSize: Long,
    val meanInput: Double,
    val meanShuffleRead: Double,
    val shuffleStagesWithPosSpilling: Set[Long],
    val shuffleSkewStages: Set[Long],
    val scanStagesWithGpuOomSet: Set[Long],
    val gpuShuffleStagesWithContainerOomSet: Set[Long],
    val maxColumnarExchangeDataSizeBytes: Option[Long] = None,
    val maxFileScanInputOverride: Option[Option[Double]] = None,
    val pySparkMemoryEvidence: Seq[PySparkMemoryEvidence] = Seq.empty,
    val hasSqlCache: Boolean = false,
    val shuffleStageInputAnalysis: ShuffleStageInputAnalysis =
      ShuffleStageInputAnalysis.empty(ShuffleInputProvenance.Measured),
    val gpuStageAggMetrics: Seq[StageAggGpuMetricsProfileResult] = Seq.empty)
    extends BaseProfilingAppSummaryInfoProvider {
  override def isAppInfoAvailable = true
  override def getMaxFileScanInput: Option[Double] =
    maxFileScanInputOverride.getOrElse(Some(maxInput))
  override def getMeanInput: Double = meanInput
  override def getMeanShuffleRead: Double = meanShuffleRead
  override def getSpilledMetrics: Seq[Long] = spilledMetrics
  override def getJvmGCFractions: Seq[Double] = jvmGCFractions
  override def getAllProperties: Map[String, String] = propsFromLog.toMap
  override def getRapidsProperty(propKey: String): Option[String] = propsFromLog.get(propKey)
  override def getSparkProperty(propKey: String): Option[String] = propsFromLog.get(propKey)
  override def getSystemProperty(propKey: String): Option[String] = propsFromLog.get(propKey)
  override def getSparkVersion: Option[String] = sparkVersion
  override def getRapidsJars: Seq[String] = rapidsJars
  override def getDistinctLocationPct: Double = distinctLocationPct
  override def getRedundantReadSize: Long = redundantReadSize
  override def getShuffleStagesWithPosSpilling: Set[Long] = shuffleStagesWithPosSpilling
  override def getShuffleSkewStages: Set[Long] = shuffleSkewStages
  override def scanStagesWithGpuOom: Set[Long] = scanStagesWithGpuOomSet
  override def gpuShuffleStagesWithContainerOom: Set[Long] = gpuShuffleStagesWithContainerOomSet
  override def getMaxColumnarExchangeDataSizeBytes: Option[Long] = maxColumnarExchangeDataSizeBytes
  override def getPySparkMemoryEvidence: Seq[PySparkMemoryEvidence] = pySparkMemoryEvidence
  override def hasSqlCacheEvidence: Boolean = hasSqlCache
  override def getShuffleStageInputAnalysis: ShuffleStageInputAnalysis = shuffleStageInputAnalysis
  override def getGpuStageAggMetrics: Seq[StageAggGpuMetricsProfileResult] = gpuStageAggMetrics
  var sourceSparkRuntime: Option[SparkRuntime.SparkRuntime] = None
  override def getSourceSparkRuntime: Option[SparkRuntime.SparkRuntime] = sourceSparkRuntime

  /**
   * Sets the spark master property in the properties map.
   * This method guarantees that the spark master property is set only once.
   */
  final def setSparkMaster(sparkMaster: String): Unit = {
    require(!propsFromLog.contains("spark.master"),
      "'spark.master' is already set in the properties map. " +
        "Remove it before before setting it again.")
    propsFromLog.put("spark.master", sparkMaster)
  }
}

/**
 * Base class for AutoTuner test suites
 */
abstract class BaseAutoTunerSuite extends AnyFunSuite with BeforeAndAfterEach
  with Logging with AutoTunerStaticComments {

  // Mock event logs report this Spark release, and testSmVersion is its shim.
  // A build whose release is in the map uses that release. Spark 4.1.0 is not:
  // the plugin has no spark410 class, only spark410db183. Deleting the dots of
  // SPARK_VERSION would expect spark410, and these suites fail on that profile.
  // The newest mapped release on the same major.minor stays on the same side of
  // the version gates as the build.
  private lazy val shuffleManagerPlatform: Platform =
    PlatformFactory.createInstance()

  private def sparkReleaseLine(version: String): Option[String] = {
    val parts = version.split("\\.", 3)
    if (parts.length < 2 || !parts(0).forall(_.isDigit)) {
      None
    } else {
      val minor = parts(1).takeWhile(_.isDigit)
      if (minor.isEmpty) None else Some(s"${parts(0)}.$minor")
    }
  }

  private lazy val resolvedTestSparkVersion: String = {
    val runtime = ToolUtils.sparkRuntimeVersion
    if (shuffleManagerPlatform.getShuffleManagerVersion(runtime).isDefined) {
      runtime
    } else {
      val line = sparkReleaseLine(runtime)
      val onLine = shuffleManagerPlatform.supportedShuffleManagerVersionMap
        .iterator.map(_._1).filter { version =>
          line.nonEmpty && sparkReleaseLine(version) == line
        }.toSeq
      if (onLine.nonEmpty) onLine.max
      else shuffleManagerPlatform.latestSupportedShuffleManagerInfo._1
    }
  }

  def testSparkVersion: String = resolvedTestSparkVersion
  // Earliest Spark version with reliable ProcessTreePythonVMemory metrics
  def reliableProcessTreeMetricsSparkVersion: String = "3.5.7"
  // Databricks version used for testing
  def testDatabricksVersion: String = "12.2.x-aarch64-scala2.12"
  // Shim for testSparkVersion. Not the build version with the dots removed:
  // that code is missing when the build release has no plugin shim.
  def testSmVersion: String = {
    shuffleManagerPlatform.getShuffleManagerVersion(testSparkVersion)
      .getOrElse(testSparkVersion.filterNot(_ == '.'))
  }
  // RapidsShuffleManager version used for testing Databricks
  def testSmVersionDatabricks: String = "332db"
  //  Subclasses to provide the AutoTuner configuration to use
  val autoTunerHelper: AutoTunerHelper

  val defaultDataprocProps: mutable.Map[String, String] = {
    mutable.LinkedHashMap[String, String](
      "spark.dynamicAllocation.enabled" -> "true",
      "spark.driver.maxResultSize" -> "7680m",
      "spark.driver.memory" -> "15360m",
      "spark.executor.cores" -> "16",
      "spark.executor.instances" -> "2",
      "spark.executor.resource.gpu.amount" -> "1",
      "spark.executor.memory" -> "26742m",
      "spark.executor.memoryOverhead" -> "7372m",
      "spark.executorEnv.OPENBLAS_NUM_THREADS" -> "1",
      "spark.extraListeners" -> "com.google.cloud.spark.performance.DataprocMetricsListener",
      "spark.rapids.memory.pinnedPool.size" -> "2048m",
      "spark.scheduler.mode" -> "FAIR",
      "spark.sql.cbo.enabled" -> "true",
      "spark.sql.adaptive.enabled" -> "true",
      "spark.ui.port" -> "0",
      "spark.yarn.am.memory" -> "640m"
    )
  }

  protected def getMockInfoProvider(maxInput: Double,
      spilledMetrics: Seq[Long],
      jvmGCFractions: Seq[Double],
      propsFromLog: mutable.Map[String, String],
      sparkVersion: Option[String],
      rapidsJars: Seq[String] = Seq(),
      distinctLocationPct: Double = 0.0,
      redundantReadSize: Long = 0,
      meanInput: Double = 0.0,
      meanShuffleRead: Double = 0.0,
      shuffleStagesWithPosSpilling: Set[Long] = Set(),
      shuffleSkewStages: Set[Long] = Set(),
      scanStagesWithGpuOom: Set[Long] = Set(),
      gpuShuffleStagesWithContainerOom: Set[Long] = Set(),
      maxColumnarExchangeDataSizeBytes: Option[Long] = None,
      maxFileScanInputOverride: Option[Option[Double]] = None,
      pySparkMemoryEvidence: Seq[PySparkMemoryEvidence] = Seq.empty,
      hasSqlCache: Boolean = false,
      shuffleStageInputAnalysis: ShuffleStageInputAnalysis =
        ShuffleStageInputAnalysis.empty(ShuffleInputProvenance.Measured),
      gpuStageAggMetrics: Seq[StageAggGpuMetricsProfileResult] = Seq.empty
  ): AppInfoProviderMockTest = {
    new AppInfoProviderMockTest(maxInput, spilledMetrics, jvmGCFractions, propsFromLog,
      sparkVersion, rapidsJars, distinctLocationPct, redundantReadSize, meanInput, meanShuffleRead,
      shuffleStagesWithPosSpilling, shuffleSkewStages, scanStagesWithGpuOom,
      gpuShuffleStagesWithContainerOom, maxColumnarExchangeDataSizeBytes,
      maxFileScanInputOverride, pySparkMemoryEvidence, hasSqlCache, shuffleStageInputAnalysis,
      gpuStageAggMetrics)
  }

  /**
   * Builds a complete shuffle-stage input analysis with one record per (stage, bytes) pair.
   * Used to drive the downward shuffle-partition pass from AutoTuner tests.
   */
  protected def completeShuffleStageInputs(
      stageInputs: Seq[(Int, Long)],
      provenance: ShuffleInputProvenance = ShuffleInputProvenance.Measured,
      numBranches: Int = 1,
      hasPositiveSpill: Boolean = false,
      hasSkew: Boolean = false,
      appHasFailedStage: Boolean = false): ShuffleStageInputAnalysis = {
    val records = stageInputs.map { case (stageId, bytes) =>
      ShuffleStageInputRecord(sqlId = 0L, stageId = stageId, stageAttemptId = 0,
        totalShuffleInputBytes = bytes, numShuffleBranches = numBranches, numTasks = 200,
        hasPositiveSpill = hasPositiveSpill, hasSkew = hasSkew)
    }
    ShuffleStageInputAnalysis(records, Seq.empty, provenance,
      appHasFailedStage = appHasFailedStage)
  }

  /** Builds an analysis that ran but found a gap, which must keep the normal recommendation. */
  protected def incompleteShuffleStageInputs(
      provenance: ShuffleInputProvenance = ShuffleInputProvenance.Measured
  ): ShuffleStageInputAnalysis = {
    ShuffleStageInputAnalysis(
      Seq.empty,
      Seq(ShuffleStageInputIncompleteReason.MissingExchangeMetric(0L, 3L, "Exchange")),
      provenance)
  }

  /**
   * Helper method to compare the expected results with the actual output from the AutoTuner.
   *
   * In case of a mismatch, displays the complete output, which is useful for updating the
   * expected results.
   */
  protected def compareOutput(expectedResults: String, autoTunerOutput: String): Unit = {
    val outputsMatch = expectedResults == autoTunerOutput
    assert(outputsMatch,
      s"""|=== Expected ===
          |$expectedResults
          |
          |=== Actual ===
          |$autoTunerOutput
          |""".stripMargin)
  }

  // Define a mapping of platform names to their default SparkMaster types
  private lazy val platformToDefaultMasterMap: Map[String, SparkMaster] = Map(
    PlatformNames.EMR -> Yarn,
    PlatformNames.DATAPROC -> Yarn,
    PlatformNames.DATAPROC_GKE -> Kubernetes,
    PlatformNames.DATABRICKS_AWS -> Standalone,
    PlatformNames.DATABRICKS_AZURE -> Standalone,
    PlatformNames.DATAPROC_SL -> Standalone,
    PlatformNames.ONPREM -> Local
  )

  /**
   * Helper method to configure cluster info from event log for testing purposes.
   */
  protected def configureEventLogClusterInfoForTest(
      platform: Platform,
      numCores: Int = 32,
      numWorkers: Int = 4,
      gpuCount: Int = 1,
      sparkProperties: Map[String, String] = Map.empty): Unit = {
    val coresPerExecutor = numCores / gpuCount
    val execsPerNode = gpuCount
    val numExecutors = numWorkers * execsPerNode
    platform.configureClusterInfoFromEventLog(
      coresPerExecutor, execsPerNode, numExecutors, numWorkers,
      sparkProperties, Map.empty
    )
  }

  /**
   * Helper method to create an instance of the AutoTuner from the cluster properties.
   * It also sets the appropriate 'spark.master' configuration if provided or uses
   * the default based on the platform.
   */
  final def buildAutoTunerForTests(
    mockInfoProvider: AppInfoProviderMockTest,
    platform: Platform = PlatformFactory.createInstance(),
    sparkMaster: Option[SparkMaster] = None,
    userProvidedTuningConfigs: Option[TuningConfiguration] = None
  ): AutoTuner = {

    // Determine the SparkMaster using provided value or platform-based default
    val resolvedSparkMaster = sparkMaster.getOrElse {
      platformToDefaultMasterMap.getOrElse(
        platform.platformName,
        throw new IllegalArgumentException(s"Unsupported platform: ${platform.platformName}")
      )
    }

    // Convert SparkMaster enum to a mock string representation
    val mockSparkMasterStr = resolvedSparkMaster match {
      case Local => "local"
      case Standalone => "spark://localhost:7077"
      case Yarn => "yarn"
      case Kubernetes => "k8s://https://my-cluster-endpoint.example.com:6443"
    }

    // Set the spark master in the mock info provider
    mockInfoProvider.setSparkMaster(mockSparkMasterStr)

    // Build and return the AutoTuner
    autoTunerHelper.buildAutoTunerFromProps(mockInfoProvider, platform,
      userProvidedTuningConfigs = userProvidedTuningConfigs)
  }

  /**
   * Runs the common executor-memory sizing scenario used to verify host off-heap limit behavior.
   */
  protected def getHostOffHeapLimitMemoryRecommendations(
      platformName: String,
      offHeapLimitEnabled: Boolean,
      pySparkMemory: Option[String] = None,
      explicitExecutorOverhead: Option[String] = None): Map[String, String] = {
    val sourceProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "16",
      "spark.executor.instances" -> "2",
      "spark.executor.memory" -> "32g",
      "spark.executor.resource.gpu.amount" -> "1",
      "spark.plugins" -> "com.nvidia.spark.SQLPlugin",
      "spark.rapids.sql.enabled" -> "true")
    pySparkMemory.foreach(sourceProps.put("spark.executor.pyspark.memory", _))

    val enforcedProps = mutable.LinkedHashMap[String, String](
      "spark.executor.cores" -> "16",
      "spark.executor.memory" -> "32g")
    if (offHeapLimitEnabled) {
      enforcedProps.put("spark.rapids.memory.host.offHeapLimit.enabled", "true")
    }
    explicitExecutorOverhead.foreach(
      enforcedProps.put("spark.executor.memoryOverhead", _))

    val targetClusterInfo = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(16),
      memoryGB = Some(64L),
      gpuCount = Some(1),
      gpuDevice = Some(GpuTypes.L4.toString),
      enforcedSparkProperties = enforcedProps.toMap)
    val infoProvider = getMockInfoProvider(
      0, Seq(0), Seq(0.0), sourceProps, Some(testSparkVersion))
    val platform = PlatformFactory.createInstance(platformName, Some(targetClusterInfo))
    configureEventLogClusterInfoForTest(
      platform,
      numCores = 16,
      numWorkers = 2,
      sparkProperties = sourceProps.toMap)
    val tuningConfigs = ToolTestUtils.buildTuningConfigs(default = List(
      TuningConfigEntry(name = "NON_EXECUTOR_MEM_FRACTION", default = "0.25")))

    val autoTuner = buildAutoTunerForTests(
      infoProvider, platform, Some(Yarn), Some(tuningConfigs))
    autoTuner.getRecommendedProperties(showOnlyUpdatedProps = false)._1
      .map(property => property.name -> property.getTuneValue()).toMap
  }

  /**
   * Helper method to assert that the recommended cluster info matches the expected
   */
  def assertRecommendedClusterInfo(
      actualClusterInfoFile: File,
      expectedClusterInfo: RecommendedClusterInfo): Unit = {
    val recommendedClusterInfo =
      ToolTestUtils.loadClusterSummaryFromJson(actualClusterInfoFile).recommendedClusterInfo
        .getOrElse {
          throw new TestFailedException(
            s"Failed to load recommended cluster info from $actualClusterInfoFile", 0)
        }

    val clusterInfoMatches = recommendedClusterInfo == expectedClusterInfo
    assert(clusterInfoMatches,
      s"""
         |Actual cluster info does not match the expected cluster info.
         |Actual: $recommendedClusterInfo
         |Expected: $expectedClusterInfo
         |""".stripMargin)
  }

  /**
   * Verifies that dynamic allocation recommendations satisfy
   * minExecutors <= initialExecutors <= maxExecutors, that
   * executor instances matches initialExecutors, and that
   * the enforcement comment is present in output.
   */
  protected def assertDynamicAllocationRecommendations(
      properties: Seq[TuningEntryTrait],
      comments: Seq[RecommendedCommentResult],
      expected: DynamicAllocationInfo
  ): Unit = {
    val recommendedProps =
      properties.map(p => p.name -> p.getTuneValue()).toMap

    // Look up a recommended property, assert it exists
    // and matches the expected value.
    def fetchVerifiedRecommendation(
        name: String, expectedValue: Int): Int = {
      val actual = recommendedProps
        .getOrElse(name, fail(
          s"$name not found in recommendations"))
        .toInt
      assert(actual == expectedValue,
        s"$name: expected $expectedValue," +
          s" got $actual")
      actual
    }

    val minExecutors = fetchVerifiedRecommendation(
      "spark.dynamicAllocation.minExecutors",
      expected.min.toInt)
    val initialExecutors = fetchVerifiedRecommendation(
      "spark.dynamicAllocation.initialExecutors",
      expected.initial.toInt)
    val maxExecutors = fetchVerifiedRecommendation(
      "spark.dynamicAllocation.maxExecutors",
      expected.max.toInt)
    fetchVerifiedRecommendation(
      "spark.executor.instances",
      expected.initial.toInt)

    // Verify invariant holds
    assert(minExecutors <= initialExecutors
      && initialExecutors <= maxExecutors,
      s"Expected min($minExecutors)" +
        s" <= initial($initialExecutors)" +
        s" <= max($maxExecutors)")

    assert(comments.map(_.comment).exists(_.contains(
      "minExecutors <= initialExecutors" +
        " <= maxExecutors")),
      "Expected enforcement comment in output")
  }

  test("auto-tuner sees modifiedConfigs values merged into sparkProperties") {
    // Test mergeModifiedConfigs directly on a CacheablePropsHandler instance.
    // This is the same path EventProcessorBase calls during event processing.
    val handler = new CacheablePropsHandler {}
    handler.sparkProperties = Map(
      "spark.sql.autoBroadcastJoinThreshold" -> "10485760",
      "spark.master" -> "yarn"
    )

    // Before merge: baseline value
    assert(handler.sparkProperties("spark.sql.autoBroadcastJoinThreshold") == "10485760")

    // Merge overrides (same call EventProcessorBase makes)
    handler.mergeModifiedConfigs(Map(
      "spark.sql.autoBroadcastJoinThreshold" -> "-1",
      "spark.app.name" -> "test-app"
    ))

    // After merge: overridden value wins, baseline preserved, new key added
    assert(handler.sparkProperties("spark.sql.autoBroadcastJoinThreshold") == "-1")
    assert(handler.sparkProperties("spark.master") == "yarn")
    assert(handler.sparkProperties("spark.app.name") == "test-app")
  }
}
