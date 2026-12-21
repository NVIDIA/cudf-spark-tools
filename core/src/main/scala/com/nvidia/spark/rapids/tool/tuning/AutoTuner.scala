/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

import java.time.YearMonth

import scala.beans.BeanProperty
import scala.collection.mutable
import scala.util.Try
import scala.util.control.NonFatal
import scala.util.matching.Regex

import com.nvidia.spark.rapids.tool._
import com.nvidia.spark.rapids.tool.planparser.db.DBVersionExtractor
import com.nvidia.spark.rapids.tool.profiling._
import com.nvidia.spark.rapids.tool.tuning.config.{CategoryEnum, MissingCommentPolicy,
  ProfTuningConfigProvider, PySparkMemoryRebalanceSource, PySparkMemoryTuningPolicy,
  TuningConfigProvider, TuningConfiguration, TuningEntryDefinition}
import com.nvidia.spark.rapids.tool.tuning.plugins.TuningPluginManager
import org.yaml.snakeyaml.constructor.ConstructorException

import org.apache.spark.network.util.ByteUnit
import org.apache.spark.sql.rapids.tool.ToolUtils
import org.apache.spark.sql.rapids.tool.util.{SparkRuntime, StringUtils, ValidatableProperties}
import org.apache.spark.sql.rapids.tool.util.stubs.ToolsLogging

/**
 * A wrapper class that stores all the GPU properties.
 * The BeanProperty enables loading and parsing the YAML formatted content using the
 * Constructor SnakeYaml approach.
 */
class GpuWorkerProps(
    @BeanProperty var memory: String,
    @BeanProperty var count: Int,
    private var name: String) extends ValidatableProperties {

  var device: Option[GpuDevice] = None

  def this() = {
    this("0m", 0, "")
  }

  /**
   * Define custom getter for GPU name.
   */
  def getName: String = name

  /**
   * Define custom setter for GPU name to ensure it is always in lower case.
   *
   * @see [[com.nvidia.spark.rapids.tool.GpuTypes]]
   */
  def setName(newName: String): Unit = {
    this.name = newName.toLowerCase
  }

  override def validate(): Unit = {
    if (getName != null && getName.nonEmpty) {
      device = GpuDevice.createInstance(getName).orElse {
        val supportedGpus = GpuDevice.deviceMap.keys.mkString(", ")
        throw new IllegalArgumentException(
          s"Unsupported GPU type provided: $getName. Supported GPU types: $supportedGpus")
      }
    }
  }

  def isMissingInfo: Boolean = {
    memory == null || memory.isEmpty || name == null || name.isEmpty ||
       count == 0 || memory.startsWith("0") || name == "None"
  }
  def isEmpty: Boolean = {
    count == 0 && (memory == null || memory.isEmpty || memory.startsWith("0")) &&
      (name == null || name.isEmpty || name == "None")
  }
  /**
   * If the GPU count is missing, it will set 1 as a default value
   *
   * @return true if the value has been updated.
   */
  def setDefaultGpuCountIfMissing(tuningConfigs: TuningConfigProvider): Boolean = {
    // TODO - do we want to recommend 1 or base it on core count?  32 cores to 1 gpu may be to much.
    if (count == 0) {
      count = tuningConfigs.getEntry("WORKER_GPU_COUNT").getDefault.toInt
      true
    } else {
      false
    }
  }
  def setDefaultGpuNameIfMissing(platform: Platform): Boolean = {
    if (!GpuDevice.deviceMap.contains(name)) {
      name = platform.gpuDevice.getOrElse(platform.defaultGpuDevice).toString
      true
    } else {
      false
    }
  }

  /**
   * If the GPU memory is missing, it will sets a default valued based on the GPU device type.
   * If it is still missing, it sets a default to 15109m (T4).
   *
   * @return true if the value has been updated.
   */
  def setDefaultGpuMemIfMissing(): Boolean = {
    if (memory == null || memory.isEmpty || memory.startsWith("0")) {
      memory = try {
        GpuDevice.createInstance(getName).getOrElse(GpuDevice.DEFAULT).getMemory
      } catch {
        case _: IllegalArgumentException => GpuDevice.DEFAULT.getMemory
      }
      true
    } else {
      false
    }
  }

  override def toString: String =
    s"{count: $count, memory: $memory, name: $name}"
}

/**
 * Represents different Spark master types.
 */
sealed trait SparkMaster {
  // Default executor memory to use in case not set by the user.
  val defaultExecutorMemoryMB: Long
}
case object Local extends SparkMaster {
  val defaultExecutorMemoryMB: Long = 1024L
}
case object Yarn extends SparkMaster {
  val defaultExecutorMemoryMB: Long = 1024L
}
case object Kubernetes extends SparkMaster {
  val defaultExecutorMemoryMB: Long = 1024L
}
case object Standalone extends SparkMaster {
  // Would be the entire node memory by default
  val defaultExecutorMemoryMB: Long = 1024L
}

object SparkMaster {
  def apply(master: Option[String]): Option[SparkMaster] = {
    master.flatMap {
      case url if url.contains("yarn") => Some(Yarn)
      case url if url.contains("k8s") => Some(Kubernetes)
      // Check for standalone Spark master before local mode as it can also contain "local"
      // E.g. spark://localhost:7077
      case url if url.contains("spark://") => Some(Standalone)
      case url if url.contains("local") => Some(Local)
      case _ => None
    }
  }
}

/**
 * AutoTuner module that uses event logs and worker's system properties to recommend Spark
 * cuDF plugin configuration based on heuristics.
 *
 * Example:
 * a. Success:
 *    Input:
 *      system:
 *        num_cores: 64
 *        cpu_arch: x86_64
 *        memory: 512gb
 *        free_disk_space: 800gb
 *        time_zone: America/Los_Angeles
 *        num_workers: 4
 *      gpu:
 *        count: 8
 *        memory: 32gb
 *        name: NVIDIA V100
 *      softwareProperties:
 *        spark.driver.maxResultSize: 7680m
 *        spark.driver.memory: 15360m
 *        spark.executor.cores: '8'
 *        spark.executor.instances: '2'
 *        spark.executor.memory: 47222m
 *        spark.executorEnv.OPENBLAS_NUM_THREADS: '1'
 *        spark.extraListeners: com.google.cloud.spark.performance.DataprocMetricsListener
 *        spark.scheduler.mode: FAIR
 *        spark.sql.cbo.enabled: 'true'
 *        spark.ui.port: '0'
 *        spark.yarn.am.memory: 640m
 *
 *    Output:
 *       Spark Properties:
 *       --conf spark.executor.cores=8
 *       --conf spark.executor.instances=20
 *       --conf spark.executor.memory=16384m
 *       --conf spark.executor.memoryOverhead=5734m
 *       --conf spark.rapids.memory.pinnedPool.size=4096m
 *       --conf spark.rapids.sql.concurrentGpuTasks=2
 *       --conf spark.sql.files.maxPartitionBytes=4096m
 *       --conf spark.task.resource.gpu.amount=0.125
 *
 *       Comments:
 *       - 'spark.executor.memoryOverhead' was not set.
 *       - 'spark.rapids.memory.pinnedPool.size' was not set.
 *       - 'spark.sql.adaptive.enabled' should be enabled for better performance.
 *
 * b. Failure:
 *    Input: Incorrect File
 *    Output:
 *      Cannot recommend properties. See Comments.
 *
 *      Comments:
 *      - 'spark.executor.memory' should be set to at least 2GB/core.
 *      - 'spark.executor.instances' should be set to (gpuCount * numWorkers).
 *      - 'spark.task.resource.gpu.amount' should be set to Max(1, (numCores / gpuCount)).
 *      - 'spark.rapids.memory.pinnedPool.size' should be set to 2048m.
 *      - 'spark.sql.adaptive.enabled' should be enabled for better performance.
 *
 * @param appInfoProvider the container holding the profiling result.
 */
abstract class AutoTuner(
    val appInfoProvider: AppSummaryInfoBaseProvider,
    val platform: Platform,
    val driverInfoProvider: DriverLogInfoProvider,
    val userProvidedTuningConfigs: Option[TuningConfiguration],
    val autoTunerHelper: AutoTunerHelper)
  extends ToolsLogging with AutoTunerCommentsWithTuningConfigs with AutoTunerStaticComments {

  /** Type of config provider - defined by subclasses */
  type ConfigProviderType <: TuningConfigProvider

  /** Config provider instance - created using the factory method */
  lazy val configProvider: ConfigProviderType = createConfigProvider(userProvidedTuningConfigs)

  private lazy val selectedClusterSizingStrategy: ClusterSizingStrategy =
    autoTunerHelper.recommendedClusterSizingStrategy(
      platform, configProvider.getEntry("CLUSTER_SIZING_STRATEGY").getDefault)

  // Plugin manager to handle all tuning plugins.
  // By default it creates a manager that sort rules across plugins allowing better control
  // of the order of rule application.
  lazy val pluginManager = createPluginManager(true)

  var comments = new mutable.ListBuffer[String]()
  var recommendations: mutable.LinkedHashMap[String, TuningEntryTrait] =
    mutable.LinkedHashMap[String, TuningEntryTrait]()
  // Set of properties for which recommendations will be skipped.
  // Recommendations for these properties will not be computed, ensuring that dependent properties
  // are also affected correctly.
  private val skippedRecommendations: mutable.HashSet[String] = mutable.HashSet[String]()
  // Properties that have already contributed a "was not set" comment, so a later pass recommending
  // the same key does not repeat it.
  private val keysWithMissingComment: mutable.HashSet[String] = mutable.HashSet[String]()
  // Set of properties for which only source application values are used and
  // no calculations are performed.
  protected val limitedLogicRecommendations: mutable.HashSet[String] = mutable.HashSet[String]()
  // Reasons the normal tuning passes raised the shuffle partition recommendation. The final
  // downward pass must preserve every one of them, so they are recorded where they are applied
  // instead of being inferred afterwards.
  private val shufflePartitionUpwardReasons: mutable.LinkedHashSet[String] =
    mutable.LinkedHashSet[String]()

  /**
   * True when the application hit an out-of-memory failure. Only GPU profiling carries this
   * evidence, so the base implementation reports false and the profiling AutoTuner overrides it.
   */
  protected def applicationHadOom: Boolean = false

  /** Records an upward shuffle-partition decision so the downward pass cannot undo it. */
  protected def recordShufflePartitionUpwardReason(reason: String): Unit = {
    shufflePartitionUpwardReasons += reason
  }
  // When enabled, the profiler recommendations should only include updated settings.
  private var filterByUpdatedPropertiesEnabled: Boolean = true
  // Non-executor memory (reserved for OS, resource manager, etc), configurable via tuning configs
  private lazy val nonExecutorMemory = configProvider.getEntry("NON_EXECUTOR_MEM")
    .getDefaultAsMemory(ByteUnit.MiB)

  // Non-executor memory fraction -> fraction of node memory not available for executors.
  // Executor available memory = total * (1 - nonExecutorMemFraction).
  // If value is in valid range [0, 1), use it; if negative, use platform default.
  // Values >= 1 are invalid and fall back to platform default with a warning.
  private lazy val nonExecutorMemFraction: Double = {
    val configValue = configProvider.getEntry("NON_EXECUTOR_MEM_FRACTION").getDefault.toDouble
    val platformDefault = platform.nonExecutorMemoryFraction
    if (configValue >= 0.0 && configValue < 1.0) {
      // Valid range [0, 1) - use the configured value
      // 0.0 means 100% available for executors (no memory reserved)
      configValue
    } else if (configValue < 0.0) {
      // Negative means "use platform default"
      platformDefault
    } else {
      // Invalid value (>= 1.0) - log warning and use platform default
      logWarning(s"Invalid NON_EXECUTOR_MEM_FRACTION value: $configValue. " +
        s"Must be between 0.0 and 1.0 (exclusive), or negative for platform default. " +
        s"Using platform default: $platformDefault")
      platformDefault
    }
  }

  // Executor available memory fraction = 1 - non-executor fraction
  private lazy val executorAvailableMemFraction: Double = 1.0 - nonExecutorMemFraction

  // Check if off-heap limit is enabled - centralized to avoid repeated property lookups
  private lazy val isOffHeapLimitUserEnabled: Boolean = {
    getBaselineSparkProperty("spark.rapids.memory.host.offHeapLimit.enabled")
      .exists(_.trim.equalsIgnoreCase("true"))
  }

  /**
   * Whether AutoTuner can use the specialized host off-heap sizing path.
   *
   * CSPs do not support that sizing formula, so they must retain the normal budget-aware overhead
   * path even when the host off-heap limit property is enabled.
   */
  private lazy val useHostOffHeapLimitSizing: Boolean = {
    !platform.isPlatformCSP && isOffHeapLimitUserEnabled
  }

  private lazy val sparkMaster: Option[SparkMaster] = {
    SparkMaster(appInfoProvider.getProperty("spark.master"))
  }

  /** Factory method to create the config provider - must be implemented by subclasses */
  protected def createConfigProvider(config: Option[TuningConfiguration]): ConfigProviderType

  /**
   * Return a private copy of a disabled PySpark memory-reservation definition, such as
   * `spark.yarn.isPython` or `spark.kubernetes.resource.type`. Definitions loaded from the tuning
   * table are shared, so enabling one in place would also enable it for later AutoTuner instances
   * in the same JVM.
   */
  private def detachedTuningDefinition(key: String): TuningEntryDefinition = {
    TuningEntryDefinition.getEntryDefinition(key).map { definition =>
      new TuningEntryDefinition(
        definition.label,
        definition.description,
        definition.enabled,
        definition.level,
        definition.category,
        definition.bootstrapEntry,
        definition.defaultSpark,
        definition.modifiedBy,
        definition.confType,
        definition.specialValues,
        definition.comments)
    }.getOrElse(TuningEntryDefinition(key, enabled = false))
  }

  private def createPluginManager(sortAcrossPlugins: Boolean): TuningPluginManager = {
    TuningPluginManager.builder
      .withTunerInst(this)
      .withSortRulesAcrossPlugins(sortAcrossPlugins)
      .build()
  }

  private def isCalculationEnabled(prop: String) : Boolean = {
    !limitedLogicRecommendations.contains(prop)
  }

  /**
   * Determines whether a tuning entry should be included in the final recommendations
   * returned to the user.
   * Subclasses can override this method to implement tool-specific filtering logic.
   *
   * @param tuningEntry the tuning entry to evaluate for inclusion
   * @return true if the entry should be included in the final recommendations, false otherwise
   */
  def shouldIncludeInFinalRecommendations(tuningEntry: TuningEntryTrait): Boolean = {
    if (platform.isPropertyPreserved(tuningEntry.name)) {
      // If the property is preserved, it should be included in the final recommendations.
      return true
    }
    if (filterByUpdatedPropertiesEnabled) {
      tuningEntry.isTuned()
    } else {
      tuningEntry.isEnabled()
    }
  }

  /**
   * Executes all tuning plugins to apply their rules and generate recommendations.
   */
  private def executeTuningPlugins(): Unit = {
    pluginManager.applyRules()
  }
  /**
   * Used to get the property value from the source properties
   * (i.e. from app info and cluster properties)
   */
  private def getPropertyValueFromSource(key: String): Option[String] = {
    getAllSourceProperties.get(key)
  }

  /**
   * Used to get the property value in the following priority order:
   * 1. Recommendations (this also includes the user-enforced properties)
   * 2. Source Spark properties (i.e. from app info and cluster properties)
   */
  def getPropertyValue(key: String): Option[String] = {
    AutoTuner.getCombinedPropertyFn(recommendations, getAllSourceProperties)(key)
  }

  /**
   * Get combined properties from the app info and cluster properties.
   */
  private lazy val getAllSourceProperties: Map[String, String] = {
    // the cluster properties override the app properties as
    // it is provided by the user.
    appInfoProvider.getAllProperties
  }

  /**
   * Combined tuning table that merges the default tuning definitions with user-defined ones.
   * Properties in the 'exclude' list are excluded from the final table.
   * Properties in the 'preserve' list are added with enabled=true and bootstrapEntry=true.
   * Properties in the 'enforced' map are added with enabled=true
   * Mutable to allow adding new definitions at runtime.
   */
  private lazy val finalTuningTable: Map[String, TuningEntryDefinition] = {
    // Start with the base tuning table and any tuning definitions from the target cluster
    val baseMap = scala.collection.mutable.Map.empty[String, TuningEntryDefinition] ++
      TuningEntryDefinition.TUNING_TABLE ++
      platform.targetCluster
        .map(_.getSparkProperties.tuningDefinitionsMap)
        .getOrElse(Map.empty[String, TuningEntryDefinition])

    // Enable platform-specific tuning entries.
    // Uses getEntryDefinition to preserve the full YAML metadata for disabled entries.
    platform.platformEnabledTuningEntries.foreach { key =>
      val tuningDefn = baseMap.getOrElseUpdate(key,
        TuningEntryDefinition.getEntryDefinition(key).getOrElse(TuningEntryDefinition(key)))
      tuningDefn.markAsEnable()
    }

    Seq(PySparkMemoryTuningPolicy.YARN_IS_PYTHON_KEY,
      PySparkMemoryTuningPolicy.KUBERNETES_RESOURCE_TYPE_KEY).foreach { key =>
      baseMap.getOrElseUpdate(key, detachedTuningDefinition(key))
    }

    // Exclude properties specified in the skip list (Tool specific or
    // user specified using `exclude` section in target cluster)
    skippedRecommendations.foreach(baseMap.remove)

    // Add or update tuning definitions for limited logic properties (Tool specific
    // or user specified using `preserve` section in target cluster)
    limitedLogicRecommendations.foreach { key =>
      val tuningDefn = baseMap.getOrElseUpdate(key, TuningEntryDefinition(key))
      tuningDefn.markAsEnable()
    }

    // Add or update tuning definitions for user-enforced properties
    platform.userEnforcedRecommendations.keys.filterNot(isDroppedOffHeapProperty).foreach { key =>
      // All user-enforced properties should be enabled and have bootstrap entries.
      val tuningDefn = baseMap.getOrElseUpdate(key, TuningEntryDefinition(key))
      tuningDefn.markAsEnable()
    }
    baseMap.toMap
  }

  /** Use runtime-compatible batch parsing only for profiling, where evidence needs this value. */
  private def buildTuningEntry(
      key: String,
      originalValue: Option[String],
      tunedValue: Option[String],
      definition: Option[TuningEntryDefinition]): TuningEntryBase = {
    if (autoTunerHelper == ProfilingAutoTunerHelper &&
        key == GpuBatchAndConcurrencyKeys.BatchSizeBytes && definition.exists(_.isMemoryProperty)) {
      new RuntimeByteTuningEntry(key, originalValue, tunedValue, definition)
    } else if (autoTunerHelper == ProfilingAutoTunerHelper &&
        SparkTaskSlotModel.TargetTaskResourceKeys.contains(key)) {
      new RuntimeValidatedTuningEntry(key, originalValue, tunedValue, definition)
    } else {
      TuningEntry.build(key, originalValue, tunedValue, definition)
    }
  }

  def initRecommendations(): Unit = {
    finalTuningTable.keys.foreach { key =>
      // no need to add new records if they are missing from props
      getPropertyValueFromSource(key).foreach { propVal =>
        val recommendationVal = buildTuningEntry(key, Option(propVal), None,
          finalTuningTable.get(key))
        recommendations(key) = recommendationVal
      }
    }

    // Add properties with limited logic to the recommendations.
    // These properties should preserve their values from the source application.
    limitedLogicRecommendations.foreach { key =>
      getPropertyValueFromSource(key).foreach { sourceValue =>
        val recomRecord = recommendations.getOrElseUpdate(key,
          buildTuningEntry(key, Some(sourceValue), None, finalTuningTable.get(key)))
        recomRecord.setRecommendedValue(sourceValue)
      }
    }

    // Add the enforced properties to the recommendations.
    platform.userEnforcedRecommendations.filterNot { case (key, _) =>
      isDroppedOffHeapProperty(key)
    }.foreach {
      case (key, value) =>
        val recomRecord = recommendations.getOrElseUpdate(key,
          buildTuningEntry(key, getPropertyValueFromSource(key), None, finalTuningTable.get(key)))
        recomRecord.setRecommendedValue(value)
        appendComment(getEnforcedPropertyComment(key))
    }
  }

  /**
   * Marks a Spark property as unresolved in the recommendations.
   *
   * This function is used when AutoTuner cannot determine a value for a required property
   * (e.g., executor memory).  This will cause a placeholder ("[FILL_IN_VALUE]") to be shown
   * in the AutoTuner output. However, if the property is excluded (i.e. not in the final tuning
   * table), this does nothing.
   */
  private def markAsUnresolved(sparkProperty: String, fillInValue: Option[String] = None): Unit = {
    finalTuningTable.get(sparkProperty).foreach { tuningDef =>
      val recomRecord = recommendations.getOrElseUpdate(sparkProperty,
        buildTuningEntry(sparkProperty, getPropertyValueFromSource(sparkProperty),
          None, Some(tuningDef)))
      recomRecord.markAsUnresolved(fillInValue)
    }
  }

  /**
   * Append a comment to the list by looking up the missing comment if any in the tuningEntry
   * table.
   *
   * A property is either set in the source application or it is not, so the comment is emitted at
   * most once even when several passes recommend a value for the same key.
   *
   * @param key the property set by the autotuner.
   */
  private def appendMissingComment(key: String): Unit = {
    val tuningDefinition = finalTuningTable.get(key)
    val missingCommentPolicy = tuningDefinition
      .map(_.getMissingCommentPolicy)
      .getOrElse(MissingCommentPolicy.default)
    if (missingCommentPolicy != MissingCommentPolicy.Omit && keysWithMissingComment.add(key)) {
      val missingComment = tuningDefinition
        .flatMap(_.getMissingComment())
        .getOrElse(s"was not set.")
      appendComment(key, missingComment)
    }
  }

  /**
   * Append a comment to the list by looking up the persistent comment if any.
   * @param key the property set by the autotuner.
   */
  private def appendPersistentComment(key: String): Unit = {
    finalTuningTable.get(key).foreach { eDef =>
      eDef.getPersistentComment().foreach { comment =>
        appendComment(key, comment)
      }
    }
  }

  /**
   * Append a comment to the list by looking up the updated comment if any in the tuningEntry
   * table. If it is not defined in the table, then add nothing.
   * @param key the property set by the autotuner.
   */
  private def appendUpdatedComment(key: String): Unit = {
    finalTuningTable.get(key).foreach { eDef =>
      eDef.getUpdatedComment().foreach { comment =>
        appendComment(key, comment)
      }
    }
  }

  /**
   * Append the description of the property as a comment.
   * @param key the property set by the autotuner.
   */
  private def appendDescriptionAsComment(key: String): Unit = {
    finalTuningTable.get(key).foreach { eDef =>
      val comment = if (eDef.getDescription.isEmpty) {
        s"No description available."
      } else {
        eDef.getDescription
      }
      appendComment(key, comment)
    }
  }

  /**
   * Determines if the recommendation should be ignored.
   * Criteria:
   * - The property is in the skipped recommendations list
   * - The property is in the limited logic recommendations list
   * - The property is preserved from source values or otherwise marked for limited logic
   * - The property is enforced by the user
   *
   * Preserved and enforced properties are handled during initRecommendations() and
   * initialization of finalTuningTable, so later recommendation logic should not overwrite them.
   * @param key the property to check
   * @return true if the recommendation should be ignored, false otherwise
   */
  private def ignoreRecommendation(key: String): Boolean = {
    skippedRecommendations.contains(key) || limitedLogicRecommendations.contains(key) ||
      platform.getUserEnforcedSparkProperty(key).isDefined
  }

  private def ignoreCoordinatedPySparkMemoryRecommendation(key: String): Boolean = {
    if (platform.isPropertyPreserved(key)) {
      skippedRecommendations.contains(key) ||
        platform.getUserEnforcedSparkProperty(key).isDefined
    } else {
      ignoreRecommendation(key)
    }
  }

  private def isCoordinatedPySparkMemoryOutputEligible(key: String, valueMB: Long): Boolean = {
    if (ignoreCoordinatedPySparkMemoryRecommendation(key)) {
      false
    } else {
      finalTuningTable.get(key).exists { definition =>
        val prospectiveEntry = buildTuningEntry(
          key, getPropertyValue(key), None, Some(definition))
        prospectiveEntry.setRecommendedValue(s"${valueMB}m")
        shouldIncludeInFinalRecommendations(prospectiveEntry)
      }
    }
  }

  private def appendRecommendationInternal(
      key: String,
      value: String,
      allowCoordinatedPreserveOverride: Boolean): Unit = {
    val ignore = if (allowCoordinatedPreserveOverride) {
      ignoreCoordinatedPySparkMemoryRecommendation(key)
    } else {
      ignoreRecommendation(key)
    }
    if (ignore) {
      return
    }
    // Update the recommendation entry or update the existing one.
    val recomRecord = recommendations.getOrElseUpdate(key,
      buildTuningEntry(key, getPropertyValue(key), None, finalTuningTable.get(key)))
    // if the value is not null, then proceed to add the recommendation.
    Option(value).foreach { nonNullValue =>
      recomRecord.setRecommendedValue(nonNullValue)
      recomRecord.getOriginalValue match {
        case None =>
          // add missing comment if any
          appendMissingComment(key)
        case Some(originalValue) if originalValue != recomRecord.getTuneValue() =>
          // add updated comment if any
          appendUpdatedComment(key)
        case _ =>
          // do not add any comment if the tuned value is the same as the original value
      }
      // add the persistent comment if any.
      appendPersistentComment(key)
    }
  }

  def appendRecommendation(key: String, value: String): Unit = {
    appendRecommendationInternal(key, value, allowCoordinatedPreserveOverride = false)
  }

  /**
   * Append one side of a fully validated PySpark memory transfer. This is deliberately narrower
   * than normal recommendation handling: it may replace a preserved value, but never an enforced
   * or skipped value. Callers must invoke it only after the complete source/target pair succeeds.
   */
  private def appendCoordinatedPySparkMemoryRecommendation(key: String, valueMB: Long): Unit = {
    if (valueMB > 0L) {
      // The successful heuristic replaces this one preserved value, so its earlier preserve
      // comment would now be misleading. Preserve comments for every unrelated key remain.
      comments -= getPreservedPropertyComment(key)
      appendRecommendationInternal(key, s"${valueMB}m",
        allowCoordinatedPreserveOverride = true)
    }
  }

  /**
   * Safely appends the recommendation to the given key.
   * It skips if the value is 0.
   */
  def appendRecommendation(key: String, value: Long): Unit = {
    if (value > 0L) {
      appendRecommendation(key: String, s"$value")
    }
  }

  /**
   * Safely appends the recommendation to the given key.
   * It skips if the value is 0.0.
   */
  def appendRecommendation(key: String, value: Double): Unit = {
    if (value > 0.0) {
      appendRecommendation(key: String, s"$value")
    }
  }
  /**
   * Safely appends the recommendation to the given key.
   * It appends "m" to the string value. It skips if the value is 0 or null.
   */
  def appendRecommendationForMemoryMB(key: String, value: String): Unit = {
    if (value != null && value.toDouble > 0.0) {
      appendRecommendation(key, s"${value}m")
    }
  }

  /**
   * Remove the recommendation for the given key if it exists.
   */
  private def removeRecommendation(key: String): Unit = {
    this.recommendations.get(key).foreach(_.markAsRemoved())
  }

  /**
   * Try to figure out the recommended instance type to use and set
   * the executor cores and instances based on that instance type.
   * Returns None if the platform doesn't support specific instance types.
   */
  private def configureGPURecommendedInstanceType(): Unit = {
    val hasUsableTargetWorkerInfo = platform.getTargetWorkerInfo.exists { worker =>
      worker.cpuCores > 0 && worker.memoryGB > 0 && worker.getGpu.count > 0 &&
        worker.getGpu.device.isDefined
    }
    if (selectedClusterSizingStrategy == ConstantTotalCoresStrategy &&
        !platform.isPlatformCSP && !hasUsableTargetWorkerInfo) {
      appendComment(missingTargetWorkerInfoForConstantCoresComment)
    }
    platform.createRecommendedGpuClusterInfo(recommendations, getAllSourceProperties,
      selectedClusterSizingStrategy)
    platform.recommendedClusterInfo.foreach { gpuClusterRec =>
      val coreKey = SparkTaskSlotModel.Properties.ExecutorCores
      platform.recommendedWorkerNode.foreach { worker =>
        val coresPerGpu = worker.cores / worker.numGpus
        if (platform.isPropertyUserOverridden(coreKey) &&
            gpuClusterRec.coresPerExecutor > coresPerGpu) {
          appendComment(s"'$coreKey' is ${gpuClusterRec.coresPerExecutor}, but target worker " +
            s"${worker.name} has only $coresPerGpu CPU core(s) per GPU. " +
            "The requested executor may not fit; reduce the core setting or use a larger worker.")
        }
      }
      // TODO: Should we skip recommendation if cores per executor is lower than a min value?
      appendRecommendation(
        SparkTaskSlotModel.Properties.ExecutorCores, gpuClusterRec.coresPerExecutor)
      if (gpuClusterRec.numExecutors > 0) {
        // Note: This is replaced by the starting executor count if dynamic allocation is enabled.
        appendRecommendation("spark.executor.instances", gpuClusterRec.numExecutors)
      }
    }
  }

  /**
   * Returns the label of the multithread read core multiplier property from
   * the tuning table, if present.
   * This is used when calculating the number of threads for
   * 'spark.rapids.sql.multiThreadedRead.numThreads'.
   */
  private def getMultithreadReadCoreMultiplierProperty: Option[String] = {
    val coreMultiplierDefs = finalTuningTable.values
      .filter(_.getCategoryAsEnum == CategoryEnum.MultiThreadReadCoreMultiplier)
    // If more than one property is found for the multithread read core multiplier category,
    // we do not know which one to use. Therefore, raise an error.
    require(coreMultiplierDefs.size <= 1,
      s"Only one multithread read core multiplier property is allowed. " +
        s"Found: ${coreMultiplierDefs.map(_.label).mkString(", ")}")

    coreMultiplierDefs.headOption.map(_.label)
  }

  /**
   * Legacy pre-dynamic-admission estimate based on selected GPU device capacity and the
   * configured tools memory-per-task value. This path retains the tools maximum, including its
   * shipped max-4 default.
   */
  private def calculateLegacyConcurrentGpuTasks(): Long = {
    Math.min(configProvider.getEntry("CONC_GPU_TASKS").getMax.toLong,
      platform.recommendedGpuDevice.getGpuConcTasks(
        configProvider.getEntry("GPU_MEM_PER_TASK").getDefaultAsMemory(ByteUnit.MiB)))
  }

  /** Resolve a runtime property as the current controls will emit it in the target. */
  private def getEmittedTargetRuntimeProperty(key: String): Option[String] = {
    platform.getUserEnforcedSparkProperty(key) match {
      case Some(value) => Some(value)
      case None if limitedLogicRecommendations.contains(key) =>
        getPropertyValueFromSource(key)
      case None if skippedRecommendations.contains(key) => None
      case None =>
        recommendations.get(key).map(_.getTuneValue())
          .orElse(getPropertyValueFromSource(key))
    }
  }

  /**
   * Resolve an effective runtime input for a target model. Contradictory skip and limited controls
   * remain unresolved so a model cannot silently use the emitted preserved value or substitute a
   * runtime default.
   */
  private def getModeledTargetRuntimeProperty(
      key: String): Either[String, Option[String]] = {
    if (platform.getUserEnforcedSparkProperty(key).isEmpty &&
        skippedRecommendations.contains(key) && limitedLogicRecommendations.contains(key)) {
      Left(s"'$key' has conflicting target controls: it is both skipped and " +
        "preserved or caller-limited")
    } else {
      Right(getEmittedTargetRuntimeProperty(key))
    }
  }

  /** Batch values used by final output and by conservative footprint compatibility checks. */
  private case class TargetBatchResolution(
      emitted: Option[GpuConcurrencySeed.TargetBatch],
      footprintComparable: Option[GpuConcurrencySeed.TargetBatch])

  /**
   * Resolve the batch recommendation that will be appended after cluster calculations. Conflicting
   * skip and limited controls still emit their source value, but are not safe for footprint reuse.
   */
  private def resolveTargetBatch: TargetBatchResolution = {
    import GpuConcurrencySeed._

    val batchSizeProperty = GpuBatchAndConcurrencyKeys.BatchSizeBytes
    platform.getUserEnforcedSparkProperty(batchSizeProperty) match {
      case Some(value) =>
        val enforced = Some(TargetBatch(value, EnforcedBatch))
        TargetBatchResolution(enforced, enforced)
      case None =>
        val source = getPropertyValueFromSource(batchSizeProperty)
        val sourceOrigin = if (platform.isPropertyPreserved(batchSizeProperty)) {
          PreservedBatch
        } else {
          LimitedBatch
        }
        if (skippedRecommendations.contains(batchSizeProperty) &&
            limitedLogicRecommendations.contains(batchSizeProperty)) {
          TargetBatchResolution(source.map(TargetBatch(_, sourceOrigin)), None)
        } else if (skippedRecommendations.contains(batchSizeProperty)) {
          TargetBatchResolution(None, None)
        } else if (limitedLogicRecommendations.contains(batchSizeProperty)) {
          val limited = source.map(TargetBatch(_, sourceOrigin))
          TargetBatchResolution(limited, limited)
        } else {
          val recommended = Some(TargetBatch(
            configProvider.getEntry("BATCH_SIZE_BYTES").getDefault, RecommendedBatch))
          TargetBatchResolution(recommended, recommended)
        }
      }
  }

  /** Select the plugin-compatible model, then build its nominal target RMM pool. */
  private def calculateNominalTargetRmmPool(
      pluginVersion: String):
      Either[String, RapidsRmmPoolModel.NominalRmmPool] = {
    RapidsPluginCapabilities.rmmPoolSizingProfile(pluginVersion).flatMap {
      calculateNominalTargetRmmPoolForProfile
    }
  }

  /** Resolve prospective target values against the selected profile's plugin defaults. */
  private def calculateNominalTargetRmmPoolForProfile(
      profile: RapidsRmmPoolModel.RmmPoolSizingProfile):
      Either[String, RapidsRmmPoolModel.NominalRmmPool] = {
    import RapidsRmmPoolModel.{NominalRmmPoolInput, Properties => RmmProperties}
    import RuntimeConfigParser._

    val defaults = profile.runtimeDefaults

    def runtimeValue(key: String, defaultValue: String): Either[String, String] = {
      getModeledTargetRuntimeProperty(key).map(_.getOrElse(defaultValue))
    }

    def parsedRuntimeValue[T](
        key: String,
        defaultValue: String,
        parser: String => Option[T]): Either[String, T] = {
      runtimeValue(key, defaultValue).flatMap { rawValue =>
        parser(rawValue).toRight(s"'$key' could not be resolved to a valid value")
      }
    }

    val capacitySpec = platform.recommendedTargetGpuDeviceMemoryCapacitySpec
    for {
      capacity <- parsePositiveBytes(capacitySpec.rawValue)
        .toRight("'target GPU device capacity' could not be resolved to a valid value")
      allocFraction <- parsedRuntimeValue(
        RmmProperties.AllocationFraction, defaults.allocationFraction, parseFraction)
      maxAllocFraction <- parsedRuntimeValue(
        RmmProperties.MaximumAllocationFraction, defaults.maximumAllocationFraction, parseFraction)
      minAllocFraction <- parsedRuntimeValue(
        RmmProperties.MinimumAllocationFraction, defaults.minimumAllocationFraction, parseFraction)
      baseReserveBytes <- parsedRuntimeValue(
        RmmProperties.BaseReserve, defaults.baseReserve, parseNonNegativeBytes)
      uvmEnabled <- parsedRuntimeValue(
        RmmProperties.UvmEnabled, defaults.uvmEnabled, parseBoolean)
      rmmAllocatorMode <- runtimeValue(
        RmmProperties.RmmAllocatorMode, defaults.rmmAllocatorMode)
      shuffleMode <- runtimeValue(RmmProperties.ShuffleMode, defaults.shuffleMode)
      ucxBounceBufferSize <- if (
          profile.usesUcxBounceBufferReserve(rmmAllocatorMode, shuffleMode)) {
        parsedRuntimeValue(
          RmmProperties.UcxBounceBufferSize, defaults.ucxBounceBufferSize,
          parseNonNegativeBytes)
      } else {
        Right(0L)
      }
      chunkedPackPoolSize <- parsedRuntimeValue(
        RmmProperties.ChunkedPackPoolSize, defaults.chunkedPackPoolSize, parseNonNegativeBytes)
      exactAllocation <- getModeledTargetRuntimeProperty(RmmProperties.ExactAllocation)
      pool <- profile.calculateNominalPool(NominalRmmPoolInput(
          deviceCapacityBytes = capacity.bytes,
          capacitySource = capacitySpec.source,
          allocFraction = allocFraction,
          maxAllocFraction = maxAllocFraction,
          minAllocFraction = minAllocFraction,
          baseReserveBytes = baseReserveBytes,
          rmmAllocatorMode = rmmAllocatorMode,
          shuffleMode = shuffleMode,
          ucxBounceBufferSizeBytes = ucxBounceBufferSize,
          chunkedPackPoolSizeBytes = chunkedPackPoolSize,
          exactAllocationConfigured = exactAllocation.isDefined,
          uvmEnabled = uvmEnabled))
    } yield pool
  }

  private def batchChangeComment(
      changed: GpuConcurrencySeed.ChangedBatch): String = {
    import GpuConcurrencySeed._
    s"was not recommended from historical '$FootprintMetricName' because the " +
      s"${changed.origin.label} target configuration changes " +
      s"'${GpuBatchAndConcurrencyKeys.BatchSizeBytes}' from " +
      s"${changed.source.display} to ${changed.target.display}. Batch-size tuning is " +
      s"independent of this heuristic, and cross-batch footprint scaling is not modeled. " +
      s"Re-profile with ${changed.target.display}, or preserve or enforce " +
      s"${changed.source.display}, to enable the footprint-based recommendation."
  }

  private def unknownBatchComment: String = {
    import GpuConcurrencySeed._
    s"was not recommended from historical '$FootprintMetricName' because the source or " +
      s"target '${GpuBatchAndConcurrencyKeys.BatchSizeBytes}' could not be resolved. " +
      s"Set or preserve a known target batch " +
      s"size that matches the profiled value, or re-profile with the intended target " +
      s"configuration."
  }

  private def unsupportedPoolComment(reason: String): String = {
    import GpuConcurrencySeed._
    s"was not recommended from historical '$FootprintMetricName' because a nominal target " +
      s"RMM pool could not be modeled: $reason. Set a valid target GPU device capacity and " +
      s"ordinary discrete-GPU RMM settings, or rely on plugin runtime auto-tuning."
  }

  private def calculateTargetTaskSlotsPerGpu:
      Either[String, SparkTaskSlotModel.TaskSlotsPerGpu] = {
    import RuntimeConfigParser._
    import SparkTaskSlotModel.{Properties => TaskProperties}

    def parsedTargetValue[T](
        key: String,
        defaultValue: Option[String],
        parser: String => Option[T],
        expectedType: String): Either[String, T] = {
      getModeledTargetRuntimeProperty(key).flatMap { targetValue =>
        targetValue.orElse(defaultValue).flatMap(parser)
          .toRight(s"'$key' could not be resolved to $expectedType")
      }
    }

    for {
      executorCores <- parsedTargetValue(
        TaskProperties.ExecutorCores, None, parsePositiveInt, "a positive integer")
      executorGpuAmount <- parsedTargetValue(
        TaskProperties.ExecutorGpuAmount, None, parsePositiveExecutorResourceAmount,
        "a positive integer")
      taskCpus <- parsedTargetValue(
        TaskProperties.TaskCpus, Some(SparkTaskSlotModel.SupportedRuntimeDefaults.TaskCpus),
        parsePositiveInt, "a positive integer")
      taskGpuAmount <- parsedTargetValue(
        TaskProperties.TaskGpuAmount, None, parsePositiveDouble, "a positive number")
      slots <- SparkTaskSlotModel.calculateTaskSlotsPerGpu(SparkTaskSlotModel.TargetTaskSlotInput(
        executorCores = executorCores,
        executorGpuAmount = executorGpuAmount,
        taskCpus = taskCpus,
        taskGpuAmount = taskGpuAmount))
    } yield slots
  }

  private def unsupportedTaskSlotsComment(reason: String): String = {
    import SparkTaskSlotModel.{Properties => TaskProperties}
    s"was not recommended from historical '${GpuConcurrencySeed.FootprintMetricName}' because " +
      s"effective target task slots per GPU could not be modeled: $reason. Set valid " +
      s"'${TaskProperties.ExecutorCores}', '${TaskProperties.ExecutorGpuAmount}', " +
      s"'${TaskProperties.TaskCpus}', and '${TaskProperties.TaskGpuAmount}' values for the " +
      s"supported one-GPU-per-executor target, or rely on plugin runtime auto-tuning."
  }

  private def invalidExplicitToolCapComment(rawValue: String): String = {
    import GpuConcurrencySeed._
    s"was not recommended from historical '$FootprintMetricName' because the explicitly " +
      s"supplied operator tuning maximum 'CONC_GPU_TASKS.max=$rawValue' is not a positive " +
      s"integer. Correct or remove that maximum before using the footprint-based seed."
  }

  private def unresolvedRuntimeCapComment(reason: String): String = {
    import GpuConcurrencySeed._
    s"was not recommended from historical '$FootprintMetricName' because the prospective " +
      s"plugin task-count ceiling could not be resolved: $reason. Set a valid integer value, " +
      s"resolve conflicting target controls, or rely on plugin runtime auto-tuning."
  }

  private def footprintRecommendationComment(
      evidence: GpuConcurrencySeed.FootprintEvidence,
      pool: RapidsRmmPoolModel.NominalRmmPool,
      taskSlots: SparkTaskSlotModel.TaskSlotsPerGpu,
      result: GpuConcurrencySeed.Recommendation): String = {
    def diagnostic(value: Option[Double]): String = {
      value.map(v => ToolUtils.formatDoublePrecision(v, 2)).getOrElse("not available")
    }

    val optionalCaps = Seq(
      result.configuredCountCap.map(v => s"plugin maximum $v"),
      result.explicitToolCap.map(v => s"operator tuning maximum $v")).flatten
    val permitSizeMiB =
      RapidsGpuSemaphoreModel.AdmissionPermitSizeBytes /
        ByteUnit.MiB.toBytes(1L)
    val capText = (Seq(
      s"target task slots ${result.taskSlotCap} (CPU cap ${taskSlots.cpuSlotCap} from " +
        s"${taskSlots.input.executorCores} executor cores and " +
        s"${taskSlots.input.taskCpus} CPU(s) per task; GPU cap ${taskSlots.gpuSlotCap} from " +
        s"${taskSlots.input.taskGpuAmount} GPU per task)",
      s"$permitSizeMiB MiB permit representation ${result.permitRepresentabilityCap}") ++
      optionalCaps).mkString(", ")
    val warning = if (result.footprintExceedsRmmPool) {
      " WARN: The nominal target RMM pool is smaller than the historical single-task " +
        "footprint, so seed 1 does not establish that the task will fit."
    } else {
      ""
    }
    val asyncAssumption = if (pool.input.rmmAllocatorMode.equalsIgnoreCase(
        RapidsRmmPoolModel.RmmAllocatorModes.Async)) {
      " The effective ASYNC allocator is assumed to remain effective on the target CUDA " +
        "runtime and driver."
    } else {
      ""
    }
    s"was seeded at ${result.concurrentGpuTasks} from historical " +
      s"'${GpuConcurrencySeed.FootprintMetricName}'. " +
      s"Stage ${evidence.stageId} reported a maximum of ${evidence.maxBytes}b across " +
      s"${evidence.sampleCount} task-attempt update(s), with CV ${diagnostic(evidence.cv)} " +
      s"and max/mean ${diagnostic(evidence.maxOverMean)}. The unpadded nominal target RMM " +
      s"pool is ${pool.rmmPoolBytes}b. The model treats ${pool.input.deviceCapacityBytes}b from " +
      s"${pool.input.capacitySource.label} as both CUDA total and pre-startup free memory, " +
      s"subtracts the ${pool.input.chunkedPackPoolSizeBytes}b chunked-pack allocation and " +
      s"leaves ${pool.nominalFreeBytesBeforeReserve}b nominal free before the " +
      s"${pool.input.baseReserveBytes}b base reserve. The effective reserve is " +
      s"${pool.effectiveReserveBytes}b. The ${pool.input.rmmAllocatorMode} allocator with " +
      s"${pool.input.shuffleMode} shuffle applies alloc/min/max fractions " +
      s"${pool.input.allocFraction}/${pool.input.minAllocFraction}/" +
      s"${pool.input.maxAllocFraction}, and truncates RMM values to " +
      s"${pool.profileInfo.rmmAllocationAlignmentBytes}-byte alignment under the " +
      s"${pool.profileInfo.id} compatibility profile. " +
      s"The effective reserve includes ${pool.ucxReserveAdjustmentBytes}b from the plugin " +
      s"pool-sizing " +
      s"UCX adjustment, not the full UCX allocation. CUDA context, driver, and other future " +
      s"startup use are not modeled.$asyncAssumption Its floor " +
      s"quotient is ${result.rmmPoolToFootprintCandidate}, " +
      s"with caps for $capText. This is a memory-admission seed, not a guarantee of observed " +
      s"task concurrency or spill avoidance.$warning"
  }

  /** Apply historical footprint evidence only to plugin versions that support runtime tuning. */
  private def recommendConcurrentGpuTasksFromFootprint(pluginVersion: String): Unit = {
    import GpuConcurrencySeed._

    val key = GpuBatchAndConcurrencyKeys.ConcurrentGpuTasks
    def suppressRecommendation(): Unit = {
      skippedRecommendations += key
      recommendations.remove(key)
    }

    if (skippedRecommendations.contains(key) || limitedLogicRecommendations.contains(key)) {
      suppressRecommendation()
      return
    }

    selectFootprint(appInfoProvider.getGpuStageAggMetrics) match {
      case None =>
        // Preserve the current silent suppression when no usable modern-plugin evidence exists.
        suppressRecommendation()
      case Some(evidence) =>
        compareBatches(
          getPropertyValueFromSource(GpuBatchAndConcurrencyKeys.BatchSizeBytes),
          resolveTargetBatch.footprintComparable) match {
          case UnknownBatch =>
            appendComment(key, unknownBatchComment)
            suppressRecommendation()
          case changed: ChangedBatch =>
            appendComment(key, batchChangeComment(changed))
            suppressRecommendation()
          case _: CompatibleBatch =>
            calculateNominalTargetRmmPool(pluginVersion) match {
              case Left(reason) =>
                appendComment(key, unsupportedPoolComment(reason))
                suppressRecommendation()
              case Right(pool) =>
                calculateTargetTaskSlotsPerGpu match {
                  case Left(reason) =>
                    appendComment(key, unsupportedTaskSlotsComment(reason))
                    suppressRecommendation()
                  case Right(taskSlots) =>
                    val explicitToolCapRaw =
                      configProvider.getUserProvidedMax("CONC_GPU_TASKS")
                    val explicitToolCap =
                      explicitToolCapRaw.flatMap(RuntimeConfigParser.parsePositiveCount)
                    (explicitToolCapRaw, explicitToolCap) match {
                      case (Some(rawValue), None) =>
                        appendComment(key, invalidExplicitToolCapComment(rawValue))
                        suppressRecommendation()
                      case _ =>
                        val configuredCountCap = if (
                            RapidsPluginCapabilities.supportsMaxConcurrentGpuTasks(
                              Some(pluginVersion))) {
                          getModeledTargetRuntimeProperty(
                            GpuBatchAndConcurrencyKeys.MaxConcurrentGpuTasks).flatMap {
                            case None => Right(None)
                            case Some(rawValue) =>
                              RuntimeConfigParser.parseInt(rawValue)
                                .map(value => if (value > 0) Some(value.toLong) else None)
                                .toRight(
                                  s"'${GpuBatchAndConcurrencyKeys.MaxConcurrentGpuTasks}' " +
                                    s"could not be resolved to a valid integer")
                          }
                        } else {
                          Right(None)
                        }
                        configuredCountCap match {
                          case Left(reason) =>
                            appendComment(key, unresolvedRuntimeCapComment(reason))
                            suppressRecommendation()
                          case Right(countCap) =>
                            calculateRecommendation(pool.rmmPoolBytes, evidence.maxBytes,
                              taskSlots.effectiveSlots, countCap, explicitToolCap) match {
                              case Left(reason) =>
                                appendComment(key, unsupportedPoolComment(reason))
                                suppressRecommendation()
                              case Right(result) =>
                                appendRecommendation(key, result.concurrentGpuTasks)
                                appendComment(key,
                                  footprintRecommendationComment(evidence, pool, taskSlots, result))
                            }
                        }
                    }
                }
            }
        }
    }
  }

  /**
   * Extracts the unique cuDF plugin jar version from the application's classpath
   * entries. Returns None if no version (or more than one distinct version) is found.
   */
  private def getRapidsPluginJarVersion: Option[String] = {
    appInfoProvider.getRapidsJars
      .flatMap(autoTunerHelper.pluginJarRegEx.findAllMatchIn(_).map(_.group(1)))
      .distinct match {
        case Seq(ver) => Some(ver)
        case _ => None
      }
  }

  /**
   * Returns the resolved plugin version only when that version dynamically tunes GPU memory
   * admission. That branch suppresses the legacy formula and may emit a footprint-based seed.
   * Reference: https://github.com/NVIDIA/cudf-spark/pull/12374
   */
  private def getAutoTunedConcurrentGpuTasksPluginVersion: Option[String] = {
    getRapidsPluginJarVersion.filter { pluginVersion =>
      RapidsPluginCapabilities.supportsAutoConcurrentGpuTasks(Some(pluginVersion))
    }
  }

  /**
   * Recommendation for initial heap size based on certain amount of memory per core.
   * Note that we will later reduce this if needed for off heap memory.
   */
  def calcInitialExecutorHeapInMB(executorContainerMemCalculator: () => Double,
      numExecCores: Int): Long = {
    val maxExecutorHeap = Math.max(0, executorContainerMemCalculator()).toInt
    // give up to 2GB of heap to each executor core
    // TODO - revisit this in future as we could let heap be bigger
    Math.min(maxExecutorHeap,
      configProvider.getEntry("HEAP_PER_CORE").getDefaultAsMemory(ByteUnit.MiB) * numExecCores)
  }

  /**
   * Spark property value to use as an input baseline for recommendation calculations.
   * User-enforced values take precedence over preserved source values.
   */
  private def getBaselineSparkProperty(key: String): Option[String] = {
    platform.getEnforcedOrPreservedSparkProperty(key, getPropertyValueFromSource)
  }

  /**
   * Note: All memory values are in MB.
   */
  private case class MemorySettings(
    executorHeap: Option[Long],
    executorMemOverhead: Option[Long],
    pinnedMem: Option[Long],
    spillMem: Option[Long],
    sparkOffHeapMem: Option[Long],
    pySparkMem: Option[Long] = None
  ) {
    def hasAnyMemorySettings: Boolean = {
      executorMemOverhead.isDefined ||
        pinnedMem.isDefined ||
        spillMem.isDefined ||
        sparkOffHeapMem.isDefined
    }
  }

  private lazy val baselineMemorySettings: MemorySettings = {
    def baseline(key: String): Option[Long] =
      getBaselineSparkProperty(key).map(StringUtils.convertToMB(_, Some(ByteUnit.BYTE)))
    val executorHeap = baseline("spark.executor.memory")
    val executorMemOverhead = baseline("spark.executor.memoryOverhead")
    val pinnedMem = baseline("spark.rapids.memory.pinnedPool.size")
    val spillMem = baseline("spark.rapids.memory.spillPool.size")
    val sparkOffHeapMem = baseline("spark.memory.offHeap.size")
    MemorySettings(executorHeap, executorMemOverhead, pinnedMem, spillMem, sparkOffHeapMem)
  }

  private case class PySparkMemoryAdjustment(
      observedCurrentMB: Option[Long],
      layoutCurrentMB: Long,
      desiredTargetMB: Option[Long],
      needsTelemetryRetry: Boolean,
      guidance: Option[String])

  // Validate policy overrides when the tuner is constructed, even when the application has no
  // matching Python-memory evidence.
  private val pySparkMemoryTuningPolicy = PySparkMemoryTuningPolicy.from(configProvider)

  private val pySparkTelemetryGuidance =
    "PySpark memory autotuning needs a telemetry-enabled retry."

  private def hasReliableProcessTreePythonVMemory: Boolean = {
    appInfoProvider.getSparkVersion.exists { sparkVersion =>
      val isFixedSpark3 =
        ToolUtils.compareVersions(sparkVersion, "3.5.7").exists(_ >= 0) &&
          ToolUtils.compareVersions(sparkVersion, "4.0.0").exists(_ < 0)
      val isFixedSpark4OrLater =
        ToolUtils.compareVersions(sparkVersion, "4.0.1").exists(_ >= 0)
      isFixedSpark3 || isFixedSpark4OrLater
    }
  }

  private def recommendPySparkTelemetrySettings(): Unit = {
    appendRecommendation(PySparkMemoryTuningPolicy.PROCESS_TREE_METRICS_KEY, "true")
    appendRecommendation(PySparkMemoryTuningPolicy.STAGE_EXECUTOR_METRICS_KEY, "true")
    appendRecommendation(PySparkMemoryTuningPolicy.METRICS_POLLING_INTERVAL_KEY,
      configProvider.getEntry(PySparkMemoryTuningPolicy.METRICS_POLLING_INTERVAL).getDefault)
  }

  /**
   * Return the setting that makes the cluster manager include PySpark memory in the executor
   * resource request.
   */
  private def pySparkMemoryReservationConfig: Option[(String, String)] = {
    sparkMaster.collect {
      case Yarn => PySparkMemoryTuningPolicy.YARN_IS_PYTHON_KEY -> "true"
      case Kubernetes => PySparkMemoryTuningPolicy.KUBERNETES_RESOURCE_TYPE_KEY -> "python"
    }
  }

  private def hasPositivePySparkMemory: Boolean = {
    platform.getPySparkMemoryMB(getPropertyValue).exists(_ > 0L)
  }

  private def enablePySparkMemoryReservationConfig(): Unit = {
    if (hasPositivePySparkMemory) {
      pySparkMemoryReservationConfig.foreach { case (key, _) =>
        finalTuningTable.get(key).foreach(_.markAsEnable())
      }
    }
  }

  /**
   * Return whether the required reservation value is already effective or can be emitted.
   * Rebalancing must not move memory into PySpark unless the cluster manager will reserve it.
   */
  private def isPySparkMemoryReservationConfigOutputEligible: Boolean = {
    pySparkMemoryReservationConfig.forall { case (key, value) =>
      if (skippedRecommendations.contains(key)) {
        false
      } else if (ignoreRecommendation(key)) {
        getPropertyValue(key).contains(value)
      } else {
        getPropertyValue(key).contains(value) || finalTuningTable.get(key).exists { definition =>
          val prospectiveEntry = buildTuningEntry(
            key, getPropertyValue(key), None, Some(definition))
          prospectiveEntry.setRecommendedValue(value)
          shouldIncludeInFinalRecommendations(prospectiveEntry)
        }
      }
    }
  }

  private def recommendPySparkMemoryReservationConfig(): Unit = {
    if (hasPositivePySparkMemory) {
      pySparkMemoryReservationConfig.foreach { case (key, value) =>
        finalTuningTable.get(key).foreach(_.markAsEnable())
        appendRecommendation(key, value)
      }
    }
  }

  private def ceilToGiBInMB(value: BigDecimal): Option[Long] = {
    val gibibytes = (value / BigDecimal(1024)).setScale(0, BigDecimal.RoundingMode.CEILING)
    if (gibibytes.isValidLong) {
      try {
        Some(Math.multiplyExact(gibibytes.toLong, 1024L))
      } catch {
        case _: ArithmeticException => None
      }
    } else {
      None
    }
  }

  /** Derive a target without changing the normal executor-memory layout. */
  private lazy val pySparkMemoryAdjustment: Option[PySparkMemoryAdjustment] = {
    val evidence = appInfoProvider.getPySparkMemoryEvidence
    if (evidence.isEmpty) {
      None
    } else {
      val observedCurrent = platform.getPySparkMemoryMB(getPropertyValueFromSource).filter(_ > 0L)
      val layoutCurrent = getBaselineSparkProperty(PySparkMemoryTuningPolicy.PYSPARK_MEMORY_KEY)
        .flatMap(value => platform.getPySparkMemoryMB(_ => Some(value)))
        .getOrElse(observedCurrent.getOrElse(0L))
      val peaks = evidence.iterator.flatMap(_.executorPythonVMemoryPeaks)
        .filter(_ > 0L).toSeq.sorted
      val processTreeEvidenceIsReliable = hasReliableProcessTreePythonVMemory
      val reliableProcessTreeEvidence = peaks.nonEmpty && processTreeEvidenceIsReliable
      val retryCandidate = observedCurrent.flatMap { current =>
        ceilToGiBInMB(BigDecimal(current) * pySparkMemoryTuningPolicy.retryGrowthFactor)
      }
      val candidate = observedCurrent.flatMap { _ =>
        if (reliableProcessTreeEvidence) {
          val rank = ((peaks.size.toLong * 95L + 99L) / 100L).toInt
          val peakMB = BigDecimal(peaks(rank - 1)) / BigDecimal(1024L * 1024L)
          val evidenceCandidate =
            ceilToGiBInMB(peakMB * pySparkMemoryTuningPolicy.evidenceHeadroomMultiplier)
          for {
            evidenceTarget <- evidenceCandidate
            retryTarget <- retryCandidate
          } yield Math.max(evidenceTarget, retryTarget)
        } else {
          retryCandidate
        }
      }
      val needsTelemetryRetry = processTreeEvidenceIsReliable &&
        (observedCurrent.isEmpty || peaks.isEmpty)
      val telemetryGuidance = if (needsTelemetryRetry &&
          pySparkMemoryTuningPolicy.recommendTelemetryConfigs) {
        Some(pySparkTelemetryGuidance)
      } else {
        None
      }
      val versionGuidance = if (!processTreeEvidenceIsReliable) {
        val sparkVersion = appInfoProvider.getSparkVersion.getOrElse("unknown")
        Some("ProcessTreePythonVMemory evidence was not used because Spark version " +
          s"$sparkVersion can report unreliable procfs metrics.")
      } else {
        None
      }
      val guidanceMessages = Seq(versionGuidance, telemetryGuidance).flatten
      val retryGuidance = if (guidanceMessages.nonEmpty) {
        Some(guidanceMessages.mkString(" "))
      } else {
        None
      }
      val guidance = if (observedCurrent.isEmpty) {
        retryGuidance
      } else if (candidate.isEmpty) {
        val selectedKey = pySparkMemoryTuningPolicy.rebalanceSource match {
          case PySparkMemoryRebalanceSource.Heap => "spark.executor.memory"
          case PySparkMemoryRebalanceSource.Overhead => "spark.executor.memoryOverhead"
        }
        val retryGuidanceSuffix = retryGuidance.map(guidance => s" $guidance").getOrElse("")
        Some("PySpark memory rebalance was not applied: " +
          s"observedCurrentMB=${observedCurrent.get}, layoutCurrentMB=$layoutCurrent, " +
          s"candidateMB=overflow, requiredDeltaMB=overflow, selectedSource=$selectedKey, " +
          s"availableDeltaMB=unknown, constraint=arithmetic. Reduce the configured " +
          s"multiplier to keep the candidate in the supported range.$retryGuidanceSuffix")
      } else if (!reliableProcessTreeEvidence) {
        retryGuidance
      } else {
        None
      }
      Some(PySparkMemoryAdjustment(observedCurrent, layoutCurrent,
        candidate.map(value => Math.max(value, observedCurrent.get)),
        needsTelemetryRetry, guidance))
    }
  }

  private def applyPySparkMemoryAdjustment(
      base: MemorySettings,
      protectedHeapFloorMB: Long,
      protectedOverheadFloorMB: Long): (MemorySettings, Option[String]) = {
    pySparkMemoryAdjustment.flatMap { adjustment =>
      adjustment.desiredTargetMB.filter(_ > adjustment.layoutCurrentMB).map { targetMB =>
        val delta = targetMB - adjustment.layoutCurrentMB
        val selectedKey = pySparkMemoryTuningPolicy.rebalanceSource match {
          case PySparkMemoryRebalanceSource.Heap => "spark.executor.memory"
          case PySparkMemoryRebalanceSource.Overhead => "spark.executor.memoryOverhead"
        }
        val availableDelta = pySparkMemoryTuningPolicy.rebalanceSource match {
          case PySparkMemoryRebalanceSource.Heap =>
            Math.max(0L, base.executorHeap.get - protectedHeapFloorMB)
          case PySparkMemoryRebalanceSource.Overhead =>
            Math.max(0L, base.executorMemOverhead.get - protectedOverheadFloorMB)
        }
        def conflict(category: String): (MemorySettings, Option[String]) = {
          val observed = adjustment.observedCurrentMB.map(_.toString).getOrElse("absent")
          val action = category match {
            case "enforced" =>
              " Remove or raise the conflicting enforced property to allow a full transfer."
            case "capacity" =>
              " Increase the selected source capacity or choose a larger executor layout."
            case "source-capability" =>
              " executor overhead is supported only for YARN and Kubernetes targets."
            case "memory-reservation" =>
              pySparkMemoryReservationConfig.map { case (key, value) =>
                s" Allow $key=$value so the cluster manager reserves PySpark memory."
              }.getOrElse("")
            case "output-eligibility" =>
              " Remove the selected source and PySpark memory from exclusion or limited-logic " +
                "lists to allow a full transfer."
            case _ => ""
          }
          (base, Some("PySpark memory rebalance was not applied: " +
            s"observedCurrentMB=$observed, layoutCurrentMB=${adjustment.layoutCurrentMB}, " +
            s"candidateMB=$targetMB, requiredDeltaMB=$delta, selectedSource=$selectedKey, " +
            s"availableDeltaMB=$availableDelta, constraint=$category.$action"))
        }
        val hasEnforcedConflict =
          platform.getUserEnforcedSparkProperty(selectedKey).isDefined ||
            platform.getUserEnforcedSparkProperty(
              PySparkMemoryTuningPolicy.PYSPARK_MEMORY_KEY).isDefined
        val rebalancedSourceMB = pySparkMemoryTuningPolicy.rebalanceSource match {
          case PySparkMemoryRebalanceSource.Heap => base.executorHeap.get - delta
          case PySparkMemoryRebalanceSource.Overhead => base.executorMemOverhead.get - delta
        }
        val hasOutputEligibilityConflict =
          !isCoordinatedPySparkMemoryOutputEligible(selectedKey, rebalancedSourceMB) ||
            !isCoordinatedPySparkMemoryOutputEligible(
              PySparkMemoryTuningPolicy.PYSPARK_MEMORY_KEY, targetMB)
        if (hasEnforcedConflict) {
          conflict("enforced")
        } else if (hasOutputEligibilityConflict) {
          conflict("output-eligibility")
        } else if (pySparkMemoryTuningPolicy.rebalanceSource ==
            PySparkMemoryRebalanceSource.Overhead &&
            !sparkMaster.contains(Yarn) && !sparkMaster.contains(Kubernetes)) {
          conflict("source-capability")
        } else if (!isPySparkMemoryReservationConfigOutputEligible) {
          conflict("memory-reservation")
        } else if (delta > availableDelta) {
          conflict("capacity")
        } else {
          pySparkMemoryTuningPolicy.rebalanceSource match {
            case PySparkMemoryRebalanceSource.Heap =>
              (base.copy(executorHeap = Some(base.executorHeap.get - delta),
                pySparkMem = Some(targetMB)), None)
            case PySparkMemoryRebalanceSource.Overhead =>
              (base.copy(executorMemOverhead = Some(base.executorMemOverhead.get - delta),
                pySparkMem = Some(targetMB)), None)
          }
        }
      }
    }.getOrElse((base, None))
  }

  private def generateInsufficientMemoryComment(
      executorHeap: Long,
      finalExecutorMemOverhead: Long,
      sparkOffHeapMemMB: Long,
      pySparkMemMB: Long): String = {
    val executorMemRequired =
      executorHeap + finalExecutorMemOverhead + sparkOffHeapMemMB + pySparkMemMB
    // Calculate total system memory needed, consistent with actual allocation logic:
    // - If nonExecutorMemory > 0: add absolute reservation
    // - Otherwise: divide by available fraction to account for container manager reservation
    val minTotalExecMemRequired: Long = if (nonExecutorMemory > 0) {
      executorMemRequired + nonExecutorMemory
    } else {
      (executorMemRequired / executorAvailableMemFraction).toLong
    }
    notEnoughMemComment(minTotalExecMemRequired, includeOffHeapAdvice = sparkOffHeapMemMB > 0)
  }

  private lazy val reserveSpillMemory: Boolean = {
    val configuredValue = configProvider.getEntry("RESERVE_SPILL_MEMORY").getDefault.trim
    configuredValue.toLowerCase match {
      case "true" => true
      case "false" => false
      case _ =>
        logWarning(s"Invalid value '$configuredValue' for tuning policy " +
          "'RESERVE_SPILL_MEMORY'; using default 'true'")
        true
    }
  }

  // scalastyle:off line.size.limit
  /**
   * Calculates recommended memory settings for a Spark executor container.
   *
   * The total memory for the executor is the sum of:
   *   executorHeap (spark.executor.memory)
   *   + executorMemOverhead (spark.executor.memoryOverhead)
   *   + sparkOffHeapMemMB (spark.memory.offHeap.size)
   *   + pySparkMemMB (spark.executor.pyspark.memory)
   *
   * Note: In the below examples, `0.8` is the fraction of the physical system memory
   * that is available to Spark executors (0.2 is reserved by Dataproc YARN).
   *
   * Example 1: g2-standard-8 machine (32 GB total memory) — Just enough memory
   *   - actualMemForExec =  32 GB * 0.8 = 25.6 GB
   *   - executorHeap = 16 GB
   *   - sparkOffHeapMemMB = 4 GB
   *   - execMemLeft = 25.6 GB - 16 GB - 4 GB = 5.6 GB
   *   - minOverhead = 1.6 GB (10% of executor heap) + 2 GB (min pinned) + 2 GB (min spill) = 5.6 GB
   *   - Since execMemLeft (5.6 GB) == minOverhead (5.6 GB), proceed with minimum memory recommendations:
   *   - Recommendation:
   *       - executorHeap = 16 GB, executorMemOverhead = 5.6 GB (with pinnedMem = 2 GB and spillMem = 2 GB)
   *
   * Example 2: g2-standard-16 machine (64 GB total memory) — Not enough memory
   *   - actualMemForExec = 64 GB * 0.8 = 51.2 GB
   *   - executorHeap = 32 GB
   *   - sparkOffHeapMemMB = 20 GB
   *   - execMemLeft = 51.2 GB - 32 GB - 20 GB = -0.8 GB
   *   - minOverhead = 2 GB (min pinned) + 2 GB (min spill) + 3.2 GB (10% of executor heap) = 7.2 GB
   *   - Since execMemLeft (-0.8 GB) < minOverhead (7.2 GB), do not proceed with recommendations
   *       - Add a warning comment indicating that the current setup is not optimal
   *           - minTotalExecMemRequired = (32 GB + 20 GB + 7.2 GB) / 0.8 = (59.2 GB / 0.8) = 74 GB (as we are using 80% of system memory)
   *           - Reduce off-heap size or use a larger machine with at least 74 GB system memory.
   *
   * Example 3: g2-standard-16 machine (64 GB total memory) — More memory available
   *   - actualMemForExec = 64 GB * 0.8 = 51.2 GB
   *   - executorHeap = 32 GB
   *   - sparkOffHeapMemMB = 10 GB
   *   - execMemLeft = 51.2 GB - 32 GB - 10 GB = 9.2 GB
   *   - minOverhead = 2 GB (min pinned) + 2 GB (min spill) + 3.2 GB (10% of executor heap) = 7.2 GB
   *   - Since execMemLeft (9.2 GB) > minOverhead (7.2 GB), proceed with recommendations.
   *       - Increase pinned and spill memory based on remaining memory (up to 4 GB max)
   *       - executorMemOverhead = 3 GB (pinned) + 3 GB (spill) + 3.2 GB = 9.2 GB
   *   - Recommendation:
   *       - executorHeap = 32 GB, executorMemOverhead = 9.2 GB (with pinnedMem = 3 GB and spillMem = 3 GB)
   *
   *
   * @param execHeapCalculator    Function that returns the executor heap size in MB
   * @param numExecutorCores      Number of executor cores
   * @param totalMemForExecExpr   Function that returns total memory available to the executor (MB)
   * @return Either a String with an error message if memory is insufficient,
   *         or a tuple containing:
   *           - pinned memory size (MB)
   *           - executor memory overhead size (MB)
   *           - executor heap size (MB)
   */
   // scalastyle:on line.size.limit
  private def calcOverallMemory(
      execHeapCalculator: () => Long,
      numExecutorCores: Int,
      totalMemForExecExpr: () => Double):
      Either[String, (MemorySettings, Option[String])] = {

    // Set executor heap using a baseline value, if present, otherwise max of
    // calculator result and 2GB/core.
    val unconstrainedExecutorHeapMB = execHeapCalculator()
    val executorHeapMB = baselineMemorySettings.executorHeap.getOrElse {
      Math.max(
        unconstrainedExecutorHeapMB,
        configProvider
          .getEntry("HEAP_PER_CORE")
          .getDefaultAsMemory(ByteUnit.MiB) * numExecutorCores)
    }
    val protectedHeapFloorMB =
      configProvider.getEntry("HEAP_PER_CORE").getMinAsMemory(ByteUnit.MiB) * numExecutorCores
    // Calculate total available memory for executors based on OS reserved memory:
    // - If nonExecutorMemory > 0: use absolute subtraction (for on-prem environments)
    // - If nonExecutorMemory = 0: use platform fraction (for CSPs with container managers)
    val totalMemForExecutors = totalMemForExecExpr.apply().toLong
    val totalMemMinusReserved: Long = if (nonExecutorMemory > 0) {
      totalMemForExecutors - nonExecutorMemory
    } else {
      // Our CSP instance map stores full node memory, but container managers
      // (e.g., YARN) may reserve a portion. Adjust to get the memory
      // actually available to the executor.
      totalMemForExecutors * executorAvailableMemFraction
    }.toLong
    // Calculate off-heap memory size using new hybrid scan detection logic
    val sparkOffHeapMemMB: Long = if (offHeapExcluded) {
      0L
    } else {
      baselineMemorySettings.sparkOffHeapMem.getOrElse(
        calculateOffHeapMemorySize(numExecutorCores))
    }
    val pySparkMemMB = pySparkMemoryAdjustment.map(_.layoutCurrentMB)
      .getOrElse(platform.getPySparkMemoryMB(getPropertyValue).getOrElse(0L))
    // Keep this calculation and final overhead selection on the same sizing path. Otherwise a CSP
    // could skip the specialized calculation here but still bypass budget-aware overhead below.
    val executorMemOverhead = if (useHostOffHeapLimitSizing) {
      calculateExecutorMemoryOverhead(
        totalMemMinusReserved, executorHeapMB, sparkOffHeapMemMB)
    } else {
      // If OffHeapLimit.enabled=false, use the old formula
      executorHeapMB * configProvider.getEntry("HEAP_OVERHEAD_FRACTION").getDefault.toDouble
    }.toLong
    val execMemLeft = totalMemMinusReserved - executorHeapMB - sparkOffHeapMemMB - pySparkMemMB
    val defaultPinnedMem = configProvider.getEntry("PINNED_MEMORY").getDefaultAsMemory(ByteUnit.MiB)
    val defaultSpillMem = configProvider.getEntry("SPILL_MEMORY").getDefaultAsMemory(ByteUnit.MiB)
    val spillFloor = if (reserveSpillMemory) {
      defaultSpillMem
    } else {
      baselineMemorySettings.spillMem.getOrElse(0L)
    }
    val minOverhead: Long = baselineMemorySettings.executorMemOverhead.getOrElse {
      if (useHostOffHeapLimitSizing) {
        executorMemOverhead
      } else {
        executorMemOverhead + defaultPinnedMem + spillFloor
      }
    }
    logDebug(s"Memory calculations:  totalMemMinusReserved=$totalMemMinusReserved MB, " +
      s"executorHeap=$executorHeapMB MB, sparkOffHeapMem=$sparkOffHeapMemMB MB, " +
      s"pySparkMem=$pySparkMemMB MB minOverhead=$minOverhead MB")
    if (execMemLeft >= minOverhead) {
      // this is hopefully path in the majority of cases because CSPs generally have a good
      // memory to core ratio
      // Calculate host off-heap limit size for pinned memory calculation
      // (only for onPrem when offHeapLimit is enabled)
      val hostOffHeapLimitSizeMB = if (useHostOffHeapLimitSizing) {
        val userOffHeapLimitOpt =
          getBaselineSparkProperty("spark.rapids.memory.host.offHeapLimit.size")
        if (userOffHeapLimitOpt.isDefined) {
          StringUtils.convertToMB(
            userOffHeapLimitOpt.get,
            Some(ByteUnit.BYTE))
        } else {
          executorMemOverhead + sparkOffHeapMemMB
        }
      } else {
        0L // Not used for CSP platforms or when offHeapLimit is disabled
      }

      // The host off-heap-limit path is independent of spill-reservation policy. Otherwise,
      // either retain the legacy equal split or make the residual (less explicit spill) available
      // to pinned memory.
      val pinnedMemCap = configProvider.getEntry("PINNED_MEMORY").getMaxAsMemory(ByteUnit.MiB)
      var pinnedMem = baselineMemorySettings.pinnedMem.getOrElse {
        if (useHostOffHeapLimitSizing && hostOffHeapLimitSizeMB > 0) {
          // Use new formula for onPrem platform
          calculatePinnedMemorySize(numExecutorCores, hostOffHeapLimitSizeMB)
        } else if (reserveSpillMemory) {
          Math.min(pinnedMemCap, (execMemLeft - executorMemOverhead) / 2)
        } else {
          val explicitSpillMem = baselineMemorySettings.spillMem.getOrElse(0L)
          Math.min(pinnedMemCap,
            Math.max(0L, execMemLeft - executorMemOverhead - explicitSpillMem))
        }
      }
      // Spill storage is set to the pinned size by default. Its not guaranteed to use just pinned
      // memory though so the size worst case would be doesn't use any pinned memory and uses
      // all off heap memory.
      var spillMem = baselineMemorySettings.spillMem.getOrElse {
        if (reserveSpillMemory) pinnedMem else 0L
      }
      var finalExecutorMemOverhead = baselineMemorySettings.executorMemOverhead.getOrElse {
        if (useHostOffHeapLimitSizing) {
          executorMemOverhead
        } else {
          // Budget-aware: claim the full available memory (execMemLeft) as overhead
          // so the container request (heap + overhead) covers the total node memory.
          // This ensures freed memory from HEAP_PER_CORE capping is not wasted, and
          // any residual budget is available as non-pinned spill fallback, JVM off-heap
          // headroom, and prevents K8s/YARN from over-scheduling the node.
          Math.max(executorMemOverhead + pinnedMem + spillMem, execMemLeft)
        }
      }
      // Handle the case when the final executor memory overhead is larger than the
      // available memory left for the executor.
      if (execMemLeft < finalExecutorMemOverhead) {
        // If there are any baseline memory settings (user-enforced or preserved),
        // add a warning comment indicating that the current setup is not optimal
        // and no memory-related tunings are recommended.
        if (baselineMemorySettings.hasAnyMemorySettings) {
          return Left(generateInsufficientMemoryComment(executorHeapMB, finalExecutorMemOverhead,
            sparkOffHeapMemMB, pySparkMemMB))
        }
        // Else update pinned and spill memory to use default values
        pinnedMem = defaultPinnedMem
        spillMem = if (reserveSpillMemory) defaultSpillMem else 0L
        finalExecutorMemOverhead = if (useHostOffHeapLimitSizing) {
          executorMemOverhead
        } else {
          executorMemOverhead + defaultPinnedMem + spillMem
        }
      }
      // Normal sizing includes pinned and spill pools in container overhead. Specialized sizing
      // budgets those pools under the host off-heap limit, so only JVM overhead is protected here.
      val protectedOverheadFloorMB = if (useHostOffHeapLimitSizing) {
        executorMemOverhead
      } else {
        executorMemOverhead + pinnedMem + spillMem
      }
      val baseSettings = MemorySettings(Some(executorHeapMB), Some(finalExecutorMemOverhead),
        Some(pinnedMem), Some(spillMem), Some(sparkOffHeapMemMB))
      val (revisedSettings, rebalanceComment) = applyPySparkMemoryAdjustment(
        baseSettings, protectedHeapFloorMB, protectedOverheadFloorMB)
      // Return the complete layout so the caller can append an atomic recommendation set.
      Right((revisedSettings, rebalanceComment))
    } else {
      // Add a warning comment indicating that the current setup is not optimal
      // and no memory-related tunings are recommended.
      // TODO: For CSPs, we should recommend a different instance type.
      Left(generateInsufficientMemoryComment(executorHeapMB, minOverhead,
        sparkOffHeapMemMB, pySparkMemMB))
    }
  }

  private def configureShuffleReaderWriterNumThreads(numExecutorCores: Int): Unit = {
    // if on a CSP using blob store recommend more threads for certain sizes. This is based on
    // testing on customer jobs on Databricks
    // didn't test with > 16 thread so leave those as numExecutorCores
    if (numExecutorCores < 4) {
      // leave as defaults - should we reduce less then default of 20? need more testing
    } else if (numExecutorCores >= 4 && numExecutorCores < 16) {
      appendRecommendation("spark.rapids.shuffle.multiThreaded.reader.threads", 20)
      appendRecommendation("spark.rapids.shuffle.multiThreaded.writer.threads", 20)
    } else if (numExecutorCores >= 16 && numExecutorCores < 20 && platform.isPlatformCSP) {
      appendRecommendation("spark.rapids.shuffle.multiThreaded.reader.threads", 28)
      appendRecommendation("spark.rapids.shuffle.multiThreaded.writer.threads", 28)
    } else {
      val numThreads = (numExecutorCores * 1.5).toLong
      appendRecommendation("spark.rapids.shuffle.multiThreaded.reader.threads", numThreads.toInt)
      appendRecommendation("spark.rapids.shuffle.multiThreaded.writer.threads", numThreads.toInt)
    }
  }

  // Currently only applies many configs for CSPs where we have an idea what network/disk
  // configuration is like. On prem we don't know so don't set these for now.
  private def configureMultiThreadedReaders(numExecutorCores: Int): Unit = {

    // Helper function to get the bounded number of threads
    def getBoundedNumThreads(coreMultiplier: Double): Int = {
      val numThreads = (numExecutorCores * coreMultiplier).toInt
      val numThreadsTuningEntry = configProvider.getEntry("MULTITHREAD_READ_NUM_THREADS")
      val minThreads = numThreadsTuningEntry.getMin.toInt
      val maxThreads = numThreadsTuningEntry.getMax.toInt
      val boundedThreads = Math.max(minThreads, Math.min(maxThreads, numThreads))
      logDebug(s"Bounded numThreads: $boundedThreads " +
        s"(raw=$numThreads, min=$minThreads, max=$maxThreads)")
      boundedThreads
    }

    val coreMultiplierProp =
      getMultithreadReadCoreMultiplierProperty.flatMap(getPropertyValue).map(_.toDouble)
    // If a core multiplier is defined in the property, use it to calculate
    // the number of threads for multithreaded reads.
    if (coreMultiplierProp.isDefined && !platform.isPlatformCSP) {
      appendRecommendation("spark.rapids.sql.multiThreadedRead.numThreads",
        getBoundedNumThreads(coreMultiplierProp.get))
      return
    }
    if (numExecutorCores < 4) {
      appendRecommendation("spark.rapids.sql.multiThreadedRead.numThreads",
        Math.max(20, numExecutorCores))
    } else if (numExecutorCores >= 4 && numExecutorCores < 8 && platform.isPlatformCSP) {
      appendRecommendation("spark.rapids.sql.multiThreadedRead.numThreads",
        Math.max(20, numExecutorCores))
    } else if (numExecutorCores >= 8 && numExecutorCores < 16 && platform.isPlatformCSP) {
      appendRecommendation("spark.rapids.sql.multiThreadedRead.numThreads",
        Math.max(40, numExecutorCores))
    } else if (numExecutorCores >= 16 && numExecutorCores < 20 && platform.isPlatformCSP) {
      appendRecommendation("spark.rapids.sql.multiThreadedRead.numThreads",
        Math.max(80, numExecutorCores))
      recommendUserProvidedMultithreadedCombineSize()
      appendRecommendation("spark.rapids.sql.format.parquet.multithreaded.combine.waitTime",
        configProvider.getEntry("READER_MULTITHREADED_COMBINE_WAIT_TIME").getDefault)
    } else {
      // For 20+ cores, use the core multiplier defined in tuning configs
      // to calculate the number of threads for multithreaded reads.
      val coreMultiplier =
        configProvider.getEntry("MULTITHREAD_READ_CORE_MULTIPLIER").getDefault.toDouble
      appendRecommendation("spark.rapids.sql.multiThreadedRead.numThreads",
        getBoundedNumThreads(coreMultiplier))
      if (platform.isPlatformCSP) {
        recommendUserProvidedMultithreadedCombineSize()
        appendRecommendation("spark.rapids.sql.format.parquet.multithreaded.combine.waitTime",
          configProvider.getEntry("READER_MULTITHREADED_COMBINE_WAIT_TIME").getDefault)
      }
    }
  }

  private def recommendUserProvidedMultithreadedCombineSize(): Unit = {
    val configName = "READER_MULTITHREADED_COMBINE_THRESHOLD"
    if (configProvider.isDefaultValueUserProvided(configName)) {
      appendRecommendation("spark.rapids.sql.reader.multithreaded.combine.sizeBytes",
        configProvider.getEntry(configName).getDefault)
    }
  }

  /**
   * Recommend dynamic allocation configurations for GPU runs.
   * Adjusts initialExecutors, minExecutors, and maxExecutors using the cluster sizing
   * strategy's executor count scale (the source/target cores ratio for constant total cores,
   * 1.0 for strategies that keep the executor count).
   *
   * Formula: initialExecutors, executor.instances and maxExecutors use
   * max(1, ceil(original_value × scale)), so the GPU cluster can start with and grow to at least
   * the source cores (matching the executor count of the cluster sizing). minExecutors uses
   * max(1, floor(original_value × scale)) so the idle footprint stays within the source. A source
   * value of 0 (e.g. minExecutors 0 to release all idle executors) is kept as 0.
   *
   * If the source or target executor cores are unknown, the source values are kept as is.
   *
   * If the target cluster enforces 'spark.executor.instances', it describes the size of the target
   * cluster (see targetClusterExecutors), so it caps maxExecutors (or sets it, if the source has
   * none) and is replaced by the starting executor count. An enforced or preserved minExecutors
   * or initialExecutors above the size of the target cluster raises the cap to it, since Spark
   * rejects a starting count above maxExecutors.
   *
   * Spark starts with max(minExecutors, initialExecutors, executor.instances) executors. The
   * starting count is computed from the source values (scaled as above, with minExecutors rounded
   * up so the application starts with at least the source cores), not from the executor count of
   * the recommended cluster shape, and initialExecutors and executor.instances are both set to it
   * (0 when none is set, Spark's default minExecutors).
   *
   * @param gpuExecCores Number of cores per executor for GPU runs
   */
  private def recommendDynamicAllocationConfigs(gpuExecCores: Int): Unit = {
    val isDynamicAllocationEnabled = getPropertyValue("spark.dynamicAllocation.enabled")
      .exists(_.trim.equalsIgnoreCase("true"))

    if (!isDynamicAllocationEnabled) {
      // If dynamic allocation is disabled, remove the recommendations for the
      // dynamic allocation properties
      removeRecommendation("spark.dynamicAllocation.initialExecutors")
      removeRecommendation("spark.dynamicAllocation.minExecutors")
      removeRecommendation("spark.dynamicAllocation.maxExecutors")
      return
    }

    // Get the original executor cores: prefer the source property, else the cores the
    // executors registered with in the event log (e.g. Databricks or standalone, where
    // spark.executor.cores is often unset). Skip scaling if neither is known.
    val sourceExecCores =
      getPropertyValueFromSource(SparkTaskSlotModel.Properties.ExecutorCores)
        .flatMap(v => scala.util.Try(v.trim.toInt).toOption)
        .filter(_ > 0)
        .orElse(platform.clusterInfoFromEventLog.map(_.coresPerExecutor).filter(_ > 0))
        .getOrElse(0)

    // Without both executor cores the counts cannot be scaled, so the source values are kept.
    // The starting executor count is still set below, so that it does not fall back to the
    // executor count of the recommended cluster shape.
    val canScale = sourceExecCores > 0 && gpuExecCores > 0

    // Scale factor to adjust executor counts, taken from the cluster sizing strategy so the
    // dynamic allocation settings follow the same rule as 'spark.executor.instances'.
    // Example (constant total cores): source=8 cores, target=16 cores → ratio=0.5
    // Example (constant GPU count): ratio=1.0 → executor counts are kept
    val adjustRatio = if (canScale) {
      selectedClusterSizingStrategy.executorCountScale(sourceExecCores, gpuExecCores)
    } else {
      1.0
    }

    // Helper function to get the adjusted value for a property
    // Formula: adjusted_value = max(1, round(original_value × adjustRatio)), where round is
    // ceil when 'roundUp' is set and floor otherwise. The epsilon keeps a product that is a whole
    // number up to floating point error (e.g. 2.0000000001) from rounding past it. A source value
    // of 0 is kept, e.g. minExecutors 0 releases all idle executors.
    def adjustedValue(property: String, roundUp: Boolean): Option[Int] = {
      if (ignoreRecommendation(property)) {
        None
      } else {
        val cpuValue = getPropertyValueFromSource(property).map(_.toInt)
        if (canScale) {
          cpuValue.map { v =>
            if (v <= 0) {
              math.max(0, v)
            } else {
              val scaled = v * adjustRatio
              val rounded = if (roundUp) math.ceil(scaled - 1e-9) else math.floor(scaled + 1e-9)
              math.max(1, rounded.toInt)
            }
          }
        } else {
          cpuValue
        }
      }
    }

    // Keep track of which properties were adjusted for comment generation
    val adjustedProperties = mutable.ListBuffer[String]()

    // Helper function to add to adjusted properties if the value is different
    // from the source value.
    def markAsAdjustedProperty(property: String, value: Int): Unit = {
      val sourceValue = getPropertyValueFromSource(property).map(_.toInt).filter(_ > 0)
      if (sourceValue.exists(_ != value)) {
        adjustedProperties += property
      }
    }

    // Spark starts with max(minExecutors, initialExecutors, executor.instances) executors.
    // Ref: https://spark.apache.org/docs/3.5.7/configuration.html#dynamic-allocation
    // Scale initialExecutors and executor.instances only when set in the source. Otherwise drop
    // them, including the executor.instances from the cluster sizing, so that the starting count
    // set by recommendStartingExecutorCount does not include the size of the recommended cluster.
    Seq("spark.dynamicAllocation.initialExecutors", "spark.executor.instances").foreach { prop =>
      if (!ignoreRecommendation(prop)) {
        adjustedValue(prop, roundUp = true) match {
          case Some(v) =>
            markAsAdjustedProperty(prop, v)
            // Use the String overload, since the numeric one skips a value of 0 and would keep
            // the executor.instances from the cluster sizing
            appendRecommendation(prop, v.toString)
          case None =>
            recommendations.remove(prop)
        }
      }
    }

    adjustedValue("spark.dynamicAllocation.minExecutors", roundUp = false).foreach { v =>
      markAsAdjustedProperty("spark.dynamicAllocation.minExecutors", v)
      // Use the String overload, since the numeric one skips a value of 0
      appendRecommendation("spark.dynamicAllocation.minExecutors", v.toString)
    }

    val maxExecutorsProp = "spark.dynamicAllocation.maxExecutors"
    adjustedValue(maxExecutorsProp, roundUp = true).foreach { v =>
      markAsAdjustedProperty(maxExecutorsProp, v)
      appendRecommendation(maxExecutorsProp, v)
    }

    // The size of the target cluster is the most executors dynamic allocation can get, so cap
    // maxExecutors to it, keeping a lower maxExecutors from the source (e.g. to share a cluster).
    // A protected (enforced or preserved) minExecutors or initialExecutors above the size of the
    // target cluster cannot be lowered and Spark starts with the largest of them, so the cap is
    // that starting count instead. Otherwise enforceDynamicAllocationInvariants would raise it
    // afterwards and the comment would report a ceiling the application does not have.
    targetClusterExecutors.filterNot(_ => ignoreRecommendation(maxExecutorsProp)).foreach {
      clusterSize =>
        val cap = (clusterSize +: protectedStartingCounts).max
        if (recommendedIntValue(maxExecutorsProp).forall(_ > cap)) {
          appendRecommendation(maxExecutorsProp, cap.toLong)
          appendComment(commentForMaxExecutorsFromTargetCluster(clusterSize, cap))
        }
    }

    // Enforce Spark's invariant: minExecutors <= initialExecutors <= maxExecutors.
    // This is needed because user-enforced values are not scaled, and rounding each value
    // separately can break the ordering.
    val unenforceable = enforceDynamicAllocationInvariants()
    // minExecutors is rounded down to keep the idle footprint within the source, but the
    // application should start with at least the source minExecutors cores, so the rounded-up
    // value is a candidate for the starting count. E.g. minExecutors 3 with a ratio of 0.5 is
    // recommended as 1, but the application starts with 2.
    recommendStartingExecutorCount(
      adjustedValue("spark.dynamicAllocation.minExecutors", roundUp = true))
    // Conflicts with excluded properties are checked against the final starting count, which
    // recommendStartingExecutorCount can raise above the values checked by the invariants.
    val blocked = (unenforceable ++ excludedDynamicAllocationConflicts()).distinct
    if (blocked.nonEmpty) {
      appendComment(commentForUnenforceableDynamicAllocationInvariant(blocked))
    }
    syncDynamicAllocationToRecommendedCluster()

    if (adjustedProperties.nonEmpty) {
      appendComment(commentForDynamicAllocationAdjustment(adjustedProperties.toList,
        sourceExecCores, gpuExecCores))
    }
  }

  /**
   * Under dynamic allocation, a positive enforced 'spark.executor.instances' describes the size of
   * the target cluster (e.g. workers x GPUs from a cluster ID) rather than an executor count to
   * start with, so it is used to cap maxExecutors and replaced by the starting executor count.
   * Keeping it would start the application at the full cluster size, since Spark starts with
   * max(minExecutors, initialExecutors, executor.instances).
   */
  private def targetClusterExecutors: Option[Int] = {
    platform.getUserEnforcedSparkProperty("spark.executor.instances")
      .flatMap(v => Try(v.trim.toInt).toOption)
      .filter(_ > 0)
  }

  private val daStartingCountProps = Seq(
    "spark.dynamicAllocation.minExecutors",
    "spark.dynamicAllocation.initialExecutors",
    "spark.executor.instances")

  /**
   * The recommended values of the starting count properties (minExecutors, initialExecutors,
   * executor.instances) that are enforced or preserved, so they cannot be lowered. An excluded
   * one is not emitted, so it has no recommended value and is not included. An enforced
   * executor.instances that is the size of the target cluster is replaced by the starting count
   * (see targetClusterExecutors), so it is not included either.
   */
  private def protectedStartingCounts: Seq[Int] =
    daStartingCountProps
      .filterNot(p => p == "spark.executor.instances" && targetClusterExecutors.isDefined)
      .filter(ignoreRecommendation).flatMap(recommendedIntValue)

  /**
   * The source value of a dynamic allocation property that is excluded from the
   * recommendations. It is not emitted, so its source value still applies to the application.
   */
  private def excludedSourceIntValue(prop: String): Option[Int] = {
    if (skippedRecommendations.contains(prop) && recommendedIntValue(prop).isEmpty) {
      getPropertyValueFromSource(prop).flatMap(v => Try(v.trim.toInt).toOption)
    } else {
      None
    }
  }

  /**
   * The maxExecutors that applies to the application: the recommended value, else the source
   * value of an excluded maxExecutors.
   */
  private def effectiveMaxExecutors: Option[Int] = {
    val maxProp = "spark.dynamicAllocation.maxExecutors"
    recommendedIntValue(maxProp).orElse(excludedSourceIntValue(maxProp))
  }

  /**
   * Conflicts between the recommended dynamic allocation counts and the source value of an
   * excluded one, which is not changed: an excluded minExecutors, initialExecutors or
   * executor.instances above the recommended maxExecutors, or an excluded maxExecutors below the
   * recommended starting count. Spark rejects these configurations, so they are reported.
   */
  private def excludedDynamicAllocationConflicts(): Seq[String] = {
    val maxProp = "spark.dynamicAllocation.maxExecutors"
    val aboveMax = recommendedIntValue(maxProp).toSeq.flatMap { max =>
      daStartingCountProps.flatMap { prop =>
        excludedSourceIntValue(prop).filter(_ > max).map(v => s"'$prop' ($v)")
      }
    }
    val belowStart = excludedSourceIntValue(maxProp).flatMap { excludedMax =>
      val recommendedStart = daStartingCountProps.flatMap(recommendedIntValue)
      if (recommendedStart.nonEmpty && recommendedStart.max > excludedMax) {
        Some(s"'$maxProp' ($excludedMax)")
      } else {
        None
      }
    }
    aboveMax ++ belowStart
  }

  /**
   * Sets initialExecutors and executor.instances to the number of executors Spark starts with
   * under dynamic allocation: max(minExecutors, initialExecutors, executor.instances), or 0 (the
   * default minExecutors) when none is set. Recommending them explicitly keeps callers that merge
   * the recommendations over the source configuration (e.g. a spark-submit with --num-executors)
   * from falling back to the source CPU executor count.
   *
   * A preserved executor.instances is left as is and counts at its value. An excluded one is not
   * emitted, so it does not count. An enforced one that describes the size of the target cluster
   * (see targetClusterExecutors) is not part of the starting count and is replaced by it.
   *
   * @param minExecutorsRoundedUp the scaled source minExecutors rounded up, an extra candidate for
   *                              the starting count, capped to maxExecutors (the recommended
   *                              value, else the source value of an excluded one)
   */
  private def recommendStartingExecutorCount(minExecutorsRoundedUp: Option[Int]): Unit = {
    val initialProp = "spark.dynamicAllocation.initialExecutors"
    val instancesProp = "spark.executor.instances"
    val clusterSize = targetClusterExecutors
    val instancesOpt = if (clusterSize.isDefined) None else recommendedIntValue(instancesProp)
    // An excluded maxExecutors still applies from the source, so it caps the candidate too.
    val maxOpt = effectiveMaxExecutors
    val minCandidate = minExecutorsRoundedUp.map(v => maxOpt.fold(v)(math.min(v, _)))
    val startingCount = (Seq("spark.dynamicAllocation.minExecutors", initialProp)
      .flatMap(recommendedIntValue) ++ instancesOpt ++ minCandidate :+ 0).max

    val setProperties = Seq(initialProp, instancesProp).filter { prop =>
      !ignoreRecommendation(prop) && !recommendedIntValue(prop).contains(startingCount)
    }
    // Use the String overload, since the numeric one skips a value of 0
    setProperties.foreach(appendRecommendation(_, startingCount.toString))
    if (setProperties.nonEmpty) {
      appendComment(commentForStartingExecutorCount(setProperties, startingCount))
    }

    // Replace the enforced size of the target cluster, which appendRecommendation does not change
    clusterSize.filterNot(_ == startingCount).foreach { size =>
      recommendations.get(instancesProp).foreach(_.setRecommendedValue(startingCount.toString))
      comments -= getEnforcedPropertyComment(instancesProp)
      appendComment(commentForEnforcedExecutorInstancesWithDynamicAllocation(size, startingCount))
    }
  }

  /**
   * Updates the dynamic allocation fields of the recommended cluster info with the tuned values,
   * so the cluster summary reports the GPU settings rather than the source CPU ones. Properties
   * without a recommendation (e.g. preserved or excluded) keep the source value. The initial
   * executors are reported as Spark computes them:
   * max(minExecutors, initialExecutors, executor.instances), using the recommended value of each
   * (an excluded one is not emitted, so it does not count).
   *
   * The executor count of the cluster is sized from the workload, so it can land above the
   * maxExecutors the application can reach. Since the extra executors would stay idle for the
   * whole run, the cluster is capped to maxExecutors. It is raised to the starting executor count
   * if the sizing left it smaller, and its worker node count recomputed with
   * [[Platform.workerNodeCountFor]], the same helper that sized it in the first place.
   *
   * An enforced 'spark.executor.instances' is the size of the user's own cluster (see
   * targetClusterExecutors), so the cluster is not resized in that case.
   */
  private def syncDynamicAllocationToRecommendedCluster(): Unit = {
    def tunedOrElse(property: String, sourceValue: String): String =
      recommendedIntValue(property).map(_.toString).getOrElse(sourceValue)

    val effectiveInitial = Seq(
      "spark.dynamicAllocation.minExecutors",
      "spark.dynamicAllocation.initialExecutors",
      "spark.executor.instances").flatMap(recommendedIntValue)
    // maxExecutors may sit below the size of the user's own cluster on purpose, e.g. to share the
    // cluster with other applications. Only a cluster size we derived ourselves is capped.
    val isTargetClusterSize = targetClusterExecutors.isDefined
    val maxExecutorsCap = if (isTargetClusterSize) {
      None
    } else {
      recommendedIntValue("spark.dynamicAllocation.maxExecutors").filter(_ > 0)
    }
    platform.recommendedClusterInfo = platform.recommendedClusterInfo.map { info =>
      val cappedExecutors =
        maxExecutorsCap.fold(info.numExecutors)(math.min(info.numExecutors, _))
      // The cluster must also hold the executors the application starts with. Like the cap, this
      // only applies to a cluster size we derived ourselves.
      val numExecutors = if (isTargetClusterSize || effectiveInitial.isEmpty) {
        cappedExecutors
      } else {
        math.max(cappedExecutors, effectiveInitial.max)
      }
      val numWorkerNodes = platform.workerNodeCountFor(numExecutors, info.numGpusPerNode)
      if (numExecutors < info.numExecutors) {
        appendComment(commentForClusterSizedToMaxExecutors(info.numExecutors, numExecutors))
      } else if (numExecutors > info.numExecutors) {
        appendComment(commentForClusterSizedToStartingExecutors(info.numExecutors, numExecutors))
      }
      info.copy(
        numExecutors = numExecutors,
        numWorkerNodes = numWorkerNodes,
        dynamicAllocationMaxExecutors = tunedOrElse(
          "spark.dynamicAllocation.maxExecutors", info.dynamicAllocationMaxExecutors),
        dynamicAllocationMinExecutors = tunedOrElse(
          "spark.dynamicAllocation.minExecutors", info.dynamicAllocationMinExecutors),
        dynamicAllocationInitialExecutors = if (effectiveInitial.nonEmpty) {
          effectiveInitial.max.toString
        } else {
          info.dynamicAllocationInitialExecutors
        })
    }
  }

  /**
   * Enforces Spark's dynamic allocation invariant:
   *   minExecutors <= initialExecutors <= maxExecutors
   *
   * The same bounds are applied to executor.instances, since Spark uses it as a lower bound for
   * the initial number of executors. Only recommended values are checked and properties that are
   * not recommended are left unset.
   *
   * A property that is enforced, preserved or excluded cannot be changed, so a violation that
   * involves only such properties (e.g. a preserved maxExecutors below an enforced minExecutors)
   * cannot be fixed. Those are returned, to be reported as a comment together with conflicts
   * with excluded properties (see [[excludedDynamicAllocationConflicts]]) instead of being dropped
   * silently, since Spark rejects the resulting configuration.
   *
   * @return the properties of the violations that could not be fixed, with their values
   */
  private def enforceDynamicAllocationInvariants(): List[String] = {
    def getRecValue(prop: String): Option[Int] = {
      recommendations.get(prop).flatMap(_.tunedValue).map(_.toInt)
    }

    val adjusted = mutable.ListBuffer[String]()
    // Violations left unfixed because the property cannot be changed.
    val blocked = mutable.ListBuffer[String]()

    // Skip ignored properties, mirroring appendRecommendation. Such a property cannot be lowered
    // or raised, so the violation that triggered the adjustment is still there afterwards and is
    // reported rather than dropped.
    def adjust(prop: String, from: Int, to: Int): Unit = {
      if (ignoreRecommendation(prop)) {
        blocked += s"'$prop' ($from)"
      } else {
        appendRecommendation(prop, to.toLong)
        adjusted += s"'$prop' adjusted from $from to $to"
      }
    }

    // Spark rejects minExecutors > maxExecutors and, on YARN and Kubernetes, a starting count of
    // max(minExecutors, initialExecutors, executor.instances) above maxExecutors. An enforced or
    // preserved value cannot be lowered, so raise maxExecutors to it instead (e.g. when
    // maxExecutors is a scaled value). An excluded value is not emitted, so it has no
    // recommended value and is not protected.
    val maxProp = "spark.dynamicAllocation.maxExecutors"
    (protectedStartingCounts.reduceOption(_ max _), getRecValue(maxProp)) match {
      case (Some(protectedValue), Some(max)) if protectedValue > max =>
        adjust(maxProp, max, protectedValue)
      case _ =>
    }

    val maxOpt = getRecValue(maxProp)

    // Cap minExecutors to maxExecutors
    (getRecValue("spark.dynamicAllocation.minExecutors"), maxOpt) match {
      case (Some(min), Some(max)) if min > max =>
        adjust("spark.dynamicAllocation.minExecutors", min, max)
      case _ =>
    }

    // Keep initialExecutors and executor.instances within [minExecutors, maxExecutors]. A missing
    // minExecutors uses Spark's default of 0, so it does not block the cap to maxExecutors.
    // Only a changeable value is raised to minExecutors (see below).
    val minOpt = getRecValue("spark.dynamicAllocation.minExecutors")
    // An enforced executor.instances that is the size of the target cluster is replaced by the
    // starting count (see targetClusterExecutors), so it is not checked against the bounds.
    val boundedProps = Seq("spark.dynamicAllocation.initialExecutors") ++
      Seq("spark.executor.instances").filter(_ => targetClusterExecutors.isEmpty)
    boundedProps.foreach { prop =>
      getRecValue(prop).foreach { value =>
        // Spark does not reject a starting value below minExecutors, it starts with the largest of
        // them. So the lower bound only applies to a value that can be changed, and an enforced or
        // preserved one is not reported as a violation.
        val lowerBound = if (ignoreRecommendation(prop)) 0 else minOpt.getOrElse(0)
        val bounded = math.max(lowerBound, math.min(maxOpt.getOrElse(value), value))
        if (bounded != value) {
          adjust(prop, value, bounded)
        }
      }
    }

    if (adjusted.nonEmpty) {
      val comment =
        s"""
           |Adjusted dynamic allocation properties to enforce
           |minExecutors <= initialExecutors <= maxExecutors:
           |${adjusted.mkString("; ")}.
           |""".stripMargin.trim.replaceAll("\n", "\n  ")
      appendComment(comment)
    }
    blocked.toList
  }

  def calculateClusterLevelRecommendations(): Unit = {
    enablePySparkMemoryReservationConfig()
    pySparkMemoryAdjustment.filter(adjustment =>
      adjustment.needsTelemetryRetry && pySparkMemoryTuningPolicy.recommendTelemetryConfigs)
      .foreach(_ => recommendPySparkTelemetrySettings())
    pySparkMemoryAdjustment.flatMap(_.guidance).foreach(appendComment)

    // only if we were able to figure out a node type to recommend do we make
    // specific recommendations
    if (platform.recommendedClusterInfo.isDefined) {
      // Set to low value for the cuDF plugin as task parallelism will be honoured
      // by `spark.executor.cores`.
      recommendExecutorResourceGpuProps()
      appendRecommendation(SparkTaskSlotModel.Properties.TaskGpuAmount,
        configProvider.getEntry("TASK_GPU_RESOURCE_AMT").getDefault.toDouble)
      val concGpuTasksKey = GpuBatchAndConcurrencyKeys.ConcurrentGpuTasks
      // Target cluster `enforced` and `preserve` overrides take precedence; only drop the
      // recommendation when neither is set and the plugin already auto-tunes it.
      if (!platform.isPropertyUserOverridden(concGpuTasksKey)) {
        getAutoTunedConcurrentGpuTasksPluginVersion match {
          case Some(pluginVersion) =>
            recommendConcurrentGpuTasksFromFootprint(pluginVersion)
          case None =>
            appendRecommendation(concGpuTasksKey, calculateLegacyConcurrentGpuTasks())
        }
      } else {
        appendRecommendation(concGpuTasksKey, calculateLegacyConcurrentGpuTasks())
      }
      val execCores = platform.recommendedClusterInfo.map(_.coresPerExecutor).getOrElse(1)
      val availableMemPerExec =
        platform.recommendedWorkerNode.map(_.getMemoryPerExec).getOrElse(0.0)
      if (availableMemPerExec > 0.0) {
        val availableMemPerExecExpr = () => availableMemPerExec
        val executorHeapInMB = calcInitialExecutorHeapInMB(availableMemPerExecExpr, execCores)
        val executorHeapExpr = () => executorHeapInMB
        calcOverallMemory(executorHeapExpr, execCores, availableMemPerExecExpr) match {
          case Right((recomMemorySettings: MemorySettings, rebalanceComment)) =>
            // Sufficient memory available, proceed with recommendations
            rebalanceComment.foreach(appendComment)
            appendRecommendationForMemoryMB("spark.rapids.memory.pinnedPool.size",
              s"${recomMemorySettings.pinnedMem.get}")
            // scalastyle:off line.size.limit
            // For YARN and Kubernetes, we need to set the executor memory overhead
            // Ref: https://spark.apache.org/docs/latest/configuration.html#:~:text=This%20option%20is%20currently%20supported%20on%20YARN%20and%20Kubernetes.
            // scalastyle:on line.size.limit
            if (sparkMaster.contains(Yarn) || sparkMaster.contains(Kubernetes)) {
              if (recomMemorySettings.pySparkMem.isDefined &&
                  pySparkMemoryTuningPolicy.rebalanceSource ==
                    PySparkMemoryRebalanceSource.Overhead) {
                appendCoordinatedPySparkMemoryRecommendation("spark.executor.memoryOverhead",
                  recomMemorySettings.executorMemOverhead.get)
              } else {
                appendRecommendationForMemoryMB("spark.executor.memoryOverhead",
                  s"${recomMemorySettings.executorMemOverhead.get}")
              }
            }
            if (recomMemorySettings.pySparkMem.isDefined &&
                pySparkMemoryTuningPolicy.rebalanceSource == PySparkMemoryRebalanceSource.Heap) {
              appendCoordinatedPySparkMemoryRecommendation("spark.executor.memory",
                recomMemorySettings.executorHeap.get)
            } else {
              appendRecommendationForMemoryMB("spark.executor.memory",
                s"${recomMemorySettings.executorHeap.get}")
            }
            recomMemorySettings.pySparkMem.foreach { pySparkMemMB =>
              appendCoordinatedPySparkMemoryRecommendation(
                PySparkMemoryTuningPolicy.PYSPARK_MEMORY_KEY, pySparkMemMB)
            }

            // Add off-heap memory recommendation based on hybrid scan detection
            val offHeapSizeMB = recomMemorySettings.sparkOffHeapMem.getOrElse(0L)
            if (offHeapSizeMB > 0) {
              appendRecommendationForMemoryMB("spark.memory.offHeap.size", s"$offHeapSizeMB")
              // Enable off-heap memory if we're recommending a size
              appendRecommendation("spark.memory.offHeap.enabled", "true")

              // Calculate host off-heap limit size for onPrem platform only when
              // offHeapLimit is enabled
              if (useHostOffHeapLimitSizing) {
                val hostOffHeapLimitSizeMB = recomMemorySettings.executorMemOverhead.get +
                  offHeapSizeMB - nonExecutorMemory
                if (hostOffHeapLimitSizeMB > 0) {
                  appendRecommendationForMemoryMB("spark.rapids.memory.host.offHeapLimit.size",
                    s"$hostOffHeapLimitSizeMB")
                }
              }
            }
          case Left(notEnoughMemComment) =>
            // Not enough memory available, add warning comments
            appendComment(notEnoughMemComment)
            // Helper function to append not enough memory comment for a specific key
            def appendCommentForNotEnoughMem(key: String): Unit = {
              appendComment(key, notEnoughMemCommentForKey(key), prependKey = false)
              // Mark the recommendation as unresolved since AutoTuner could not recommend a value
              markAsUnresolved(key)
            }
            appendCommentForNotEnoughMem("spark.rapids.memory.pinnedPool.size")
            if (sparkMaster.contains(Yarn) || sparkMaster.contains(Kubernetes)) {
              appendCommentForNotEnoughMem("spark.executor.memoryOverhead")
            }
            appendCommentForNotEnoughMem("spark.executor.memory")
            // Add off-heap sizing comments only when that sizing path is active.
            if (useHostOffHeapLimitSizing) {
              appendCommentForNotEnoughMem("spark.memory.offHeap.size")
              appendCommentForNotEnoughMem("spark.rapids.memory.host.offHeapLimit.size")
            }
        }
      } else {
        logInfo("Available memory per exec is not specified")
        addMissingMemoryComments()
      }
      configureShuffleReaderWriterNumThreads(execCores)
      configureMultiThreadedReaders(execCores)
      recommendDynamicAllocationConfigs(execCores)
      // TODO: Should we recommend AQE even if cluster properties are not enabled?
      recommendAQEProperties()
    } else {
      addDefaultComments()
    }
    appendRecommendation(GpuBatchAndConcurrencyKeys.BatchSizeBytes,
      configProvider.getEntry("BATCH_SIZE_BYTES").getDefault)
    appendRecommendation("spark.locality.wait",
      configProvider.getEntry("LOCALITY_WAIT").getDefault)
    recommendPySparkMemoryReservationConfig()
  }

  def calculateJobLevelRecommendations(): Unit = {
    // TODO - do we do anything with 200 shuffle partitions or maybe if its close
    // set the Spark config  spark.shuffle.sort.bypassMergeThreshold
    if (platform.getUserEnforcedSparkProperty("spark.shuffle.manager").isEmpty) {
      // Process shuffle manager only if not user-enforced
      getShuffleManagerClassName match {
        case Right(smClassName) => appendRecommendation("spark.shuffle.manager", smClassName)
        case Left(comment) => appendComment("spark.shuffle.manager", comment, prependKey = false)
      }
    }
    appendComment(classPathComments("rapids.shuffle.jars"))
    recommendFileCache()
    recommendMaxPartitionBytes()
    // Recommend shuffle partitions here.
    // Note that this may get overridden if AQE is enabled.
    recommendShufflePartitions()
    recommendCacheSerializer()
    recommendKryoSerializerSetting()
    recommendGCProperty()
    if (platform.requirePathRecommendations) {
      recommendClassPathEntries()
    }
    recommendSystemProperties()
  }

  private def recommendCacheSerializer(): Unit = {
    val propertyKey = AutoTuner.CACHE_SERIALIZER_PROPERTY
    if (appInfoProvider.hasSqlCacheEvidence && !skippedRecommendations.contains(propertyKey)) {
      val gpuCacheScanDisabled = getPropertyValue(AutoTuner.IN_MEMORY_TABLE_SCAN_PROPERTY)
        .exists(_.trim.equalsIgnoreCase("false"))
      if (gpuCacheScanDisabled) {
        appendComment(propertyKey,
          s"is not recommended because '${AutoTuner.IN_MEMORY_TABLE_SCAN_PROPERTY}' is disabled, " +
            "so GPU cache scans remain disabled.")
      } else {
        AutoTuner.getCacheSerializerDefinition(finalTuningTable).foreach { tuningDefinition =>
          val recommendedSerializer = configProvider
            .getEntry(AutoTuner.CACHE_SERIALIZER_CONFIG).getDefault
          val sparkDefault = tuningDefinition.getDefaultSpark

          getPropertyValue(propertyKey) match {
            case Some(current) if current == recommendedSerializer => ()
            case Some(current) if platform.isPropertyUserOverridden(propertyKey) =>
              appendComment(propertyKey,
                s"is fixed by target cluster configuration to '$current'; preserving it. " +
                  s"'$recommendedSerializer' is required for GPU InMemoryTableScan.")
            case Some(current) if current != sparkDefault =>
              // Preserve explicit custom serializers and surface the compatibility requirement.
              appendComment(propertyKey,
                s"uses custom cache serializer '$current'; preserving it. " +
                  s"'$recommendedSerializer' is required for GPU InMemoryTableScan.")
            case _ =>
              appendRecommendation(propertyKey, recommendedSerializer)
          }

          if (appInfoProvider.getSparkVersion.exists(AutoTuner.hasAqeCacheScanFallback)) {
            appendComment(propertyKey,
              "remains compatible, but Spark 3.5.0 and 3.5.1 disable GPU InMemoryTableScan " +
                "under AQE, so cached scans may remain on the CPU.")
          }
        }
      }
    }
  }

  // if the user set the serializer to use Kryo, make sure we recommend using the GPU version
  // of it.
  def recommendKryoSerializerSetting(): Unit = {
    getPropertyValue("spark.serializer")
      .filter(_.contains("org.apache.spark.serializer.KryoSerializer")).foreach { _ =>
      // Recommend adding the GPU Kryo registrator if not already present
      recommendClassNameProperty("spark.kryo.registrator",
        autoTunerHelper.gpuKryoRegistratorClassName)
      // set the kryo serializer buffer size to prevent OOMs
      val desiredBufferMaxMB =
        configProvider.getEntry("KRYO_SERIALIZER_BUFFER").getMaxAsMemory(ByteUnit.MiB)
      val currentBufferMaxMB = getPropertyValue("spark.kryoserializer.buffer.max")
        .map(StringUtils.convertToMB(_, Some(ByteUnit.MiB)))
        .getOrElse(0L)
      if (currentBufferMaxMB < desiredBufferMaxMB) {
        appendRecommendationForMemoryMB("spark.kryoserializer.buffer.max", s"$desiredBufferMaxMB")
      }
    }
  }

  /**
   * Resolves the RapidsShuffleManager class name based on the Spark version, or the runtime of
   * a Databricks app (see Platform.getShuffleManagerLookupVersion).
   * If a valid class name is not found, an error message is returned.
   *
   * Example:
   * sparkVersion: "3.2.0-amzn-1"
   * return: Right("com.nvidia.spark.rapids.spark320.RapidsShuffleManager")
   *
   * sparkVersion: "3.1.2"
   * return: Left("Cannot recommend RAPIDS Shuffle Manager for unsupported '3.1.2' version.")
   *
   * @return Either an error message (Left) or the RapidsShuffleManager class name (Right)
   */
  def getShuffleManagerClassName: Either[String, String] = {
    platform.getShuffleManagerLookupVersion(appInfoProvider) match {
      case Some(sparkVersion) =>
        platform.getShuffleManagerVersion(sparkVersion) match {
          case Some(smVersion) =>
            Right(autoTunerHelper.buildShuffleManagerClassName(smVersion))
          case None if isDatabricksAppOnOtherPlatform =>
            // The lookup version is the app's Databricks runtime, which only a Databricks
            // platform maps to a shim
            Left(shuffleManagerCommentForDatabricksRuntime(sparkVersion, platform))
          case None =>
            Left(shuffleManagerCommentForUnsupportedVersion(
              sparkVersion, platform))
        }
      case None =>
        Left(shuffleManagerCommentForMissingVersion)
    }
  }

  /** Whether the event log records a Databricks runtime but the platform isn't Databricks. */
  private def isDatabricksAppOnOtherPlatform: Boolean = {
    appInfoProvider.getProperty(DBVersionExtractor.DB_SPARK_VERSION_KEY).isDefined &&
      !platform.isInstanceOf[DatabricksPlatform]
  }

  private def recommendGCProperty(): Unit = {
    val jvmGCFraction = appInfoProvider.getJvmGCFractions
    if (jvmGCFraction.nonEmpty) { // avoid zero division
      if ((jvmGCFraction.sum / jvmGCFraction.size) >
        configProvider.getEntry("JVM_GCTIME_FRACTION").getMax.toDouble) {
        // TODO - or other cores/memory ratio
        appendComment("Average JVM GC time is very high. " +
          "Other Garbage Collectors can be used for better performance.")
      }
    }
  }

  protected def recommendAQEProperties(): Unit = {
    // Spark configuration (AQE is enabled by default)
    val aqeEnabled = getPropertyValue("spark.sql.adaptive.enabled")
      .getOrElse("true").toLowerCase
    if (aqeEnabled == "false") {
      // TODO: Should we recommend enabling AQE if not set?
      appendComment(commentsForMissingProps("spark.sql.adaptive.enabled"))
    }
    appInfoProvider.getSparkVersion match {
      case Some(version) =>
        if (ToolUtils.isSpark320OrLater(version)) {
          // AQE configs changed in 3.2.0
          if (getPropertyValue("spark.sql.adaptive.coalescePartitions.minPartitionSize").isEmpty) {
            appendRecommendation("spark.sql.adaptive.coalescePartitions.minPartitionSize",
              configProvider.getEntry("AQE_MIN_PARTITION_SIZE").getDefault)
          }
        } else {
          if (getPropertyValue("spark.sql.adaptive.coalescePartitions.minPartitionNum").isEmpty) {
            // TODO: Should this be based on the recommended
            //  cluster instead of the cluster info from the event log
            // The ideal setting is same as the parallelism of the cluster
            platform.clusterInfoFromEventLog match {
              case Some(clusterInfo) =>
                // Use cluster info from event log to calculate total parallelism
                val total = clusterInfo.numExecutors * clusterInfo.coresPerExecutor
                appendRecommendation("spark.sql.adaptive.coalescePartitions.minPartitionNum",
                  total.toString)
              case None =>
            }
          }
        }
      case None =>
    }

    val aqeInputSizeThresholdBytes = configProvider.getEntry("AQE_INPUT_SIZE_THRESHOLD")
      .getDefaultAsMemory(ByteUnit.BYTE)
    val advisoryPartitionSizeProperty =
      getPropertyValue("spark.sql.adaptive.advisoryPartitionSizeInBytes")
    if (appInfoProvider.getMeanInput < aqeInputSizeThresholdBytes) {
      if (advisoryPartitionSizeProperty.isEmpty) {
        // get the default advisory partition size from the tuning config
        appendRecommendation("spark.sql.adaptive.advisoryPartitionSizeInBytes",
          configProvider.getEntry("AQE_ADVISORY_PARTITION_SIZE").getDefault)
      }
    }
    var recInitialPartitionNum = 0
    val aqeShuffleReadBytesThresholdBytes = configProvider.getEntry("AQE_SHUFFLE_READ_THRESHOLD")
      .getDefaultAsMemory(ByteUnit.BYTE)
    if (appInfoProvider.getMeanInput > aqeInputSizeThresholdBytes &&
      appInfoProvider.getMeanShuffleRead > aqeShuffleReadBytesThresholdBytes) {
      // AQE Recommendations for large input and large shuffle reads
      platform.recommendedGpuDevice.getAdvisoryPartitionSizeInBytes.foreach { size =>
        appendRecommendation("spark.sql.adaptive.advisoryPartitionSizeInBytes", size)
      }
      if (shufflePartitionValue <=
            configProvider.getEntry("AQE_MIN_INITIAL_PARTITION_NUM").getDefault.toInt) {
        recInitialPartitionNum = platform.recommendedGpuDevice.getInitialPartitionNum.getOrElse(0)
      }
      appendRecommendation("spark.sql.adaptive.coalescePartitions.parallelismFirst",
        configProvider.getEntry("AQE_COALESCE_PARALLELISM_FIRST").getDefault)
    }

    // Update the recommended shuffle partitions (both AQE initial partition number
    // and shuffle partitions) based on the AQE recommendations and ColumnarExchange data size
    val isSkipped = applyToAllPartitionProperties[Boolean](skippedRecommendations.contains(_))
      .exists(identity)
    if (!isSkipped) {
      var finalPartitionValue = Math.max(shufflePartitionValue, recInitialPartitionNum)
      // Adjust based on ColumnarExchange data size if available
      aqePartitionProperty.foreach { initialPartitionNumKey =>
        appInfoProvider.getMaxColumnarExchangeDataSizeBytes match {
          case Some(maxDataSize) =>
            // Use the same prospective target and runtime byte grammar as batch compatibility.
            val gpuBatchSize = resolveTargetBatch.emitted
              .flatMap(batch => RuntimeConfigParser.parsePositiveBytes(batch.rawValue))
              .map(_.bytes)
            gpuBatchSize.foreach { validGpuBatchSize =>
              // Calculate ratio of ColumnarExchange data to GPU batch size.
              // Only increase finalPartitionValue since ColumnarExchange is GPU-only
              // and doesn't capture CPU shuffle data.
              val columnarExchangeRatio =
                (maxDataSize.toDouble / validGpuBatchSize).ceil.toInt
              if (columnarExchangeRatio > finalPartitionValue) {
                recordShufflePartitionUpwardReason(
                  s"the GPU ColumnarExchange batch-size bound raised partitions to " +
                    s"$columnarExchangeRatio")
                appendComment(s"'$initialPartitionNumKey' adjusted from " +
                  s"$finalPartitionValue to $columnarExchangeRatio based on " +
                  s"ColumnarExchange data size (${maxDataSize} bytes) and " +
                  s"GPU batch size (${validGpuBatchSize} bytes)")
                finalPartitionValue = columnarExchangeRatio
              }
            }
          case None =>
            // No ColumnarExchange data size metrics found, use original logic
        }
      }
      aqePartitionProperty.foreach(appendRecommendation(_, finalPartitionValue))
      appendRecommendation("spark.sql.shuffle.partitions", finalPartitionValue)
    }

    // Handle Databricks-specific AQE auto shuffle
    if (platform.isInstanceOf[DatabricksPlatform]) {
      val aqeAutoShuffle = getPropertyValue("spark.databricks.adaptive.autoOptimizeShuffle.enabled")
      if (aqeAutoShuffle.isDefined) {
        // If the user has enabled AQE auto shuffle, override with the default
        // recommendation for that property.
        appendRecommendation("spark.databricks.adaptive.autoOptimizeShuffle.enabled",
          configProvider.getEntry("DATABRICKS_AUTO_OPTIMIZE_SHUFFLE_ENABLED").getDefault)
      }
    }

    // TODO - can we set spark.sql.autoBroadcastJoinThreshold ???
    val autoBroadcastJoinKey = "spark.sql.adaptive.autoBroadcastJoinThreshold"
    val autoBroadcastJoinThresholdPropertyMB =
      getPropertyValue(autoBroadcastJoinKey).map(StringUtils.convertToMB(_, Some(ByteUnit.BYTE)))
    val autoBroadcastJoinThresholdDefaultMB =
      configProvider.getEntry("AQE_AUTO_BROADCAST_JOIN_THRESHOLD").getDefaultAsMemory(ByteUnit.MiB)
    // If the property is not set, append a missing comment and mark it
    // as unresolved so the user knows to look at it.
    if (autoBroadcastJoinThresholdPropertyMB.isEmpty) {
      appendMissingComment(autoBroadcastJoinKey)
      markAsUnresolved(autoBroadcastJoinKey)
    } else if (autoBroadcastJoinThresholdPropertyMB.get > autoBroadcastJoinThresholdDefaultMB) {
      appendComment(s"Setting '$autoBroadcastJoinKey' > ${autoBroadcastJoinThresholdDefaultMB}m" +
        s" could lead to performance\n" +
        "  regression. Should be set to a lower number.")
    }
  }

  /**
   * Checks the system properties and give feedback to the user.
   * For example file.encoding=UTF-8 is required for some ops like GpuRegEX.
   */
  private def recommendSystemProperties(): Unit = {
    appInfoProvider.getSystemProperty("file.encoding").collect {
      case encoding if !ToolUtils.isFileEncodingRecommended(encoding) =>
        appendComment(s"file.encoding should be [${ToolUtils.SUPPORTED_ENCODINGS.mkString}]" +
            " because GPU only supports the charset when using some expressions.")
    }
  }

  /**
   * Check the class path entries with the following rules:
   * 1- If ".*rapids-4-spark.*jar" is missing then add a comment that the latest jar should be
   *    included in the classpath unless it is part of the spark
   * 2- If there are more than 1 entry for ".*rapids-4-spark.*jar", then add a comment that
   *    there should be only 1 jar in the class path.
   * 3- If there are cudf jars, ignore that for now.
   * 4- If the plugin jar's release month is at least two months old, recommend checking the
   *    latest release.
   */
  private def recommendClassPathEntries(): Unit = {
    val missingRapidsJarsEntry = classPathComments("rapids.jars.missing")
    val multipleRapidsJarsEntry = classPathComments("rapids.jars.multiple")
    val outdatedRapidsJarsEntry = classPathComments("rapids.jars.outdated")

    appInfoProvider.getRapidsJars match {
      case Seq() =>
        // No rapids jars
        appendComment(missingRapidsJarsEntry)
      case s: Seq[String] =>
        s.flatMap(e =>
          autoTunerHelper.pluginJarRegEx.findAllMatchIn(e).map(_.group(1))) match {
            case Seq() => appendComment(missingRapidsJarsEntry)
            case v: Seq[String] if v.length > 1 =>
              val comment = s"$multipleRapidsJarsEntry [${v.mkString(", ")}]"
              appendComment(comment)
            case Seq(jarVer) if autoTunerHelper.isPluginJarProbablyOutdated(jarVer) =>
              appendComment(outdatedRapidsJarsEntry)
            case Seq(_) => () // One recent plugin JAR needs no classpath recommendation.
        }
    }
  }

  /**
   * Calculate max partition bytes using a max input size from a trustworthy file scan stage and
   * the existing setting for maxPartitionBytes. Note that this won't apply the same on iceberg.
   * Eg,
   * TASK_INPUT_SIZE_THRESHOLD = {min: 128m, max: 256m}
   * (1) Input:  currentMaxPartitionBytes = 512m
   *             actualTaskInputSizeMB = 12m (below min threshold -> increase maxPartitionBytes)
   *     Output: recommendedMaxPartitionBytes = 512m * (128m/12m) = 4g (hit max value)
   * (2) Input:  currentMaxPartitionBytes = 2g
   *             actualTaskInputSizeMB = 512m (above max threshold -> decrease maxPartitionBytes)
   *     Output: recommendedMaxPartitionBytes = 2g / (512m/128m) = 512m
   */
  protected def calculateMaxPartitionBytesInMB(currentMaxPartitionBytes: String): Option[Long] = {
    appInfoProvider.getMaxFileScanInput.flatMap { maxFileScanInput =>
      val actualTaskInputSizeMB = maxFileScanInput / 1024 / 1024
      val currentMaxPartitionBytesMB = StringUtils.convertToMB(
        currentMaxPartitionBytes, Some(ByteUnit.BYTE))
      // Get the min and max thresholds for the task input size
      val taskInputSizeThreshold = configProvider.getEntry("TASK_INPUT_SIZE_THRESHOLD")
      val minTaskInputSizeThresholdMB = taskInputSizeThreshold.getMinAsMemory(ByteUnit.MiB)
      val maxTaskInputSizeThresholdMB = taskInputSizeThreshold.getMaxAsMemory(ByteUnit.MiB)
      // Get the upper bound for the max partition bytes
      val maxAllowedPartitionBytesMB =
        configProvider.getEntry("MAX_PARTITION_BYTES").getMaxAsMemory(ByteUnit.MiB)

      if (actualTaskInputSizeMB == 0.0) {
        Some(currentMaxPartitionBytesMB)
      } else if (actualTaskInputSizeMB > 0 &&
          actualTaskInputSizeMB < minTaskInputSizeThresholdMB) {
        // If task input too small (< min threshold): increase partition size to get bigger tasks
        val recommendedMaxPartitionBytesMB = Math.min(
          currentMaxPartitionBytesMB * (minTaskInputSizeThresholdMB / actualTaskInputSizeMB),
          maxAllowedPartitionBytesMB)
        Some(recommendedMaxPartitionBytesMB.toLong)
      } else if (actualTaskInputSizeMB > maxTaskInputSizeThresholdMB) {
        // If task input too large (> max threshold): decrease partition size to get smaller tasks
        val recommendedMaxPartitionBytesMB = Math.min(
          currentMaxPartitionBytesMB / (actualTaskInputSizeMB / maxTaskInputSizeThresholdMB),
          maxAllowedPartitionBytesMB)
        Some(recommendedMaxPartitionBytesMB.toLong)
      } else {
        // If task input within range: no adjustment needed
        None
      }
    }
  }

  /**
   * Recommendation for 'spark.rapids.file.cache' based on read characteristics of job.
   */
  private def recommendFileCache(): Unit = {
    if (appInfoProvider.getDistinctLocationPct <
        configProvider.getEntry("DISTINCT_READ_THRESHOLD").getDefault.toDouble &&
      appInfoProvider.getRedundantReadSize >
        configProvider.getEntry("READ_SIZE_THRESHOLD").getDefaultAsMemory(ByteUnit.BYTE)) {
      appendRecommendation("spark.rapids.filecache.enabled",
        configProvider.getEntry("FILE_CACHE_ENABLED").getDefault)
      appendComment("Enable file cache only if Spark local disks bandwidth is > 1 GB/s" +
        " and you have sufficient disk space available to fit both cache and normal Spark" +
        " temporary data.")
    }
  }

  /**
   * Recommendation for 'spark.sql.files.maxPartitionBytes' based on input size for each task.
   * Note that the logic can be disabled by adding the property to "limitedLogicRecommendations"
   * which is one of the arguments of [[getRecommendedProperties]].
   */
  private def recommendMaxPartitionBytes(): Unit = {
    val maxPartitionProp =
      getPropertyValue("spark.sql.files.maxPartitionBytes")
        .getOrElse(configProvider.getEntry("MAX_PARTITION_BYTES").getDefault)
    val recommended =
      if (isCalculationEnabled("spark.sql.files.maxPartitionBytes")) {
        calculateMaxPartitionBytesInMB(maxPartitionProp).map(_.toString).orNull
      } else {
        s"${StringUtils.convertToMB(maxPartitionProp, Some(ByteUnit.BYTE))}"
      }
    appendRecommendationForMemoryMB("spark.sql.files.maxPartitionBytes", recommended)
  }

  /**
   * Internal method to recommend 'spark.sql.shuffle.partitions' based on spills and skew.
   * This method can be overridden by Profiling/Qualification AutoTuners to provide custom logic.
   */
  protected def recommendShufflePartitionsInternal(): Int = {
    var inputShufflePartitions = shufflePartitionValue
    val shuffleStagesWithPosSpilling = appInfoProvider.getShuffleStagesWithPosSpilling
    if (shuffleStagesWithPosSpilling.nonEmpty) {
      val shuffleSkewStages = appInfoProvider.getShuffleSkewStages
      if (shuffleSkewStages.exists(id => shuffleStagesWithPosSpilling.contains(id))) {
        appendComment(
          "Shuffle skew exists (when task's Shuffle Read Size > 3 * Avg Stage-level size) in\n" +
            s"  stages with spilling. Increasing shuffle partitions is not recommended in this\n" +
            s"  case since keys will still hash to the same task.")
      } else {
        inputShufflePartitions *=
          configProvider.getEntry("SHUFFLE_PARTITION_MULTIPLIER").getDefault.toInt
        // Could be memory instead of partitions
        recordShufflePartitionUpwardReason("spilling was detected in shuffle stages")
        appendComment(shufflePartitionsCommentForSpilling)
      }
    }
    inputShufflePartitions
  }

  /**
   * Coordinates recommendations for partition-related properties to ensure
   * they are properly aligned.
   *
   * This method determines the appropriate partition property to set based on:
   * - AQE initial partition requirements
   * - Shuffle spills and skew requirements
   * - Whether AQE coalescing is enabled
   *
   * Uses a unified approach to determine which property should be set rather than
   * setting multiple conflicting properties.
   */
  private def recommendShufflePartitions(): Unit = {
    val isSkipped = applyToAllPartitionProperties[Boolean](skippedRecommendations.contains(_))
      .exists(identity)
    if (!isSkipped) {
      // Apply shuffle-specific logic (spills, skew) if calculation is enabled
      // on all partition properties (i.e. spark.sql.shuffle.partitions and AQE initial partition)
      val isCalcEnabled = applyToAllPartitionProperties[Boolean](isCalculationEnabled(_))
        .forall(identity)
      val recommendedShufflePartitions = if (isCalcEnabled) {
        recommendShufflePartitionsInternal()
      } else {
        shufflePartitionValue
      }
      appendRecommendation("spark.sql.shuffle.partitions", recommendedShufflePartitions)
    }
  }

  /**
   * Final downward-only shuffle-partition pass.
   *
   * Runs after the normal job-level and cluster-level recommendations so that it observes the
   * effective partition value they produced and the recommended cluster shape. It sizes the worst
   * consumer stage from the total uncompressed shuffle input entering it, quantizes the result to
   * whole execution waves of that cluster, and lowers the recommendation only when the reduction
   * is material and every safety gate passes.
   *
   * Lowering a global partition count is riskier than leaving it too high, so anything unproven
   * keeps the normal recommendation. It never raises a value and never touches the AQE advisory
   * partition size.
   */
  private def recommendDownwardShufflePartitions(): Unit = {
    val configResult = DownwardShufflePolicyConfig.fromProvider(configProvider)
    val enabled = configResult.exists(_.enabled)
    // Building the analysis walks every SQL plan, so it is only worth doing once the pass is
    // known to be enabled. The pass ships off, which makes this the common path.
    val slotCount = if (enabled) downwardShuffleSlotCount else None
    val analysis =
      if (enabled) appInfoProvider.getShuffleStageInputAnalysis else emptyShuffleStageInputAnalysis
    val decision = DownwardShufflePartitionsPolicy.decide(
      configResult,
      shufflePartitionValue,
      slotCount,
      analysis)
    decision match {
      case DownwardShuffleDecision.InvalidConfig(errors) =>
        // Fail closed as one decision: no property is touched when any policy input is invalid.
        logWarning("Skipping the downward shuffle partition pass because its configuration is " +
          s"invalid: ${errors.mkString("; ")}")
        appendComment(downwardShufflePartitionsInvalidConfigComment)
      case DownwardShuffleDecision.Skipped(reason) =>
        reportDownwardShuffleSkip(reason)
      case applied: DownwardShuffleDecision.Applied =>
        applyDownwardShufflePartitions(applied)
    }
  }

  /**
   * Task slots of the cluster this run is recommending (executors x cores per executor), which is
   * the size of one execution wave.
   *
   * Executors:
   *  - Without dynamic allocation: the recommended 'spark.executor.instances', else the executor
   *    count of the recommended cluster. It is read from the recommendation map, not through
   *    `getPropertyValue`, which would fall back to the source CPU executor count on a platform
   *    that excludes 'spark.executor.instances'.
   *  - With dynamic allocation: 'spark.executor.instances' is only the starting count, so the
   *    executor count of the recommended cluster is used. That is the CPU run's peak number of
   *    concurrent executors converted by the cluster sizing strategy, raised to the starting
   *    count and capped to maxExecutors by syncDynamicAllocationToRecommendedCluster, or the size
   *    of the target cluster from an enforced 'spark.executor.instances', which is kept as is.
   *    The wave is sized from what the CPU run used, not from maxExecutors, so a GPU run that
   *    scales further has more slots than counted; that
   *    errs toward keeping more partitions, the safe direction for a pass that only lowers them.
   *    The maxExecutors cap is repeated here as a guard in case the passes are reordered.
   *
   * @return the slot count, or None when the recommended cluster shape or the per-executor
   *         multiplier cannot be resolved
   */
  private def downwardShuffleSlotCount: Option[Int] = {
    val isDynamicAllocationEnabled = getPropertyValue("spark.dynamicAllocation.enabled")
      .exists(_.trim.equalsIgnoreCase("true"))
    platform.recommendedClusterInfo.flatMap { clusterInfo =>
      val executors = if (isDynamicAllocationEnabled) {
        recommendedIntValue("spark.dynamicAllocation.maxExecutors")
          .filter(_ > 0)
          .fold(clusterInfo.numExecutors)(math.min(clusterInfo.numExecutors, _))
      } else {
        recommendedIntValue("spark.executor.instances").getOrElse(clusterInfo.numExecutors)
      }
      // Cores, not GPU task concurrency: concurrency is auto-tuned by recent plugin versions, and
      // sizing against it would badly under-use a cluster running mixed CPU and GPU stages.
      val coresPerExecutor = clusterInfo.coresPerExecutor
      if (executors > 0 && coresPerExecutor > 0) {
        val slots = executors.toLong * coresPerExecutor.toLong
        if (slots > Int.MaxValue.toLong) None else Some(slots.toInt)
      } else {
        None
      }
    }
  }

  /** Tuned value of a recommended property parsed as an Int, ignoring source-property fallbacks. */
  private def recommendedIntValue(property: String): Option[Int] = {
    recommendations.get(property).flatMap(_.tunedValue)
      .flatMap(value => Try(value.trim.toInt).toOption)
  }

  /**
   * Stand-in used when the pass is off or misconfigured, so no analysis has to be built. The
   * policy short-circuits on the config before it reads any of this.
   */
  private def emptyShuffleStageInputAnalysis: ShuffleStageInputAnalysis = {
    ShuffleStageInputAnalysis.empty(ShuffleInputProvenance.Measured)
  }

  /**
   * Runs the AutoTuner-owned gates that the pure policy cannot see, then updates every required
   * partition property or none of them.
   */
  private def applyDownwardShufflePartitions(
      applied: DownwardShuffleDecision.Applied): Unit = {
    downwardShuffleBlockingReason(applied) match {
      case Some(reason) => reportDownwardShuffleSkip(reason)
      case None =>
        // Clamp each property against its own current value rather than against the single
        // effective value the decision was made from, which is the maximum across them. Today the
        // AQE pass has already levelled the two, so this is an invariant guard rather than a live
        // difference: it keeps the pass downward-only per property if that ordering ever changes.
        val updates = requiredPartitionProperties.map { property =>
          val current = getPropertyValue(property).flatMap(v => Try(v.trim.toInt).toOption)
          property -> current.map(_ min applied.selectedValue).getOrElse(applied.selectedValue)
        }
        updates.foreach { case (property, value) => appendRecommendation(property, value) }
        appendComment(
          DownwardShufflePartitionsPolicy.appliedComment(updates, applied))
    }
  }

  /**
   * Properties that must all be updated together for the recommendation to be coherent.
   * When AQE coalescing is disabled this is only 'spark.sql.shuffle.partitions'; otherwise the
   * active AQE partition property must move with it.
   */
  private def requiredPartitionProperties: Seq[String] = {
    // 'spark.sql.shuffle.partitions' always applies. The AQE partition property is updated only
    // when a value for it already exists, from the source application or an earlier
    // recommendation: this pass lowers a partition count, it does not introduce a property the
    // application never carried.
    val aqeProperty = aqePartitionProperty.filter(getPropertyValue(_).isDefined)
    (aqeProperty.toSeq :+ "spark.sql.shuffle.partitions").distinct
  }

  /**
   * First reason the reduction cannot be applied, or None when every gate passes.
   *
   * The gates are evaluated before any property is written, because `appendRecommendation`
   * silently ignores protected properties and would otherwise leave the two partition properties
   * disagreeing with each other.
   */
  private def downwardShuffleBlockingReason(
      applied: DownwardShuffleDecision.Applied): Option[DownwardShuffleSkipReason] = {
    // 1. Any increase the normal passes made for spill, OOM, or the GPU batch-size bound wins.
    shufflePartitionUpwardReasons.headOption
      .map(DownwardShuffleSkipReason.UpwardSafetyReason)
      // 2. A platform that keeps optimizing shuffle at runtime may ignore the manual value.
      .orElse {
        if (isDatabricksAutoOptimizeShuffleActive) {
          Some(DownwardShuffleSkipReason.PlatformControlledShuffle)
        } else {
          None
        }
      }
      // 3. A run that failed a stage or ran out of memory is not evidence to reduce from.
      .orElse {
        val analysis = appInfoProvider.getShuffleStageInputAnalysis
        if (analysis.appHasFailedStage) {
          Some(DownwardShuffleSkipReason.ApplicationHasFailedStage)
        } else if (applicationHadOom) {
          Some(DownwardShuffleSkipReason.ApplicationHadOom)
        } else {
          None
        }
      }
      // 4. Every affected consumer stage must be free of skew and spill.
      .orElse {
        appInfoProvider.getShuffleStageInputAnalysis.records.collectFirst {
          case record if record.hasPositiveSpill =>
            DownwardShuffleSkipReason.StagePressure(record.stageId, "positive spill")
          case record if record.hasSkew =>
            DownwardShuffleSkipReason.StagePressure(record.stageId, "shuffle read skew")
        }
      }
      // 5. Every property this decision must write has to be writable.
      .orElse {
        requiredPartitionProperties.collectFirst {
          case property if ignoreRecommendation(property) || !isCalculationEnabled(property) =>
            DownwardShuffleSkipReason.PropertyNotMutable(property)
        }
      }
  }

  /**
   * True while Databricks automatic shuffle optimization is still effectively enabled after
   * normal tuning, which means the runtime, not this recommendation, governs partitioning.
   */
  private def isDatabricksAutoOptimizeShuffleActive: Boolean = {
    platform.isInstanceOf[DatabricksPlatform] &&
      getPropertyValue("spark.databricks.adaptive.autoOptimizeShuffle.enabled")
        .exists(_.trim.equalsIgnoreCase("true"))
  }

  /**
   * Reports a no-op. Ordinary policy and safety decisions stay log-only so that enabling this
   * pass does not add comments to every application; only actionable states earn a comment.
   */
  private def reportDownwardShuffleSkip(reason: DownwardShuffleSkipReason): Unit = {
    if (reason.isWarning) {
      logWarning(s"Skipping the downward shuffle partition pass: ${reason.description}")
      appendComment(downwardShufflePartitionsIncompleteEvidenceComment)
    } else {
      logInfo(s"Skipping the downward shuffle partition pass: ${reason.description}")
    }
  }

  /**
   * Analyzes unsupported driver logs and generates recommendations for configuration properties.
   */
  private def recommendFromDriverLogs(): Unit = {
    // Iterate through unsupported operators' reasons and check for matching properties
    driverInfoProvider.getUnsupportedOperators.map(_.reason).foreach { operatorReason =>
      autoTunerHelper.unsupportedOperatorRecommendations.collect {
        case (config, recommendedValue) if operatorReason.contains(config) =>
          appendRecommendation(config, recommendedValue)
          appendComment(commentForExperimentalConfig(config))
      }
    }
  }

  /**
   * Internal method to recommend plugin properties based on the Tool.
   */
  protected def recommendPluginPropsInternal(): Unit

  private def recommendPluginProps(): Unit = {
    val isRapidsPluginConfigured = getPropertyValue("spark.plugins") match {
      case Some(f) => f.contains(autoTunerHelper.rapidsPluginClassName)
      case None => false
    }
    if (!isRapidsPluginConfigured) {
      recommendPluginPropsInternal()
    }
    // Always recommend setting 'spark.rapids.sql.enabled=true', regardless of current setting.
    appendRecommendation("spark.rapids.sql.enabled", "true")
  }

  /**
   * Recommend additional executor resource GPU properties.
   * - spark.executor.resource.gpu.amount: recommended if unset or set to 0
   * - spark.executor.resource.gpu.discoveryScript: comment if YARN, k8s or Standalone (On-Prem)
   * - spark.executor.resource.gpu.vendor: recommended if k8s (On-Prem)
   */
  private def recommendExecutorResourceGpuProps(): Unit = {
    val gpuAmountKey = SparkTaskSlotModel.Properties.ExecutorGpuAmount
    val gpuAmountValueOpt = getPropertyValue(gpuAmountKey)
    val isUnsetOrZero = gpuAmountValueOpt.forall { v =>
      v.trim.isEmpty || scala.util.Try(v.toLong).toOption.contains(0L)
    }
    if (isUnsetOrZero) {
      val recommendedGpuAmount =
        configProvider.getEntry("EXECUTOR_GPU_RESOURCE_AMT").getDefault
      appendRecommendation(gpuAmountKey, recommendedGpuAmount)
    }

    // Include additional executor resource GPU properties for On-Prem
    // Avoid recommending these for CSPs as they are handled by the platform.
    if (!platform.isPlatformCSP) {
      // If YARN,Kubernetes or Standalone, recommend GPU discovery script
      // See: https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html
      val isYarnK8sOrStandalone = sparkMaster.exists {
        case Yarn | Kubernetes | Standalone => true
        case _ => false
      }
      // If the GPU discovery script is not set or is empty
      val gpuDiscoveryScriptIsMissing =
        getPropertyValue("spark.executor.resource.gpu.discoveryScript")
        .forall(_.trim.isEmpty)
      if (isYarnK8sOrStandalone && gpuDiscoveryScriptIsMissing) {
        appendComment(missingGpuDiscoveryScriptComment)
      }

      // For Kubernetes, recommend setting the GPU vendor property
      if (sparkMaster.contains(Kubernetes)) {
        appendRecommendation(
          "spark.executor.resource.gpu.vendor",
          autoTunerHelper.kubernetesGpuVendor
        )
      }
    }
  }

  def appendOptionalComment(lookup: String, comment: String): Unit = {
    if (!skippedRecommendations.contains(lookup)) {
      appendComment(comment)
    }
  }

  /**
   * Recommend class name properties (like spark.plugins, spark.kryo.registrator).
   * Logic:
   * - Trim whitespace, filter out empty entries and remove duplicates.
   * - Finally, append the specified class name to the existing set if not already present
   * Note:
   *  - ListSet preserves the original order of class names
   *
   * @param propertyKey The Spark property key to update
   * @param className The class name to add if missing
   * @return True if a recommendation was made, false if the class name was already present
   */
  protected def recommendClassNameProperty(propertyKey: String, className: String): Boolean = {
    val existingClasses = scala.collection.immutable.ListSet(
      getPropertyValue(propertyKey)
        .map(v => v.split(",").map(_.trim).filter(_.nonEmpty))
        .getOrElse(Array.empty): _*)

    if (!existingClasses.contains(className)) {
      appendRecommendation(propertyKey, (existingClasses + className).mkString(","))
      true
    } else {
      false
    }
  }

  def appendComment(comment: String): Unit = {
    comments += comment
  }

  /**
   * Adds a comment for a configuration key.
   */
  def appendComment(
      key: String,
      comment: String,
      prependKey: Boolean = true): Unit = {
    if (!skippedRecommendations.contains(key)) {
      val finalComment = if (prependKey) {
        s"'$key' $comment"
      } else {
        comment
      }
      appendComment(finalComment)
    }
  }
  /**
   * Adds a comment for a configuration key by looking up the comment
   * from the lookup table based on the source field.
   * This is useful when the caller does not want to hardcode the comment.
   * @param key The configuration key
   * @param sourceField The source field to lookup the comment from. It can be one of:
   *                    "missing", "updated", "persistent", "description. Default is "persistent".
   * @param prependKey Whether to prepend the key to the comment. Default is true.
   */
  def appendCommentFromLookup(
      key: String,
      sourceField: String = "persistent",
      prependKey: Boolean = true): Unit = {
    if (!skippedRecommendations.contains(key)) {
      // Get the comment from the lookup table
      sourceField match {
        case "missing" =>
          appendMissingComment(key)
        case "updated" =>
          appendUpdatedComment(key)
        case "persistent" =>
          appendPersistentComment(key)
        case "description" =>
          appendDescriptionAsComment(key)
        case _ =>
          // Do nothing as we cannot find the source field
      }
    }
  }

  /**
   * Add default comments for missing properties except the ones
   * which should be skipped.
   */
  private def addDefaultComments(): Unit = {
    appendComment("Could not infer the cluster configuration, recommendations " +
      "are generated using default values!")
    commentsForMissingProps.foreach {
      case (key, value) =>
        if (!skippedRecommendations.contains(key)) {
          appendComment(value)
        }
    }
  }

  private def addMissingMemoryComments(): Unit = {
    commentsForMissingMemoryProps.foreach {
      case (key, value) =>
        if (!skippedRecommendations.contains(key)) {
          appendComment(value)
        }
    }
  }

  private def toCommentProfileResult: Seq[RecommendedCommentResult] = {
    comments.map(RecommendedCommentResult).toSeq.sortBy(_.comment)
  }

  private def toRecommendationsProfileResult: Seq[TuningEntryTrait] = {
    recommendations.values.filter(shouldIncludeInFinalRecommendations).toSeq.sortBy(_.name)
  }

  protected def finalizeTuning(): Unit = {
    recommendations.values.foreach(_.commit())
  }

  /**
   * The Autotuner loads the spark properties from the eventlog.
   * 1- runs the calculation for each criterion and saves it as a [[TuningEntryTrait]].
   * 2- The final list of recommendations include any [[TuningEntryTrait]] that has a
   *    recommendation that is different from the original property.
   * 3- Null values are excluded.
   * 4- A comment is added for each missing property in the spark property.
   *
   * @param skipList a list of properties to be skipped. If none, all recommendations are
   *                 returned. Note that the recommendations will be computed anyway internally
   *                 in case there are dependencies between the recommendations.
   *                 Default is empty.
   * @param limitedLogicList a list of properties that will do simple recommendations based on
   *                         static default values.
   * @param showOnlyUpdatedProps When enabled, the profiler recommendations should only include
   *                             updated settings.
   * @return pair of recommendations and comments. Both sequence can be empty.
   */
  def getRecommendedProperties(
      skipList: Option[Seq[String]] = Some(Seq()),
      limitedLogicList: Option[Seq[String]] = Some(Seq()),
      showOnlyUpdatedProps: Boolean = true):
      (Seq[TuningEntryTrait], Seq[RecommendedCommentResult]) = {
    if (appInfoProvider.isAppInfoAvailable) {
      limitedLogicList.foreach(limitedSeq => limitedLogicRecommendations ++= limitedSeq)
      platform.targetCluster.foreach { cluster =>
        cluster.getSparkProperties.preservePropertiesSet.filterNot(isDroppedOffHeapProperty)
            .foreach { property =>
          getPropertyValueFromSource(property) match {
            case Some(_) =>
              // If the property is found in the source properties, add a comment and
              // add the property to the limited logic recommendations.
              appendComment(getPreservedPropertyComment(property))
              limitedLogicRecommendations += property
            case None =>
              appendComment(getPreservedPropertyNotFoundComment(property))
          }
        }
      }
      skipList.foreach(skipSeq => skippedRecommendations ++= skipSeq)
      skippedRecommendations ++= platform.recommendationsToExclude
      platform.targetCluster.foreach { cluster =>
        cluster.getSparkProperties.excludePropertiesSet.foreach { property =>
          appendComment(getExcludedPropertyComment(property))
          skippedRecommendations += property
        }
      }
      if (offHeapExcluded) {
        skippedRecommendations ++= AutoTuner.OFF_HEAP_PROPERTIES
        AutoTuner.OFF_HEAP_PROPERTIES.filter(getBaselineSparkProperty(_).isDefined)
          .foreach(key => appendComment(offHeapDroppedComment(key)))
      }
      initRecommendations()
      // configured GPU recommended instance type NEEDS to happen before any of the other
      // recommendations as they are based on
      // the instance type
      configureGPURecommendedInstanceType()
      // Makes recommendations based on information extracted from the AppInfoProvider
      filterByUpdatedPropertiesEnabled = showOnlyUpdatedProps
      executeTuningPlugins()
      recommendPluginProps()
      calculateJobLevelRecommendations()
      calculateClusterLevelRecommendations()
      // Final downward-only pass. It runs last so that it sees the effective normal shuffle
      // partition recommendation, and it can only lower that value, never raise it.
      recommendDownwardShufflePartitions()

      // Add all platform specific recommendations
      platform.platformSpecificRecommendations.collect {
        case (property, value) if getPropertyValueFromSource(property).isEmpty =>
          appendRecommendation(property, value)
      }
    }
    recommendFromDriverLogs()
    finalizeTuning()
    (toRecommendationsProfileResult, toCommentProfileResult)
  }

  // Process the properties keys. This is needed in case there are some properties that should not
  // be listed in the final combined results. For example:
  // - The UUID of the app is not part of the submitted spark configurations
  // - make sure that we exclude the skipped list
  private def processPropKeys(
      srcMap: collection.Map[String, String]): collection.Map[String, String] = {
    srcMap -- skippedRecommendations
  }

  // Combines the original Spark properties with the recommended ones.
  def combineSparkProperties(
      recommendedSet: Seq[TuningEntryTrait]): Seq[RecommendedPropertyResult] = {
    // get the original properties after filtering and removing unnecessary keys
    val originalPropsFiltered = processPropKeys(getAllSourceProperties)
    // Combine the original properties with the recommended properties.
    // The recommendations should always override the original ones
    val combinedProps = (originalPropsFiltered
      ++ recommendedSet.map(r => r.name -> r.getTuneValue()).toMap).toSeq.sortBy(_._1)
    combinedProps.collect {
      case (pK, pV) => RecommendedPropertyResult(pK, pV)
    }
  }

  protected lazy val aqePartitionProperty: Option[String] = {
    val aqeEnabled = getPropertyValue("spark.sql.adaptive.enabled")
      .getOrElse("true").toLowerCase == "true" // enabled by default in Spark
    val coalesceEnabled = getPropertyValue("spark.sql.adaptive.coalescePartitions.enabled")
      .getOrElse("true").toLowerCase == "true" // enabled by default when AQE is enabled

    if (aqeEnabled && coalesceEnabled) {
      val maxNumPostShufflePartitions = "spark.sql.adaptive.maxNumPostShufflePartitions"
      val initialPartitionNumKey = "spark.sql.adaptive.coalescePartitions.initialPartitionNum"
      // check if maxNumPostShufflePartitions is in final tuning table
      if (finalTuningTable.contains(maxNumPostShufflePartitions)) {
        Some(maxNumPostShufflePartitions)
      } else {
        Some(initialPartitionNumKey)
      }
    } else {
      None
    }
  }

  /**
   * Applies a function to all relevant shuffle partition property keys, based on AQE and
   * coalescing settings.
   *
   * Logic:
   *   - If AQE and coalescing are enabled, the relevant property is either
   *     'spark.sql.adaptive.maxNumPostShufflePartitions' or
   *     'spark.sql.adaptive.coalescePartitions.initialPartitionNum', depending on which is present
   *     in the final tuning table.
   *   - In all cases, 'spark.sql.shuffle.partitions' is also included as a relevant property.
   *
   * @param fn Function to apply to each selected property key.
   * @tparam T Return type of the function.
   * @return A sequence of results, one for each relevant property key.
   */
  protected def applyToAllPartitionProperties[T](fn: String => T): Seq[T] = {
    (aqePartitionProperty.toSeq :+ "spark.sql.shuffle.partitions").map(fn)
  }

  /**
   * Returns the shuffle partition value using the following logic:
   * - Considers all relevant partition properties (AQE initial partition properties and
   *   'spark.sql.shuffle.partitions').
   * - For each property, checks if a value is set (either in the event log or in recommendations).
   * - If multiple properties have values, returns the maximum value among them.
   * - If none are set, returns the default value from tuningConfigs.
   *
   * Note: This is a method (not a lazy val) to always reflect the latest value,
   * as recommendations may be updated after initial evaluation.
   */
  protected def shufflePartitionValue: Int = {
    // Gather all relevant partition property values, take the maximum if multiple are set
    applyToAllPartitionProperties[Option[Int]](prop => getPropertyValue(prop).map(_.toInt))
      .flatten
      .reduceOption(_ max _)
      .getOrElse(configProvider.getEntry("SHUFFLE_PARTITIONS").getDefault.toInt)
  }

  /**
   * Check if the application is using hybrid scan mode based on the following three properties:
   * - 'spark.sql.sources.useV1SourceList': 'parquet'
   * - 'spark.rapids.sql.hybrid.parquet.enabled': 'true'
   * - 'spark.rapids.sql.hybrid.loadBackend': 'false'
   *
   * @return true if all three conditions are met for hybrid scan
   */
  private def isHybridScanEnabled(): Boolean = {
    val useV1SourceList = getPropertyValue("spark.sql.sources.useV1SourceList").getOrElse("")
    val hybridParquetEnabled = getPropertyValue("spark.rapids.sql.hybrid.parquet.enabled")
      .getOrElse("false")
    val hybridLoadBackend = getPropertyValue("spark.rapids.sql.hybrid.loadBackend")
      .getOrElse("false")

    useV1SourceList.contains("parquet") &&
      hybridParquetEnabled.toLowerCase == "true" &&
      hybridLoadBackend.toLowerCase == "false"
  }

  /**
   * In Qualification, excluding either off-heap property drops both (Spark rejects enabled without
   * a size), unless spark.memory.offHeap.enabled is enforced or preserved as false. Profiling
   * still counts it, because the source off-heap stays on the cluster.
   */
  private lazy val offHeapExcluded: Boolean =
    autoTunerHelper != ProfilingAutoTunerHelper &&
      AutoTuner.OFF_HEAP_PROPERTIES.exists(platform.isPropertyExcluded) &&
      !getBaselineSparkProperty("spark.memory.offHeap.enabled")
        .exists(_.trim.equalsIgnoreCase("false"))

  private def isDroppedOffHeapProperty(key: String): Boolean =
    offHeapExcluded && AutoTuner.OFF_HEAP_PROPERTIES.contains(key)

  /**
   * Calculate recommended off-heap memory size based on hybrid scan detection.
   * If hybrid scan is enabled and platform is onPrem, set off-heap size to OFFHEAP_PER_CORE *
   * executor cores.
   * If the source application ran on Photon and neither off-heap property is preserved,
   * enforced or otherwise recommended, use 0 because its off-heap memory belongs to the Photon
   * engine.
   * Otherwise, use the existing logic from platform.getSparkOffHeapMemoryMB.
   *
   * @param numExecutorCores Number of executor cores
   * @return Recommended off-heap memory size in MB
   */
  private def calculateOffHeapMemorySize(numExecutorCores: Int): Long = {
    val offHeapKeys = AutoTuner.OFF_HEAP_PROPERTIES
    if (!platform.isPlatformCSP && isHybridScanEnabled()) {
      // For onPrem platform with hybrid scan, set off-heap size to
      // OFFHEAP_PER_CORE * executor cores
      // Hybrid scan will require more off-heap memory than the default value.
      configProvider.getEntry("OFFHEAP_PER_CORE")
        .getDefaultAsMemory(ByteUnit.MiB) * numExecutorCores
    } else if (appInfoProvider.getSourceSparkRuntime.contains(SparkRuntime.PHOTON) &&
        !offHeapKeys.exists(k =>
          platform.isPropertyUserOverridden(k) || recommendations.contains(k))) {
      // Databricks enables off-heap memory by default for Photon. The GPU cluster does not run
      // Photon, so that memory must not take space from the GPU executor. If either key will be
      // emitted, it is counted instead so the output matches the sizing. Both keys are dropped
      // together because Spark rejects off-heap enabled without a size.
      platform.getSparkOffHeapMemoryMB(getPropertyValue).filter(_ > 0).foreach { sizeMB =>
        skippedRecommendations ++= offHeapKeys
        appendComment(photonOffHeapExcludedComment(sizeMB))
      }
      0L
    } else {
      // Use existing logic for CSP platforms or non-hybrid scan
      platform.getSparkOffHeapMemoryMB(getPropertyValue).getOrElse(0L)
    }
  }

  /**
   * Calculate recommended pinned memory size using the new formula:
   * pinned pool-offHeap ratio * host.offHeapLimit.Size for onPrem platform.
   *
   * Note: This new formula is only used for onPrem platform.
   * For CSP platforms, the original calculation is used.
   *
   * @param numExecutorCores Number of executor cores
   * @param hostOffHeapLimitSizeMB Host off-heap limit size in MB
   * @return Recommended pinned memory size in MB
   */
  private def calculatePinnedMemorySize(numExecutorCores: Int,
                                        hostOffHeapLimitSizeMB: Long): Long = {
    // Use new formula only for onPrem platform
    if (useHostOffHeapLimitSizing) {
      // Calculate pinned pool-offHeap ratio * host.offHeapLimit.Size
      val ratioPinnedPoolSize = hostOffHeapLimitSizeMB *
        configProvider.getEntry("PINNED_MEM_OFFHEAP_RATIO").getDefault.toDouble
      // Return the minimum of the two values
      ratioPinnedPoolSize.toLong
    } else {
      // For CSP platforms, return a default value (this will be overridden by the original logic)
      configProvider.getEntry("PINNED_MEMORY").getDefaultAsMemory(ByteUnit.MiB)
    }
  }

  /**
   * Calculate recommended executor memory overhead using the new formula:
   * totalMemoryForExecutor - executor heap memory - offHeap.size - safeReserveMemory(5GB)
   *
   * Note: This new formula is only used for onPrem platform when offHeapLimit is enabled.
   * For CSP platforms or when offHeapLimit is disabled, the original calculation is used.
   *
   * @param totalMemMinusReserved Total memory available for executor in MB
   * @param executorHeapMB Executor heap memory in MB
   * @param offHeapMB Off-heap memory size in MB
   * @return Recommended executor memory overhead in MB
   */
  private def calculateExecutorMemoryOverhead(
    totalMemMinusReserved: Long,
    executorHeapMB: Long,
    offHeapMB: Long): Long = {

    // Use new formula only for onPrem platform when offHeapLimit is enabled
    if (useHostOffHeapLimitSizing) {
      val calculatedOverhead = totalMemMinusReserved - executorHeapMB - offHeapMB

      // Ensure the overhead is not negative and has a minimum value
      val minOverhead = executorHeapMB * configProvider.getEntry("HEAP_OVERHEAD_FRACTION")
        .getDefault.toDouble
      Math.max(calculatedOverhead.toLong, minOverhead.toLong)
    } else {
      // Use original calculation for CSP platforms or when offHeapLimit is disabled
      val minOverhead = executorHeapMB * configProvider.getEntry("HEAP_OVERHEAD_FRACTION")
        .getDefault.toDouble
      minOverhead.toLong
    }
  }
}

object AutoTuner {
  private[tuning] val CACHE_SERIALIZER_PROPERTY = "spark.sql.cache.serializer"
  private[tuning] val OFF_HEAP_PROPERTIES =
    Seq("spark.memory.offHeap.enabled", "spark.memory.offHeap.size")
  private[tuning] val CACHE_SERIALIZER_CONFIG = "CACHE_SERIALIZER"
  private[tuning] val IN_MEMORY_TABLE_SCAN_PROPERTY =
    "spark.rapids.sql.exec.InMemoryTableScanExec"

  private[tuning] def hasAqeCacheScanFallback(sparkVersion: String): Boolean = {
    ToolUtils.compareVersions(sparkVersion, "3.5.0").exists(_ >= 0) &&
      ToolUtils.compareVersions(sparkVersion, "3.5.2").exists(_ < 0)
  }

  private[tuning] def getCacheSerializerDefinition(
      tuningTable: Map[String, TuningEntryDefinition]): Option[TuningEntryDefinition] = {
    tuningTable.get(CACHE_SERIALIZER_PROPERTY)
  }

  /**
   * Helper function to get a combined property function that can be used
   * to retrieve the value of a property in the following priority order:
   * 1. From the recommendations map
   *    - This will include the user-enforced Spark properties
   *    - This implies the properties to be present in the target application
   * 2. From the source Spark properties
   */
  def getCombinedPropertyFn(
    recommendations: mutable.LinkedHashMap[String, TuningEntryTrait],
    sourceSparkProperties: Map[String, String]): String => Option[String] = {
    (key: String) => {
      recommendations.get(key).map(_.getTuneValue())
        .orElse(sourceSparkProperties.get(key))
    }
  }
}

/**
 * Implementation of the `AutoTuner` specific for the Profiling Tool.
 * This class implements the logic to recommend AutoTuner configurations
 * specifically for GPU event logs.
 */
class ProfilingAutoTuner(
    appInfoProvider: BaseProfilingAppSummaryInfoProvider,
    platform: Platform,
    driverInfoProvider: DriverLogInfoProvider,
    userProvidedTuningConfigs: Option[TuningConfiguration])
  extends AutoTuner(appInfoProvider, platform, driverInfoProvider,
    userProvidedTuningConfigs, ProfilingAutoTunerHelper) {

  override type ConfigProviderType = ProfTuningConfigProvider

  override protected def createConfigProvider(
      config: Option[TuningConfiguration]): ProfTuningConfigProvider = {
    TuningConfigProvider
      .builder
      .withUserProvidedConfig(config)
      .build[ProfTuningConfigProvider]
  }

  /**
   * Overrides the calculation for 'spark.sql.files.maxPartitionBytes'.
   * Logic:
   * - First, calculate the recommendation based on input sizes (parent implementation).
   * - If GPU OOM errors occurred in scan stages,
   *     - If calculated value is defined, choose the minimum between the calculated value and
   *       half of the current value.
   *     - Else, halve the current value.
   * - Else, use the value from the parent implementation.
   */
  override def calculateMaxPartitionBytesInMB(maxPartitionBytes: String): Option[Long] = {
    // First, calculate the recommendation based on input sizes
    val calculatedValueFromInputSize = super.calculateMaxPartitionBytesInMB(maxPartitionBytes)
    getPropertyValue("spark.sql.files.maxPartitionBytes") match {
      case Some(currentValue) if appInfoProvider.getMaxFileScanInput.nonEmpty &&
          appInfoProvider.scanStagesWithGpuOom.nonEmpty =>
        // GPU OOM detected. We may want to reduce max partition size.
        val halvedValue = StringUtils.convertToMB(currentValue, Some(ByteUnit.BYTE)) / 2
        // Choose the minimum between the calculated value and half of the current value.
        calculatedValueFromInputSize match {
          case Some(calculatedValue) => Some(math.min(calculatedValue, halvedValue))
          case None => Some(halvedValue)
        }
      case _ =>
        // Else, use the value from the parent implementation
        calculatedValueFromInputSize
    }
  }

  override protected def applicationHadOom: Boolean = {
    appInfoProvider.scanStagesWithGpuOom.nonEmpty ||
      appInfoProvider.gpuShuffleStagesWithContainerOom.nonEmpty
  }

  /**
   * Overrides the calculation for 'spark.sql.shuffle.partitions'.
   * This method checks for task OOM errors in shuffle stages and recommends to increase
   * shuffle partitions if task OOM errors occurred.
   */
  override def recommendShufflePartitionsInternal(): Int = {
    val calculatedValue = super.recommendShufflePartitionsInternal()
    if (appInfoProvider.gpuShuffleStagesWithContainerOom.nonEmpty) {
      // Shuffle Stages with Task OOM detected. We may want to increase shuffle partitions.
      val recShufflePartitions = shufflePartitionValue *
        configProvider.getEntry("SHUFFLE_PARTITION_MULTIPLIER").getDefault.toInt
      recordShufflePartitionUpwardReason("task OOM was detected in shuffle stages")
      appendComment(shufflePartitionsCommentForGpuOOM)
      math.max(calculatedValue, recShufflePartitions)
    } else {
      // Else, return the calculated value from the parent implementation
      calculatedValue
    }
  }

  /**
   * Profiling AutoTuner retains existing "spark.plugins" property and
   * cuDF plugin is added to it.
   */
  override def recommendPluginPropsInternal(): Unit = {
    recommendClassNameProperty("spark.plugins", autoTunerHelper.rapidsPluginClassName)
  }

}

/**
 * Helper trait for the AutoTuner
 */
trait AutoTunerHelper extends ToolsLogging {
  private val pluginReleaseIntervalMonths = 2L

  protected def defaultClusterSizingStrategy: ClusterSizingStrategy

  /**
   * With auto, preserve source cores and executor count on onprem without target worker
   * information; otherwise use the tool's default strategy. Explicit choices take precedence.
   * See [[com.nvidia.spark.rapids.tool.ClusterSizingStrategy]] for different strategies.
   */
  final def recommendedClusterSizingStrategy(
      platform: Platform,
      strategy: String = "auto"): ClusterSizingStrategy = {
    ClusterSizingStrategy.fromString(strategy).getOrElse {
      if (!platform.isPlatformCSP && platform.getTargetWorkerInfo.isEmpty) {
        SourceCoresPreservingStrategy
      } else {
        defaultClusterSizingStrategy
      }
    }
  }
  // the plugin jar is in the form of rapids-4-spark_scala_binary-(version)-*.jar
  lazy val pluginJarRegEx: Regex = "rapids-4-spark_\\d\\.\\d+-(\\d{2}\\.\\d{2}\\.\\d+).*\\.jar".r

  /**
   * Returns whether a plugin version's release month is at least two months before the current
   * month, based on the expected release cadence.
   * Patch releases within the same release month are intentionally ignored.
   */
  def isPluginJarProbablyOutdated(
      pluginVersion: String,
      currentYearMonth: YearMonth = YearMonth.now()): Boolean = {
    val versionParts = pluginVersion.split("\\.")
    if (versionParts.length < 2) {
      false
    } else {
      Try(YearMonth.of(2000 + versionParts(0).toInt, versionParts(1).toInt)).toOption
        .exists { releaseYearMonth =>
          !releaseYearMonth.isAfter(currentYearMonth.minusMonths(pluginReleaseIntervalMonths))
        }
    }
  }

  lazy val gpuKryoRegistratorClassName = "com.nvidia.spark.rapids.GpuKryoRegistrator"
  lazy val rapidsPluginClassName = "com.nvidia.spark.SQLPlugin"
  lazy val kubernetesGpuVendor = "nvidia.com"

  // Recommended values for specific unsupported configurations
  lazy val unsupportedOperatorRecommendations: Map[String, String] = Map(
    "spark.rapids.sql.incompatibleDateFormats.enabled" -> "true"
  )

  /**
   * Abstract method to create an instance of the AutoTuner.
   */
  def createAutoTunerInstance(
    appInfoProvider: AppSummaryInfoBaseProvider,
    platform: Platform,
    driverInfoProvider: DriverLogInfoProvider,
    userProvidedTuningConfigs: Option[TuningConfiguration]): AutoTuner

  def handleException(
      ex: Throwable,
      appInfo: AppSummaryInfoBaseProvider,
      platform: Platform,
      driverInfoProvider: DriverLogInfoProvider,
      userProvidedTuningConfigs: Option[TuningConfiguration]): AutoTuner = {
    logError("Exception: " + ex.getStackTrace.mkString("Array(", ", ", ")"))
    val tuning = createAutoTunerInstance(appInfo,
      platform, driverInfoProvider, userProvidedTuningConfigs)
    val msg = ex match {
      case cEx: ConstructorException => cEx.getContext
      case _ => if (ex.getCause != null) ex.getCause.toString else ex.toString
    }
    tuning.appendComment(msg)
    tuning
  }

  /**
   * Similar to [[buildAutoTuner]] but it allows constructing the AutoTuner without an
   * existing file. This can be used in testing.
   *
   * @param singleAppProvider the wrapper implementation that accesses the properties of the profile
   *                          results.
   * @param platform represents the environment created as a target for recommendations.
   * @param driverInfoProvider wrapper implementation that accesses the information from driver log.
   * @return a new AutoTuner object.
   */
  def buildAutoTunerFromProps(
      singleAppProvider: AppSummaryInfoBaseProvider,
      platform: Platform = PlatformFactory.createInstance(),
      driverInfoProvider: DriverLogInfoProvider = BaseDriverLogInfoProvider.noneDriverLog,
      userProvidedTuningConfigs: Option[TuningConfiguration] = None
  ): AutoTuner = {
    try {
      createAutoTunerInstance(
        singleAppProvider,
        platform,
        driverInfoProvider,
        userProvidedTuningConfigs)
    } catch {
      case NonFatal(e) =>
        handleException(e, singleAppProvider, platform, driverInfoProvider,
          userProvidedTuningConfigs)
    }
  }

  /**
   * This is used to build the AutoTuner from an existing event log file.
   * This is what gets called by Qualification/Profiling tools
   */
  def buildAutoTuner(
      singleAppProvider: AppSummaryInfoBaseProvider,
      platform: Platform,
      driverInfoProvider: DriverLogInfoProvider = BaseDriverLogInfoProvider.noneDriverLog,
      userProvidedTuningConfigs: Option[TuningConfiguration] = None
  ): AutoTuner = {
    try {
      val autoT = createAutoTunerInstance(
        singleAppProvider, platform, driverInfoProvider, userProvidedTuningConfigs)
      autoT
    } catch {
      case NonFatal(e) =>
        handleException(e, singleAppProvider, platform, driverInfoProvider,
          userProvidedTuningConfigs)
    }
  }

  def buildShuffleManagerClassName(smVersion: String): String = {
    s"com.nvidia.spark.rapids.spark$smVersion.RapidsShuffleManager"
  }
}

/**
 * Provides configuration settings for the Profiling Tool's AutoTuner. This object is as a concrete
 * implementation of the `AutoTunerHelper` interface.
 */
object ProfilingAutoTunerHelper extends AutoTunerHelper {
  /**
   * For automatic sizing on CSP platforms or with target worker information, keep
   * the GPU count constant. Onprem without target workers is handled by the shared selector.
   */
  override protected def defaultClusterSizingStrategy: ClusterSizingStrategy =
    ConstantGpuCountStrategy

  def createAutoTunerInstance(
      appInfoProvider: AppSummaryInfoBaseProvider,
      platform: Platform,
      driverInfoProvider: DriverLogInfoProvider,
      userProvidedTuningConfigs: Option[TuningConfiguration]): AutoTuner = {
    appInfoProvider match {
      case profilingAppProvider: BaseProfilingAppSummaryInfoProvider =>
        new ProfilingAutoTuner(profilingAppProvider, platform,
          driverInfoProvider, userProvidedTuningConfigs)
      case _ =>
        throw new IllegalArgumentException("'appInfoProvider' must be an instance of " +
          s"${classOf[BaseProfilingAppSummaryInfoProvider]}")
    }
  }
}

/**
 * Trait providing static comments for the AutoTuner.
 * The static comments are used in unit tests as well.
 */
trait AutoTunerStaticComments {
  // scalastyle:off line.size.limit
  private lazy val advancedConfigDocUrl = "https://nvidia.github.io/spark-rapids/docs/additional-functionality/advanced_configs.html#advanced-configuration"
  private lazy val cudfSparkDownloadUrl = "https://nvidia.github.io/cudf-spark/docs/download.html"
  private lazy val shuffleManagerDocUrl = "https://docs.nvidia.com/spark-rapids/user-guide/latest/additional-functionality/rapids-shuffle.html#rapids-shuffle-manager"

  val classPathComments: Map[String, String] = Map(
    "rapids.jars.missing" ->
      ("Required jar for the NVIDIA cuDF plugin for Apache Spark is missing\n" +
        "  from the classpath entries.\n" +
        "  If the cuDF plugin jar is being bundled with your\n" +
        "  Spark distribution, this step is not needed."),
    "rapids.jars.multiple" ->
      ("Multiple cuDF plugin jar\n" +
        "  exist on the classpath.\n" +
        "  Make sure to keep only a single jar."),
    "rapids.jars.outdated" ->
      ("The NVIDIA cuDF plugin for Apache Spark used by this application may be outdated.\n" +
        s"  Check the latest release: $cudfSparkDownloadUrl"),
    "rapids.shuffle.jars" ->
      ("The RAPIDS Shuffle Manager requires spark.driver.extraClassPath\n" +
        "  and spark.executor.extraClassPath settings to include the\n" +
        "  path to the cuDF plugin jar.\n" +
        "  If the cuDF plugin jar is being bundled with your Spark\n" +
        "  distribution, this step is not needed.")
  )

  def shuffleManagerCommentForUnsupportedVersion(sparkVersion: String, platform: Platform): String = {
    val (latestSparkVersion, latestSmVersion) = platform.latestSupportedShuffleManagerInfo
    s"""
       |Cannot recommend RAPIDS Shuffle Manager for unsupported ${platform.sparkVersionLabel}: '$sparkVersion'.
       |To enable RAPIDS Shuffle Manager, use a supported ${platform.sparkVersionLabel} (e.g., '$latestSparkVersion')
       |and set: '--conf spark.shuffle.manager=com.nvidia.spark.rapids.spark$latestSmVersion.RapidsShuffleManager'.
       |See supported versions: $shuffleManagerDocUrl.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def shuffleManagerCommentForDatabricksRuntime(runtime: String, platform: Platform): String = {
    s"""
       |Cannot recommend RAPIDS Shuffle Manager for Databricks runtime '$runtime' on platform '${platform.platformName}'.
       |If the runtime is supported, rerun with '--platform ${PlatformNames.DATABRICKS_AWS}' or '--platform ${PlatformNames.DATABRICKS_AZURE}' to get a recommendation.
       |See supported versions: $shuffleManagerDocUrl.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }
  // scalastyle:on line.size.limit

  def shuffleManagerCommentForMissingVersion: String = {
    "'spark.shuffle.manager' is not recommended as Spark version cannot be determined."
  }

  def shuffleManagerCommentForQualification: String = {
    "'spark.shuffle.manager' is not recommended because the Spark version on the " +
      "GPU cluster is unknown during Qualification."
  }

  def shufflePartitionsCommentForSpilling: String = {
    "Shuffle partitions should be increased since spilling occurred in shuffle stages."
  }

  def shufflePartitionsCommentForGpuOOM: String = {
    "Shuffle partitions should be increased since task OOM occurred in shuffle stages."
  }

  def downwardShufflePartitionsInvalidConfigComment: String = {
    "Shuffle partitions were not lowered because the downward shuffle partition tuning " +
      "configuration is invalid. See the tool logs for the offending entries."
  }

  def downwardShufflePartitionsIncompleteEvidenceComment: String = {
    "Shuffle partitions were not lowered because the shuffle input of every consumer stage " +
      "could not be measured. See the tool logs for details."
  }

  /**
   * Comment for missing GPU discovery script.
   * Since this comment is conditional, it is not included in the
   * tuningTable yaml.
   */
  def missingGpuDiscoveryScriptComment: String = {
    s"""
       |To enable Spark to discover and schedule GPU resources, set the
       |'spark.executor.resource.gpu.discoveryScript' property according to cluster
       |manager's documentation. Sample discovery script is available at
       |'$${SPARK_HOME}/examples/src/main/scripts/getGpusResources.sh'.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def additionalSparkPluginsComment: String = {
    """
      |To include additional plugins for the GPU cluster, specify 'spark.plugins' in the
      |'sparkProperties.enforced' section in '--target_cluster_info'.
      |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def missingTargetWorkerInfoForConstantCoresComment: String = {
    s"""
       |Using ${ConstantTotalCoresStrategy.getNameAsString} on ${PlatformNames.ONPREM} without
       |target cluster worker details may produce inaccurate executor memory recommendations.
       |Provide target cluster worker details (cores, memory, and GPU),
       |or set CLUSTER_SIZING_STRATEGY to auto.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def notEnoughMemComment(minSizeInMB: Long, includeOffHeapAdvice: Boolean = true): String = {
    val advice = if (includeOffHeapAdvice) {
      """We recommend either using nodes with more memory or reducing 'spark.memory.offHeap.size',
        |as off-heap memory is unused by the cuDF plugin, unless explicitly required by
        |the application.""".stripMargin
    } else {
      "We recommend using nodes with more memory."
    }
    s"""
       |This node/worker configuration is not ideal for using the cuDF plugin
       |because it doesn't have enough memory for the executors.
       |$advice Need at least $minSizeInMB MB memory per executor.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def photonOffHeapExcludedComment(sizeInMB: Long): String = {
    s"""
       |'spark.memory.offHeap.size' ($sizeInMB MB) was not counted toward executor memory
       |because the application ran on Photon, which uses off-heap memory (Databricks enables it
       |by default), and the GPU cluster does not run Photon. To keep this off-heap memory, add
       |'spark.memory.offHeap.enabled' and 'spark.memory.offHeap.size' to
       |'sparkProperties.preserve' in the target cluster.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def offHeapDroppedComment(key: String): String = {
    val excludedKey = AutoTuner.OFF_HEAP_PROPERTIES.filterNot(_ == key).head
    s"'$key' was dropped because '$excludedKey' is excluded, and the off-heap properties " +
      "are kept or dropped together."
  }

  def notEnoughMemCommentForKey(key: String): String = {
    s"Not enough memory to set '$key'. See comments for more details."
  }

  /**
   * Append a comment to the list indicating that the property was enforced by the user.
   * @param key the property set by the autotuner.
   */
  def getEnforcedPropertyComment(key: String): String = {
    s"'$key' was user-enforced in the target cluster properties."
  }

  /**
   * Append a comment to the list indicating that the property was preserved from source.
   * @param key the property preserved from source.
   */
  def getPreservedPropertyComment(key: String): String = {
    s"'$key' was preserved from source application properties as specified in target cluster."
  }

  /**
   * Append a comment to the list indicating that the property was specified in preserve list
   * but not found in source properties.
   * @param key the property specified in preserve list but not found in source.
   */
  def getPreservedPropertyNotFoundComment(key: String): String = {
    s"""
    |'$key' was specified in preserve list but not found in source properties.
    |AutoTuner will continue with its recommendation for this property.
    |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  /**
   * Append a comment to the list indicating that the property was excluded from source.
   * @param key the property excluded from source.
   */
  def getExcludedPropertyComment(key: String): String = {
    s"'$key' was excluded from tuning recommendations as specified in target cluster."
  }

  def commentForExperimentalConfig(config: String): String = {
    s"Using $config does not guarantee to produce the same results as CPU. " +
      s"Please refer to $advancedConfigDocUrl."
  }

  def commentForDynamicAllocationAdjustment(properties: List[String],
        sourceExecCores: Int, targetExecCores: Int): String = {
    s"""
       |Tuned dynamic allocation properties (${properties.mkString(", ")})
       |based on cores ratio (source: $sourceExecCores cores, target: $targetExecCores cores).
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  /**
   * Reports 'spark.dynamicAllocation.maxExecutors' being capped to the size of the target cluster
   * from the enforced 'spark.executor.instances'.
   *
   * @param clusterSize the size of the target cluster, the enforced 'spark.executor.instances'
   * @param maxExecutors the new maxExecutors: the size of the target cluster, or the starting
   *                     count of an enforced or preserved minExecutors or initialExecutors above it
   */
  def commentForMaxExecutorsFromTargetCluster(clusterSize: Int, maxExecutors: Int): String = {
    val comment = if (maxExecutors == clusterSize) {
      s"""
         |Set 'spark.dynamicAllocation.maxExecutors' to $clusterSize, the size of the target
         |cluster from the enforced 'spark.executor.instances'.
         |"""
    } else {
      s"""
         |Set 'spark.dynamicAllocation.maxExecutors' to $maxExecutors, the starting executor count
         |max(minExecutors, initialExecutors) of the enforced and preserved properties, which is
         |above the size of the target cluster from the enforced 'spark.executor.instances'
         |($clusterSize).
         |"""
    }
    comment.stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def commentForEnforcedExecutorInstancesWithDynamicAllocation(
      clusterSize: Int, startingCount: Int): String = {
    s"""
       |Replaced the enforced 'spark.executor.instances' of $clusterSize (the size of the target
       |cluster) with the starting executor count of $startingCount, since dynamic allocation is
       |enabled.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def commentForClusterSizedToMaxExecutors(fromExecutors: Int, toExecutors: Int): String = {
    s"""
       |Sized the recommended cluster from $fromExecutors down to $toExecutors executors, the
       |'spark.dynamicAllocation.maxExecutors' the application can reach. A larger cluster would
       |stay partly idle for the whole run.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def commentForClusterSizedToStartingExecutors(fromExecutors: Int, toExecutors: Int): String = {
    s"""
       |Sized the recommended cluster from $fromExecutors up to $toExecutors executors, the number
       |of executors the application starts with under dynamic allocation.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def commentForUnenforceableDynamicAllocationInvariant(properties: Seq[String]): String = {
    s"""
       |Could not enforce minExecutors <= initialExecutors <= maxExecutors because
       |${properties.mkString(", ")} cannot be changed (enforced, preserved or excluded in the
       |target cluster). Spark rejects a configuration that violates this, so update the target
       |cluster to make these properties consistent.
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }

  def commentForStartingExecutorCount(properties: Seq[String], startingCount: Int): String = {
    s"""
       |Set ${properties.map(p => s"'$p'").mkString(" and ")} to $startingCount,
       |the number of executors Spark starts with under dynamic allocation:
       |max(minExecutors, initialExecutors, executor.instances).
       |""".stripMargin.trim.replaceAll("\n", "\n  ")
  }
}

/**
 * Trait providing default comments for missing or recommended Spark properties,
 * using values from the provided tuning configuration.
 * Class mixing in this trait must provide a `tuningConfigs` instance.
 */
trait AutoTunerCommentsWithTuningConfigs {
  /** Type of config provider - defined by subclasses */
  type ConfigProviderType <: TuningConfigProvider
  val configProvider: ConfigProviderType

  /**
   * Helper function to generate a comment for a missing property.
   */
  private def generateMissingComment(property: String, recommendation: String): String = {
    s"'$property' should be set to $recommendation."
  }

  // scalastyle:off line.size.limit
  protected val commentsForMissingMemoryProps: Map[String, String] = Map(
    "spark.executor.memory" ->
      generateMissingComment("spark.executor.memory",
        s"${configProvider.getEntry("HEAP_PER_CORE").getDefault}/core"),
    "spark.rapids.memory.pinnedPool.size" ->
      generateMissingComment("spark.rapids.memory.pinnedPool.size",
        configProvider.getEntry("PINNED_MEMORY").getDefault))

  protected val commentsForMissingProps: Map[String, String] = Map(
    SparkTaskSlotModel.Properties.ExecutorCores ->
      // TODO: This could be extended later to be platform specific.
      generateMissingComment(SparkTaskSlotModel.Properties.ExecutorCores,
        configProvider.getEntry("CORES_PER_EXECUTOR").getDefault),
    "spark.executor.instances" ->
      generateMissingComment("spark.executor.instances",
        "(cpuCoresPerNode * numWorkers) / 'spark.executor.cores'"),
    SparkTaskSlotModel.Properties.TaskGpuAmount ->
      generateMissingComment(SparkTaskSlotModel.Properties.TaskGpuAmount,
        configProvider.getEntry("TASK_GPU_RESOURCE_AMT").getDefault),
    "spark.rapids.sql.enabled" ->
      "'spark.rapids.sql.enabled' should be true to enable SQL operations on the GPU.",
    "spark.sql.adaptive.enabled" ->
      "'spark.sql.adaptive.enabled' should be enabled for better performance."
  ) ++ commentsForMissingMemoryProps
  // scalastyle:off line.size.limit
}
