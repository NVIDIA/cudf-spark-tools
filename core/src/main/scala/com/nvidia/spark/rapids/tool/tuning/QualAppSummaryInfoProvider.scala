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

import com.nvidia.spark.rapids.tool.AppSummaryInfoBaseProvider
import com.nvidia.spark.rapids.tool.analysis.{AggRawMetricsResult, AppSQLPlanAnalyzer}
import com.nvidia.spark.rapids.tool.profiling.{DataSourceProfileResult, PySparkMemoryEvidence, ShuffleInputProvenance, ShuffleStageInputAnalysis}

import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.tool.plangraph.ToolsPlanGraph
import org.apache.spark.sql.rapids.tool.qualification.{QualificationAppInfo, QualificationSummaryInfo}
import org.apache.spark.sql.rapids.tool.util.SparkRuntime

/**
 * Implementation of AppInfoPropertyGetter to wrap the output of the Qualification analysis.
 * @param appInfo the main QualificationAppInfo object representing the CPU application.
 * @param appAggStats optional stats aggregate is included here for future improvement as we may
 *                    need to feed the autotuner with values from the aggregates.
 * @param rawAggMetrics the raw profiler aggregation metrics
 * @param dsInfo Data source information
 * @param sqlAnalyzer the SQL plan analyzer already created for this application. It is reused
 *                    rather than rebuilt so the SQL plans are traversed only once.
 */
class QualAppSummaryInfoProvider(
    val appInfo: QualificationAppInfo,
    val appAggStats: Option[QualificationSummaryInfo],
    val rawAggMetrics: AggRawMetricsResult,
    val dsInfo: Seq[DataSourceProfileResult],
    val sqlAnalyzer: Option[AppSQLPlanAnalyzer] = None)
  extends AppSummaryInfoBaseProvider with Logging {
  // Group data source info by location for distinct location calculations.
  // TODO: Should We only consider data sources from the final plan?
  //       And also drop the location is unknown.
  //      dsInfo.filter(_.fromFinalPlan)
  private lazy val distinctLocations = dsInfo.groupBy(_.location)

  override def isAppInfoAvailable = true
  override def getSourceSparkRuntime: Option[SparkRuntime.SparkRuntime] =
    Option(appInfo).map(_.getSparkRuntime)
  private def findPropertyInternal(
      key: String, props: collection.Map[String, String]): Option[String] = {
    props.get(key)
  }

  override def getAllProperties: Map[String, String] = {
    appInfo.sparkProperties
  }

  override def getSparkProperty(propKey: String): Option[String] = {
    findPropertyInternal(propKey, appInfo.sparkProperties)
  }

  override def getRapidsProperty(propKey: String): Option[String] = {
    getSparkProperty(propKey)
  }

  override def getSystemProperty(propKey: String): Option[String] = {
    findPropertyInternal(propKey, appInfo.systemProperties)
  }

  override def getSparkVersion: Option[String] = {
    Option(appInfo.sparkVersion)
  }

  override def hasSqlCacheEvidence: Boolean = appInfo.hasSqlCacheEvidence

  def getAppID: String = appInfo.appId

  override def getJvmGCFractions: Seq[Double] = {
    rawAggMetrics.sqlAggs.map {
      taskMetrics => taskMetrics.jvmGCTimeSum * 1.0 / taskMetrics.executorCPUTimeSum
    }
  }

  override def getSpilledMetrics: Seq[Long] = {
    rawAggMetrics.sqlAggs.map { task =>
      task.diskBytesSpilledSum + task.memoryBytesSpilledSum
    }
  }

  // Return shuffle stage(Id)s which have positive spilling metrics
  // The heuristics below assume that these are CPU event logs and just look at the
  // size of memory bytes spilled.
  override def getShuffleStagesWithPosSpilling: Set[Long] = {
    // TODO:Should not this be same as SingleAppSummaryInfoProvider.getShuffleStagesWithPosSpilling?
    rawAggMetrics.stageAggs.collect { case row
      if row.srTotalBytesReadSum + row.swBytesWrittenSum > 0 &&
      row.diskBytesSpilledSum > 0 => row.id
    }.toSet
  }

  override def getShuffleSkewStages: Set[Long] = {
    rawAggMetrics.taskShuffleSkew.map { row => row.stageId }.toSet
  }

  protected[tool] def planGraphForSqlVersion(
      sqlId: Long, version: Int): Option[ToolsPlanGraph] = {
    FileScanInputMetrics.latestPlanGraph(appInfo, sqlId, version)
  }

  override lazy val getMaxFileScanInput: Option[Double] = {
    FileScanInputMetrics.maxInputBytes(
      dsInfo, rawAggMetrics.stageAggs, planGraphForSqlVersion)
  }

  override lazy val getParquetFileScanInputP95: Option[Long] = {
    val finalScans = dsInfo.filter(_.fromFinalPlan)
    if (finalScans.isEmpty || finalScans.exists(scan => !scan.format.equalsIgnoreCase("parquet")) ||
        appInfo.stageManager.getFailedStages.nonEmpty) {
      None
    } else {
      val inputSizes = FileScanInputMetrics.candidateStageIds(finalScans, planGraphForSqlVersion)
        .iterator.flatMap { stage =>
          appInfo.taskManager.getAllTasksStageAttempt(stage.toInt).iterator
            .filter(task => task.successful && !task.speculative && task.input_bytesRead > 0)
            .map(_.input_bytesRead)
        }.toArray
      if (inputSizes.length >= 20) {
        java.util.Arrays.sort(inputSizes)
        Some(inputSizes(math.ceil(inputSizes.length * 0.95).toInt - 1))
      } else {
        None
      }
    }
  }

  // Rapids Jar will be empty since CPU event logs are used here
  override def getRapidsJars: Seq[String] = {
    Seq.empty
  }

  override def getDistinctLocationPct: Double = {
      100.0 * distinctLocations.size / dsInfo.size
    }

  override def getRedundantReadSize: Long = {
    distinctLocations
      .filter { case (_, objects) =>
        objects.size > 1 && objects.exists(_.format.contains("Parquet"))
      }
      .iterator
      .map { case (k, v) => k -> v.map(_.data_size).sum }
      .toMap
      .values
      .sum
  }

  override def getMeanInput: Double = {
    if (rawAggMetrics.ioAggs.nonEmpty) {
      rawAggMetrics.ioAggs.map(_.inputBytesReadSum).sum * 1.0 / rawAggMetrics.ioAggs.size
    } else {
      0.0
    }
  }

  override def getMeanShuffleRead: Double = {
    if (rawAggMetrics.ioAggs.nonEmpty) {
      rawAggMetrics.ioAggs.map(_.srTotalBytesReadSum).sum * 1.0 / rawAggMetrics.ioAggs.size
    } else {
      0.0
    }
  }

  override def getLargestCpuShuffleReadPerExecutor(
      targetExecutors: Int, executorTaskSlots: Int): Option[(Long, Double)] = {
    if (appInfo.gpuMode || appInfo.stageManager.getFailedStages.nonEmpty) {
      None
    } else {
      rawAggMetrics.stageAggs.iterator
        .filter(row => row.numTasks >= targetExecutors && row.srTotalBytesReadSum > 0 &&
          row.duration.exists(_ > 0))
        .map { row =>
          val evenShare = row.srTotalBytesReadSum.toDouble / targetExecutors
          val taskReads = appInfo.taskManager.getAllTasksStageAttempt(row.id.toInt).iterator
            .filter(task => task.successful && !task.speculative)
            .map(_.sr_totalBytesRead).toArray
          val estimate = if (taskReads.length >= 20) {
            // The upper tail can matter even when the stage-wide share fits. Use a sampled
            // task wave bounded by the total observed bytes, not an allocation prediction.
            java.util.Arrays.sort(taskReads)
            val p95 = taskReads(math.ceil(taskReads.length * 0.95).toInt - 1)
            val slots = math.min(executorTaskSlots, math.ceil(
              row.numTasks.toDouble / targetExecutors).toInt)
            math.max(evenShare, math.min(row.srTotalBytesReadSum.toDouble, p95.toDouble * slots))
          } else {
            evenShare
          }
          (row.id, estimate)
        }
        .reduceOption { (left, right) => if (left._2 >= right._2) left else right }
    }
  }

  override def getClassPathEntries: Map[String, String] = {
    appInfo.classpathEntries
  }

  /**
   * CPU event logs expose regular Exchange data sizes, so the GPU input is estimated from them.
   * Without an analyzer there is no evidence at all, which fails closed.
   */
  override def getShuffleStageInputAnalysis: ShuffleStageInputAnalysis = {
    sqlAnalyzer
      .map(_.shuffleStageInputAnalysis)
      .getOrElse(ShuffleStageInputAnalysis.empty(ShuffleInputProvenance.Estimated))
  }

  override def getPySparkMemoryEvidence: Seq[PySparkMemoryEvidence] = {
    PySparkMemoryEvidence.fromApp(appInfo)
  }
}
