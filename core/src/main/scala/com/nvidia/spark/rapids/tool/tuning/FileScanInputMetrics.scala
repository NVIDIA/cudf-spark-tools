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

import scala.util.Try

import com.nvidia.spark.rapids.tool.planparser.iceberg.IcebergHelper
import com.nvidia.spark.rapids.tool.profiling.{DataSourceProfileResult,
  StageAggTaskMetricsProfileResult}

import org.apache.spark.sql.rapids.tool.AppBase
import org.apache.spark.sql.rapids.tool.plangraph.ToolsPlanGraph

private[tool] object FileScanInputMetrics {
  private val cachePlanNodes = Seq("InMemoryTableScan", "InMemoryRelation")

  def latestPlanGraph(
      appInfo: AppBase,
      sqlId: Long,
      version: Int): Option[ToolsPlanGraph] = {
    appInfo.sqlManager.applyToPlanModel(sqlId) { planModel =>
      if (planModel.plan.version == version) {
        Try(planModel.getToolsPlanGraph).toOption
      } else {
        None
      }
    }.flatten
  }

  case class IcebergInput(
      bytes: Long,
      split: Option[Long],
      metricOnly: Boolean,
      hasEffectiveSplit: Boolean = false)
  case class Inputs(fileMax: Option[Double], iceberg: Seq[IcebergInput], icebergStages: Set[Long])

  def icebergInput(app: AppBase, sqlId: Long, metric: Option[Long], bytes: Long): IcebergInput = {
    val session = app.sqlIdToInfo.get(sqlId)
      .flatMap(_.modifiedConfigs.get(IcebergHelper.CONF_ICEBERG_SPLIT_SIZE))
      .orElse(app.initialIcebergSplit)
    val configured = session.flatMap(s => Try(s.toLong).toOption).filter(_ > 0)
    // Runtime filtering can lower or clear the target. The last update wins.
    val effective = metric.flatMap { id =>
      app.driverAccumMap.get(id).flatMap(_.reverseIterator.find(_.sqlID == sqlId))
        .map(_.value).filter(_ > 0)
    }
    val split = if (metric.isDefined) {
      effective.filter(v => session.isEmpty || configured.contains(v))
    } else {
      configured
    }
    IcebergInput(bytes, split, session.isEmpty && effective.isDefined, effective.isDefined)
  }

  def collect(
      dataSources: Seq[DataSourceProfileResult],
      stageMetrics: Seq[StageAggTaskMetricsProfileResult],
      planGraphForSqlVersion: (Long, Int) => Option[ToolsPlanGraph],
      app: AppBase): Inputs = {
    val inputs = stageMetrics.iterator.filter(_.inputBytesReadMax > 0)
      .map(m => m.id -> m.inputBytesReadMax).toMap
    val scans = for {
      ds <- dataSources if ds.fromFinalPlan
      graph <- planGraphForSqlVersion(ds.sqlID, ds.version).toSeq
      stage <- graph.getNodeStageRawAssignment(ds.nodeId).toSeq
      ids = graph.getStageNodesByRawAssignment(stage)
      nodes = graph.allNodes.filter(n => ids.contains(n.id))
      node <- nodes.find(_.id == ds.nodeId)
      if !nodes.exists(n => Seq(n.name, n.desc).exists(text =>
        Option(text).exists(t => cachePlanNodes.exists(t.contains))))
    } yield {
      val metrics = node.metrics.filter(m =>
        Option(m.metricType).exists(_.startsWith("v2Custom_org.apache.iceberg.")))
      val iceberg = metrics.nonEmpty || "Iceberg".equalsIgnoreCase(ds.format) ||
        "gpuIceberg".equalsIgnoreCase(ds.format)
      val metric = metrics.find(_.metricType.endsWith(".metrics.EffectiveSplitTargetSize"))
      (stage.toLong, iceberg, ds.sqlID, metric.map(_.accumulatorId))
    }

    val icebergStages = scans.collect { case (id, true, _, _) => id }.toSet
    val fileStages = scans.collect { case (id, false, _, _) => id }.toSet
    val fileMax = (fileStages -- icebergStages).iterator.flatMap(inputs.get)
      .reduceOption(_ max _).map(_.toDouble)
    val iceberg = scans.collect {
      case (id, true, sqlId, metric) if inputs.contains(id) =>
        // A shared stage reports one input size for both readers.
        if (fileStages.contains(id)) IcebergInput(inputs(id), None, metricOnly = false)
        else icebergInput(app, sqlId, metric, inputs(id))
    }
    Inputs(fileMax, iceberg, icebergStages)
  }
}
