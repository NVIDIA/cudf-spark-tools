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

package com.nvidia.spark.rapids.tool.tuning.plugins.iceberg

import com.nvidia.spark.rapids.tool.planparser.iceberg.IcebergHelper
import com.nvidia.spark.rapids.tool.tuning.AutoTuner
import com.nvidia.spark.rapids.tool.tuning.plugins.BaseTuningRule

import org.apache.spark.network.util.ByteUnit
import org.apache.spark.sql.rapids.tool.ToolUtils

/**
 * Checks session support, history sizing and plugin overrides in order.
 * If the scans share a split target, scales it using the largest task input.
 */
class IcebergSplitSizeRule extends BaseTuningRule {
  private val icebergJar =
    ("""(?:org\.apache\.iceberg_)?iceberg-""" +
      """(?:spark-runtime-\d+\.\d+_\d+\.\d+-)?(\d+\.\d+\.\d+(?:-\S+)?)\.jar""").r

  override def apply(tuner: AutoTuner): Unit = {
    val key = IcebergHelper.CONF_ICEBERG_SPLIT_SIZE
    val scans = tuner.appInfoProvider.scanInputs.iceberg
    if (scans.isEmpty || tuner.ignoreRecommendation(key)) {
      return
    }

    val versions = tuner.appInfoProvider.getClassPathEntries.keysIterator
      .map(path => new java.io.File(path).getName)
      .collect { case icebergJar(version) => version }.toSet
    val properties = tuner.appInfoProvider.getAllProperties
    // TODO: Resolve spark.cudf and spark.rapids aliases consistently across Tools.
    def historySetting(name: String): Option[String] =
      properties.get(s"spark.cudf.sql.history.$name")
        .orElse(properties.get(s"spark.rapids.sql.history.$name")).map(_.trim)

    val historyEnabled = historySetting("scanSplit.enabled").exists(_.equalsIgnoreCase("true")) &&
      historySetting("metrics.provider").exists(p => p.nonEmpty && !p.equalsIgnoreCase("none"))

    // Shortcut: a scan that reports its split target is treated as supporting the session setting.
    // Custom builds can add both features without changing the Iceberg version.
    // Use the version alone once a stock release ships both features.
    val versionSupported = versions.size == 1 &&
      ToolUtils.compareVersions(versions.head, "1.12.0").exists(_ >= 0)
    if (!versionSupported && !scans.forall(_.hasEffectiveSplit)) {
      val reason = if (versions.size == 1) {
        "The session split setting requires Iceberg 1.12.0 or later."
      } else {
        "Could not verify Iceberg session split support."
      }
      tuner.appendComment(key, reason)
    } else if (historyEnabled) {
      tuner.appendComment(key, "History-based scan sizing is enabled and may override the " +
        "Iceberg split size.")
    } else if (properties.keys.exists(k =>
        (k.startsWith("spark.rapids.iceberg.") || k.startsWith("spark.cudf.iceberg.")) &&
          k.endsWith(".read-split-target-size"))) {
      tuner.appendComment(key, "A plugin read override may take precedence over the " +
        "Iceberg split size.")
    } else {
      scans.map(_.split).distinct match {
        case Seq(Some(current)) =>
          // Iceberg parses a decimal byte count and rejects Spark memory suffixes.
          tuner.scaledScanSize(current, scans.map(_.bytes).max.toDouble, ByteUnit.BYTE)
            .filter(size => size > 0 && size != current).foreach { size =>
              tuner.appendRecommendation(key, size)
              if (tuner.recommendations.get(key)
                  .exists(tuner.shouldIncludeInFinalRecommendations)) {
                if (!versionSupported) {
                  tuner.appendComment(key, "This Iceberg build reports its split target, so the " +
                    "session split setting is assumed to work. Confirm it before relying " +
                    "on this value.")
                }
                if (scans.exists(_.metricOnly)) {
                  tuner.appendComment(key, "A fixed split bypasses adaptive sizing. " +
                    "Read options take priority.")
                }
              }
            }
        case _ =>
          tuner.appendComment(key, "No single reliable Iceberg split target was available.")
      }
    }
  }
}
