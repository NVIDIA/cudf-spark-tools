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

import com.nvidia.spark.rapids.tool.GpuDevice

private[tuning] object DataprocServerlessTuning {
  // Per executor, including the memory overhead reserved by the service. Do not interpolate
  // between shapes: 24, 48 and 96 cores have multiple GPUs.
  // https://docs.cloud.google.com/managed-spark/docs/guides/gpus-serverless
  private val l4LimitsMB = Map(4 -> 13384L, 8 -> 26768L, 12 -> 40152L, 16 -> 53536L,
    24 -> 113072L, 48 -> 160608L, 96 -> 321216L)

  case class MemoryBudget(totalMB: Long, overheadFactor: BigDecimal) {
    // Spark adds off-heap and explicit PySpark reservations to the container request.
    // Floor the heap so even rounding overhead up fits in the remaining space.
    def maxHeapMB(reservedMB: Long): Long =
      ((BigDecimal(totalMB) - reservedMB) / (1 + overheadFactor)).toLong

    // Budget pools only against whole MiB the service assigns for this heap.
    def overheadMB(heapMB: Long): Long = (overheadFactor * heapMB).toLong
  }

  private val tierKeys = for {
    role <- Seq("driver", "executor")
    resource <- Seq("compute.tier", "disk.tier")
  } yield s"spark.dataproc.$role.$resource"

  private val classKeys = for {
    role <- Seq("driver", "executor")
    resource <- Seq("compute.class", "storage.class")
  } yield s"spark.dataproc.$role.$resource"

  // The event log records the Apache Spark version, not the Dataproc runtime version.
  // Only infer families with a known mapping in the Serverless component tables.
  // https://docs.cloud.google.com/managed-spark/docs/concepts/versions/serverless-versions
  private val Spark35 = """3\.5\.\d+""".r // Serverless 2.2 and 2.3
  private val Spark40 = """4\.0\.\d+""".r // Serverless 3.0
  private val Spark42 = """4\.2\.\d+""".r // Serverless 4.0
}

/** Submission constraints for profiling an existing Dataproc Serverless GPU application. */
private[tuning] class DataprocServerlessTuning(
    sparkVersion: Option[String],
    property: String => Option[String],
    device: GpuDevice) {
  import DataprocServerlessTuning._

  private def has(key: String): Boolean = property(key).isDefined

  // https://docs.cloud.google.com/managed-spark/docs/concepts/spark-properties-serverless
  // Google documents tier keys through 3.0. If a 3.0 deployment already reports class
  // properties, complete that family without mixing it with tier keys.
  def recommendResources(tuner: AutoTuner): Unit = {
    val usesClasses = classKeys.exists(has)
    val usesTiers = tierKeys.exists(has)
    sparkVersion.getOrElse("") match {
      case Spark42() =>
        tuner.appendComment("For Dataproc Serverless 4.0, set dataproc.tier=premium " +
          "when submitting the GPU workload.")
      case Spark40() if usesClasses && !usesTiers =>
        classKeys.foreach(tuner.appendRecommendation(_, "performance"))
      case Spark35() | Spark40() if !usesClasses =>
        tierKeys.foreach(tuner.appendRecommendation(_, "premium"))
        tuner.appendComment("Check the premium driver and executor disk sizes for your " +
          "Dataproc Serverless GPU configuration before submission.")
      case _ =>
        tuner.appendComment("Could not identify a single Dataproc Serverless resource " +
          "configuration. Verify the runtime and GPU tier before submission.")
    }
  }

  def memoryBudget(cores: Int): Option[MemoryBudget] = {
    val accelerator = property("spark.dataproc.executor.resource.accelerator.type")
      .getOrElse(device.toString)
    val totalMB = accelerator match {
      case "l4" => l4LimitsMB.get(cores)
      case "a100-40" if cores == 12 => Some(78040L)
      case "a100-80" if cores == 12 => Some(165080L)
      case _ => None
    }
    // PySpark reserves 40% of heap, other batches reserve 10%. Event logs do not always
    // identify the language, so leave room for PySpark unless a JVM workload is confirmed.
    val defaultFactor = property("spark.kubernetes.resource.type") match {
      case Some("java") | Some("scala") => BigDecimal("0.1")
      case _ => BigDecimal("0.4")
    }
    val factor = sparkVersion.getOrElse("") match {
      case Spark42() => property("spark.executor.memoryOverheadFactor")
        .flatMap(value => Try(value.toDouble).toOption)
        .filter(value => value > 0 && value <= 1)
        .map(BigDecimal.decimal).getOrElse(defaultFactor)
      case _ => defaultFactor
    }
    totalMB.map(MemoryBudget(_, factor))
  }
}
