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

import com.nvidia.spark.rapids.tool.{L4Gpu, PlatformFactory, PlatformNames, ToolTestUtils}
import com.nvidia.spark.rapids.tool.profiling.PySparkMemoryEvidence
import com.nvidia.spark.rapids.tool.tuning.config.TuningConfigEntry

class DataprocServerlessTuningSuite extends ProfilingAutoTunerSuiteBase {

  private val accelerator = "spark.dataproc.executor.resource.accelerator.type"
  private val heap = "spark.executor.memory"
  private val overhead = "spark.executor.memoryOverhead"
  private val pinned = "spark.rapids.memory.pinnedPool.size"
  private val shuffle = "spark.sql.shuffle.partitions"

  private def runProfile(
      version: Option[String],
      extra: Map[String, String] = Map.empty,
      platformName: String = PlatformNames.DATAPROC_SL,
      enforced: Map[String, String] = Map.empty,
      evidence: Seq[PySparkMemoryEvidence] = Seq.empty): (Map[String, String], Seq[String]) = {
    val props = mutable.LinkedHashMap(
      "spark.executor.cores" -> "8",
      "spark.executor.instances" -> "4",
      "spark.executor.resource.gpu.amount" -> "1",
      "spark.plugins" -> "com.nvidia.spark.SQLPlugin",
      heap -> "16g", overhead -> "6500m", shuffle -> "1000") ++ extra
    val info = getMockInfoProvider(0, Seq(1024L), Seq(0.0), props, version,
      shuffleStagesWithPosSpilling = Set(1L), pySparkMemoryEvidence = evidence)
    val target = ToolTestUtils.buildTargetClusterInfo(
      cpuCores = Some(16), memoryGB = Some(64L), gpuCount = Some(1),
      gpuDevice = Some("l4"), enforcedSparkProperties = enforced)
    val platform = PlatformFactory.createInstance(platformName, Some(target))
    configureEventLogClusterInfoForTest(platform, numCores = 8, sparkProperties = props.toMap)
    val config = ToolTestUtils.buildTuningConfigs(default = List(
      TuningConfigEntry(name = "HEAP_PER_CORE", default = "3g")))
    val tuner = buildAutoTunerForTests(info, platform, Some(Kubernetes), Some(config))
    val (results, comments) = tuner.getRecommendedProperties()
    (tuner.combineSparkProperties(results).map(p => p.property -> p.value).toMap,
      comments.map(_.comment))
  }

  test("Serverless 2.3 and 3.0 use premium tiers and bound heap at the target L4 shape") {
    Seq("3.5.3", "4.0.2").foreach { version =>
      val (props, comments) = runProfile(Some(version),
        Map("spark.sql.adaptive.coalescePartitions.initialPartitionNum" -> "900"))
      Seq("driver", "executor").foreach { role =>
        assert(props(s"spark.dataproc.$role.compute.tier") == "premium")
        assert(props(s"spark.dataproc.$role.disk.tier") == "premium")
      }
      assert(props("spark.executor.cores") == "16")
      assert(props(heap) == "38240m")
      assert(!props.contains(overhead))
      assert(props(shuffle) == "1000")
      assert(props("spark.sql.adaptive.coalescePartitions.initialPartitionNum") == "900")
      assert(comments.exists(_.contains("53536 MB")))
      assert(comments.exists(_.contains("cohort")))
    }
  }

  test("complete the class properties reported by a 3.0 deployment without mixing tiers") {
    val (props, _) = runProfile(Some("4.0.1"),
      Map("spark.dataproc.driver.compute.class" -> "performance"))
    Seq("driver", "executor").foreach { role =>
      assert(props(s"spark.dataproc.$role.compute.class") == "performance")
      assert(props(s"spark.dataproc.$role.storage.class") == "performance")
    }
    assert(!props.keys.exists(_.endsWith(".tier")))
  }

  test("Serverless 4.0 uses submission tier and its configured overhead factor") {
    val (props, comments) = runProfile(Some("4.2.0"),
      Map("spark.executor.memoryOverheadFactor" -> "0.6"))
    assert(!props.keys.exists(_.endsWith(".tier")))
    assert(props(heap) == "33460m")
    assert(comments.exists(_.contains("dataproc.tier=premium")))
  }

  test("size the pinned and spill pools against the overhead assigned to a smaller heap") {
    val (props, _) = runProfile(Some("4.0.2"), enforced = Map(heap -> "16g"))
    assert(props(heap) == "16g")
    assert(!props.contains(overhead))
    // Of the 6553 whole MiB assigned to overhead, reserve 10% of the heap for the JVM.
    assert(props(pinned) == "2457m")
  }

  test("subtract off-heap and PySpark reservations before applying the service factor") {
    val offHeap = Map("spark.executor.memoryOverheadFactor" -> "0.6",
      "spark.memory.offHeap.enabled" -> "true", "spark.memory.offHeap.size" -> "8g")
    val (props, _) = runProfile(Some("4.2.0"), offHeap)
    assert(props(heap) == "28340m")
    val (withPython, _) = runProfile(Some("4.2.0"),
      offHeap + ("spark.executor.pyspark.memory" -> "2g"))
    assert(withPython(heap) == "27060m")
    assert(!withPython.contains(overhead))
  }

  test("keep the assigned pools covered when PySpark needs more memory") {
    val python = "spark.executor.pyspark.memory"
    val (props, comments) = runProfile(Some("4.2.0"), Map(python -> "2g"),
      evidence = Seq(PySparkMemoryEvidence(1, 0, Seq(5L * 1024 * 1024 * 1024))))
    assert(props(python) == "2g")
    assert(props(heap) == "36777m")
    assert(comments.exists(_.contains("managed-overhead")))
  }

  test("do not confuse Apache Spark 3.0 or unknown versions with a Serverless version") {
    Seq(Some("3.0.0"), Some("4.10.1"), None).foreach { version =>
      val (props, comments) = runProfile(version)
      assert(!props.keys.exists(_.endsWith(".tier")))
      assert(comments.exists(_.contains("Verify the runtime")))
    }
  }

  test("check all documented GPU budgets and reject unsupported shapes") {
    def policy(device: String) = new DataprocServerlessTuning(Some("4.0.1"),
      Map(accelerator -> device).get, L4Gpu)
    val limits = Seq(4 -> 13384L, 8 -> 26768L, 12 -> 40152L, 16 -> 53536L,
      24 -> 113072L, 48 -> 160608L, 96 -> 321216L)
    limits.foreach { case (cores, limit) =>
      val budget = policy("l4").memoryBudget(cores).get
      assert(budget.totalMB == limit)
      assert(budget.maxHeapMB(0L) * 14 <= limit * 10)
      assert((budget.maxHeapMB(0L) + 1) * 14 > limit * 10)
    }
    assert(policy("a100-40").memoryBudget(12).get.totalMB == 78040L)
    assert(policy("a100-80").memoryBudget(12).get.totalMB == 165080L)
    assert(policy("a100-80").memoryBudget(16).isEmpty)
    assert(policy("l4").memoryBudget(32).isEmpty)
    assert(policy("unknown").memoryBudget(4).isEmpty)
  }

  test("warn when automatic JVM overhead leaves no room for GPU pools") {
    val (props, comments) = runProfile(Some("4.0.2"),
      Map("spark.kubernetes.resource.type" -> "java"))
    assert(!props.contains(overhead))
    assert(props(pinned) == "[FILL_IN_VALUE]")
    assert(comments.exists(_.contains("pinned and spill pools require")))
  }

  test("keep user-enforced heap and shuffle counts below the limits") {
    val (props, comments) = runProfile(Some("3.5.3"),
      enforced = Map(heap -> "24g", shuffle -> "500"))
    assert(props(heap) == "24g")
    assert(props(shuffle) == "500")
    assert(!comments.exists(_.contains("cohort")))
  }

  test("warn about an enforced heap over the limit and omit managed overhead") {
    val (props, comments) = runProfile(Some("4.0.2"),
      enforced = Map(heap -> "48g", overhead -> "6g"))
    assert(props(heap) == "48g")
    assert(!props.contains(overhead))
    assert(comments.exists(_.contains("38240m")))
    assert(comments.exists(_.contains("Omitting 'spark.executor.memoryOverhead'")))
  }

  test("avoid specifying memory together with a managed memory shape") {
    val (props, _) = runProfile(Some("4.2.0"),
      Map("spark.dataproc.executor.memory.shape" -> "highmem"))
    assert(!props.contains(heap))
    assert(!props.contains(overhead))
    assert(!props.contains(pinned))
  }

  test("do not recommend an L4 heap for an unsupported accelerator") {
    val (props, comments) = runProfile(Some("4.0.2"), Map(accelerator -> "unknown"))
    assert(props(heap) == "16g")
    assert(comments.exists(_.contains("No supported GPU memory limit")))
  }

  test("classic Dataproc retains its own overhead and shuffle recommendations") {
    val (props, _) = runProfile(Some("3.5.3"), platformName = PlatformNames.DATAPROC)
    assert(!props.keys.exists(_.endsWith(".tier")))
    assert(props.contains(overhead))
    assert(props(shuffle).toInt > 1000)
  }
}
