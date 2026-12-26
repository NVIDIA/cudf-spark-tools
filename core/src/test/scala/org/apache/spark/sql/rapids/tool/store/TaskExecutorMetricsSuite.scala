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

package org.apache.spark.sql.rapids.tool.store

import com.nvidia.spark.rapids.tool.views.ExecutorMetricsView
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{Success, TaskState}
import org.apache.spark.executor.{ExecutorMetrics, TaskMetrics}
import org.apache.spark.scheduler.{SparkListenerEvent, SparkListenerExecutorRemoved, SparkListenerTaskEnd, TaskInfo, TaskLocality}
import org.apache.spark.sql.rapids.tool.{AppBase, EventProcessorBase}

class TaskExecutorMetricsSuite extends AnyFunSuite {
  private class TestApp extends AppBase(None, None) {
    override def processEvent(event: SparkListenerEvent): Boolean = false
  }

  private def task(id: Long, executor: String, metrics: ExecutorMetrics): SparkListenerTaskEnd = {
    val info = new TaskInfo(id, 0, 0, 0, 10L, executor, "worker", TaskLocality.PROCESS_LOCAL,
      speculative = false)
    info.markFinished(TaskState.FINISHED, 50L)
    SparkListenerTaskEnd(1, 0, "ResultTask", Success, info, metrics, TaskMetrics.empty)
  }

  test("report per-executor peaks from task ends and retain registration times") {
    val app = new TestApp()
    val processor = new EventProcessorBase[TestApp](app) {}
    val executor = app.getOrCreateExecutor("1", 5L)
    executor.maxMemory = 999L
    processor.processAnyEvent(task(0, "1", new ExecutorMetrics(Map(
      "JVMHeapMemory" -> 100L, "ProcessTreePythonRSSMemory" -> 20L))))
    processor.processAnyEvent(task(1, "1", new ExecutorMetrics(Map(
      "JVMHeapMemory" -> 75L, "ProcessTreePythonRSSMemory" -> 80L))))
    processor.processAnyEvent(SparkListenerExecutorRemoved(60L, "1", "finished"))
    app.getOrCreateExecutor("2", 12L)

    val rows = ExecutorMetricsView.rows(app).map { row =>
      row.outputHeaders.zip(row.convertToSeq()).toMap
    }
    assert(rows.map(_("executorId")) == Seq("1", "2"))
    assert(rows.head("addTime") == "5")
    assert(rows.head("removeTime") == "60")
    assert(rows.head("endedTasks") == "2")
    assert(rows.head("JVMHeapMemory") == "100")
    assert(rows.head("ProcessTreePythonRSSMemory") == "80")
    assert(rows.last("endedTasks") == "0")
    assert(rows.last("JVMHeapMemory").isEmpty)
  }

  test("partial logs keep task samples without counting extra executors in cluster sizing") {
    val app = new TestApp()
    val processor = new EventProcessorBase[TestApp](app) {}
    processor.processAnyEvent(task(1, "3", new ExecutorMetrics(Map("DirectPoolMemory" -> 42L))))
    assert(app.executorIdToInfo.isEmpty)
    assert(ExecutorMetricsView.rows(app).size == 1)
    val registered = app.getOrCreateExecutor("3", 100L)
    assert(registered.addTime == 100L)
    assert(registered.peakMetrics.getMetricValue("DirectPoolMemory") == 42L)
    assert(ExecutorMetricsView.rows(app).size == 1)
  }
}
