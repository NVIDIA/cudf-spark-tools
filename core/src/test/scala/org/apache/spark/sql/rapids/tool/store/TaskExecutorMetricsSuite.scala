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

import org.apache.spark.{Success, TaskEndReason, TaskKilled, TaskResultLost, TaskState}
import org.apache.spark.executor.{ExecutorMetrics, TaskMetrics}
import org.apache.spark.scheduler.{SparkListenerEvent, SparkListenerExecutorAdded, SparkListenerExecutorRemoved, SparkListenerTaskEnd, TaskInfo, TaskLocality}
import org.apache.spark.scheduler.cluster.ExecutorInfo
import org.apache.spark.sql.rapids.tool.{AppBase, EventProcessorBase}

class TaskExecutorMetricsSuite extends AnyFunSuite {
  private class TestApp extends AppBase(None, None) {
    override def processEvent(event: SparkListenerEvent): Boolean = false
  }

  private def added(id: String, time: Long): SparkListenerExecutorAdded = {
    SparkListenerExecutorAdded(time, id, new ExecutorInfo("worker", 4, Map.empty))
  }

  private def task(
      id: Long,
      executor: String,
      metrics: ExecutorMetrics,
      reason: TaskEndReason = Success): SparkListenerTaskEnd = {
    val info = new TaskInfo(id, 0, 0, 0, 10L, executor, "worker", TaskLocality.PROCESS_LOCAL,
      speculative = false)
    val state = reason match {
      case Success => TaskState.FINISHED
      case _: TaskKilled => TaskState.KILLED
      case _ => TaskState.FAILED
    }
    info.markFinished(state, 50L)
    SparkListenerTaskEnd(1, 0, "ResultTask", reason, info, metrics, TaskMetrics.empty)
  }

  test("report per-executor peaks from task ends and retain registration times") {
    val app = new TestApp()
    val processor = new EventProcessorBase[TestApp](app) {}
    processor.processAnyEvent(added("1", 5L))
    app.executorIdToInfo("1").maxMemory = 999L
    processor.processAnyEvent(task(0, "1", new ExecutorMetrics(Map(
      "JVMHeapMemory" -> 100L, "ProcessTreePythonRSSMemory" -> 20L))))
    processor.processAnyEvent(task(1, "1", new ExecutorMetrics(Map(
      "JVMHeapMemory" -> 75L, "ProcessTreePythonRSSMemory" -> 80L))))
    processor.processAnyEvent(SparkListenerExecutorRemoved(60L, "1", "finished"))
    processor.processAnyEvent(added("2", 12L))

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

  test("removal in a partial log does not invent a registration time") {
    val app = new TestApp()
    val processor = new EventProcessorBase[TestApp](app) {}
    processor.processAnyEvent(task(1, "3", new ExecutorMetrics(Map("DirectPoolMemory" -> 42L))))
    processor.processAnyEvent(SparkListenerExecutorRemoved(60L, "3", "finished"))
    val rows = ExecutorMetricsView.rows(app)
    assert(rows.size == 1)
    val row = rows.head.outputHeaders.zip(rows.head.convertToCSVSeq()).toMap
    assert(row("addTime").isEmpty)
    assert(row("removeTime") == "60")
    assert(row("DirectPoolMemory") == "42")
  }

  test("failed and killed attempts without executor metrics count separately and add no peak") {
    val app = new TestApp()
    val processor = new EventProcessorBase[TestApp](app) {}
    processor.processAnyEvent(task(1, "1", null, TaskResultLost))
    processor.processAnyEvent(task(2, "1", new ExecutorMetrics(), TaskKilled("cancelled")))
    processor.processAnyEvent(task(3, "1", null, TaskKilled("cancelled")))
    val result = ExecutorMetricsView.rows(app).head
    val row = result.outputHeaders.zip(result.convertToCSVSeq()).toMap
    assert(row("endedTasks") == "3")
    assert(row("failedTasks") == "1")
    assert(row("killedTasks") == "2")
    assert(row("JVMHeapMemory").isEmpty)
  }

  test("partial logs keep task samples without counting extra executors in cluster sizing") {
    val app = new TestApp()
    val processor = new EventProcessorBase[TestApp](app) {}
    processor.processAnyEvent(task(1, "3", new ExecutorMetrics(Map("DirectPoolMemory" -> 42L))))
    assert(app.executorIdToInfo.isEmpty)
    assert(ExecutorMetricsView.rows(app).size == 1)
    processor.processAnyEvent(added("3", 100L))
    val registered = app.executorIdToInfo("3")
    assert(registered.registrationTime.contains(100L))
    assert(registered.peakMetrics.getMetricValue("DirectPoolMemory") == 42L)
    assert(ExecutorMetricsView.rows(app).size == 1)
  }
}
