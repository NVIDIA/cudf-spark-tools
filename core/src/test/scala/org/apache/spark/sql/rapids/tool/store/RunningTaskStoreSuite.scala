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

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}

import scala.jdk.CollectionConverters._

import com.nvidia.spark.rapids.BaseNoSparkSuite
import com.nvidia.spark.rapids.tool.{EventLogPathProcessor, ToolTestUtils}
import com.nvidia.spark.rapids.tool.views.RunningTaskView

import org.apache.spark.{InternalAccumulator, Success, TaskState}
import org.apache.spark.executor.{ExecutorMetrics, TaskMetrics}
import org.apache.spark.scheduler._
import org.apache.spark.sql.TrampolineUtil
import org.apache.spark.sql.rapids.tool.{AppBase, EventProcessorBase}
import org.apache.spark.sql.rapids.tool.profiling.ApplicationInfo
import org.apache.spark.sql.rapids.tool.util.RapidsToolsConfUtil

class RunningTaskStoreSuite extends BaseNoSparkSuite {
  private class TestApp extends AppBase(None, None) {
    override def processEvent(event: SparkListenerEvent): Boolean = false
  }

  private def task(id: Long, speculative: Boolean = false): TaskInfo = {
    new TaskInfo(id, 0, 0, 0, 100L, "1", "worker", TaskLocality.PROCESS_LOCAL, speculative)
  }

  private def heartbeat(value: Long, attempt: Int = 1): SparkListenerExecutorMetricsUpdate = {
    val acc = AccumulableInfo(0L, Some(InternalAccumulator.EXECUTOR_RUN_TIME),
      Some(value), Some(1000L), internal = true, countFailedValues = true)
    val metrics = new ExecutorMetrics(Map("ProcessTreePythonVMemory" -> 50L))
    SparkListenerExecutorMetricsUpdate("1", Seq((10L, 2, attempt, Seq(acc))),
      Map((2, attempt) -> metrics))
  }

  test("both tools parse task starts in an event log truncated before task end") {
    val path = ToolTestUtils.getTestResourcePath("spark-events-qualification/rdd_only_eventlog")
    val lines = Files.readAllLines(Paths.get(path), StandardCharsets.UTF_8).asScala
    val truncated = lines.takeWhile(!_.contains("SparkListenerTaskEnd"))
    TrampolineUtil.withTempDir { dir =>
      val file = dir.toPath.resolve("partial")
      Files.write(file, truncated.asJava, StandardCharsets.UTF_8)
      val conf = RapidsToolsConfUtil.newHadoopConf()
      val prof = new ApplicationInfo(conf,
        EventLogPathProcessor.getEventLogInfo(file.toString, conf).head._1)
      val qual = createAppFromEventlog(file.toString)
      Seq(prof, qual).foreach { app =>
        assert(app.taskManager.running.attempts.map(_.taskId).toSeq == Seq(0L))
        assert(app.taskManager.getAllTasks().isEmpty)
      }
    }
  }

  test("running snapshots consume cumulative updates without changing completed aggregates") {
    val app = new TestApp()
    val processor = new EventProcessorBase[TestApp](app) {}
    val info = task(10L)
    processor.processAnyEvent(SparkListenerTaskStart(2, 1, info))
    processor.processAnyEvent(heartbeat(12L))
    processor.processAnyEvent(heartbeat(18L))
    processor.processAnyEvent(heartbeat(12L))
    processor.processAnyEvent(heartbeat(90L, attempt = 0))

    val rows = RunningTaskView.rows(app)
    assert(rows.size == 1)
    def snapshot: Map[String, String] = rows.head.outputHeaders.zip(rows.head.convertToSeq()).toMap
    assert(snapshot("taskStatus") == "RUNNING")
    assert(snapshot("executorRunTime") == "18")
    assert(snapshot("durationLowerBound") == "18")
    assert(app.stageExecutorMetricsManager.getPythonVMemory(2, 1) == Map("1" -> 50L))
    assert(app.taskManager.getAllTasks().isEmpty)
    assert(app.taskManager.getAllFailedTasks.isEmpty)

    info.markGettingResult(150L)
    processor.processAnyEvent(SparkListenerTaskGettingResult(info))
    assert(snapshot("gettingResultTime") == "150")
    assert(snapshot("durationLowerBound") == "50")

    info.markFinished(TaskState.FINISHED, 170L)
    processor.processAnyEvent(SparkListenerTaskEnd(2, 1, "ResultTask", Success, info,
      new ExecutorMetrics(), TaskMetrics.empty))
    processor.processAnyEvent(heartbeat(90L))
    assert(RunningTaskView.rows(app).isEmpty)
    assert(app.taskManager.getAllTasks().map(_.duration).toSeq == Seq(70L))
  }

  test("a speculation notice is not a task, and cleanup affects only the specified stages") {
    val app = new TestApp()
    val processor = new EventProcessorBase[TestApp](app) {}
    processor.onSpeculativeTaskSubmitted(SparkListenerSpeculativeTaskSubmitted(2, 1))
    assert(RunningTaskView.rows(app).isEmpty)
    processor.onTaskStart(SparkListenerTaskStart(2, 1, task(10L)))
    processor.onTaskStart(SparkListenerTaskStart(2, 1, task(11L, speculative = true)))
    processor.onTaskStart(SparkListenerTaskStart(3, 0, task(12L)))
    val snapshots = RunningTaskView.rows(app).map(row =>
      row.outputHeaders.zip(row.convertToSeq()).toMap)
    assert(snapshots.map(_("speculative")) == Seq("false", "true", "false"))
    assert(snapshots.map(_("stageSpeculationSubmitted")) == Seq("true", "true", "false"))
    app.cleanupStages(Set(2))
    assert(app.taskManager.running.attempts.map(_.taskId).toSeq == Seq(12L))
    processor.onTaskStart(SparkListenerTaskStart(2, 1, task(13L)))
    assert(!app.taskManager.running.attempts.exists(app.taskManager.running.hasSpeculation))
  }
}
