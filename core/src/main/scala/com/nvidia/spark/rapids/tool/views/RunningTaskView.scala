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

package com.nvidia.spark.rapids.tool.views

import com.nvidia.spark.rapids.tool.profiling.ProfileResult

import org.apache.spark.sql.rapids.tool.AppBase
import org.apache.spark.sql.rapids.tool.store.RunningTask

object RunningTaskView {
  val label = "Running Tasks"

  // These are snapshots at the end of the available log. Partial and speculative work stays
  // out of the completed task aggregates and the failed-task report.
  def rows(app: AppBase): Seq[ProfileResult] = {
    val running = app.taskManager.running
    running.attempts.toSeq.sortBy(_.taskId).map(t => Row(t, running.hasSpeculation(t)))
  }

  private case class Row(task: RunningTask, stageSpeculationSubmitted: Boolean)
    extends ProfileResult {
    override def outputHeaders: Array[String] =
      OutHeaderRegistry.outputHeaders("RunningTaskProfileResult")

    override def convertToSeq(): Array[String] = Array(
      task.stageId.toString, task.stageAttemptId.toString, task.taskId.toString,
      task.attempt.toString, task.executorId, "RUNNING", task.speculative.toString,
      stageSpeculationSubmitted.toString, task.launchTime.toString, task.gettingResultTime.toString,
      task.durationLowerBound.toString, task.executorRunTime.toString,
      task.executorCPUTimeNS.toString, task.jvmGCTime.toString, task.memoryBytesSpilled.toString,
      task.diskBytesSpilled.toString)

    override def convertToCSVSeq(): Array[String] = convertToSeq()
  }
}
