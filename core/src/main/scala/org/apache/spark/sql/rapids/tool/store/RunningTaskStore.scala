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

import scala.collection.mutable

import org.apache.spark.InternalAccumulator
import org.apache.spark.scheduler.{AccumulableInfo, SparkListenerExecutorMetricsUpdate, SparkListenerTaskStart, TaskInfo}
import org.apache.spark.sql.rapids.tool.util.EventUtils

/** Observations for one attempt that has started but has no matching task end yet. */
class RunningTask(val stageId: Int, val stageAttemptId: Int, info: TaskInfo) {
  val taskId: Long = info.taskId
  val attempt: Int = info.attemptNumber
  val launchTime: Long = info.launchTime
  val executorId: String = info.executorId
  val speculative: Boolean = info.speculative
  var gettingResultTime: Long = info.gettingResultTime
  var executorRunTime: Long = 0L
  var executorCPUTimeNS: Long = 0L
  var jvmGCTime: Long = 0L
  var memoryBytesSpilled: Long = 0L
  var diskBytesSpilled: Long = 0L

  // An unfinished attempt has no finish time. Only report time backed by an observation.
  def durationLowerBound: Long = math.max(executorRunTime, gettingResultTime - launchTime)

  // Heartbeats contain cumulative task updates. Never sum them or use stage-wide values.
  def update(accums: scala.collection.Seq[AccumulableInfo]): Unit = {
    accums.foreach { acc =>
      def observed(previous: Long): Long = {
        acc.update.flatMap(EventUtils.parseAccumFieldToLong)
          .map(math.max(previous, _)).getOrElse(previous)
      }
      acc.name match {
        case Some(InternalAccumulator.EXECUTOR_RUN_TIME) =>
          executorRunTime = observed(executorRunTime)
        case Some(InternalAccumulator.EXECUTOR_CPU_TIME) =>
          executorCPUTimeNS = observed(executorCPUTimeNS)
        case Some(InternalAccumulator.JVM_GC_TIME) => jvmGCTime = observed(jvmGCTime)
        case Some(InternalAccumulator.MEMORY_BYTES_SPILLED) =>
          memoryBytesSpilled = observed(memoryBytesSpilled)
        case Some(InternalAccumulator.DISK_BYTES_SPILLED) =>
          diskBytesSpilled = observed(diskBytesSpilled)
        case _ =>
      }
    }
  }
}

class RunningTaskStore {
  private val tasks = mutable.LongMap.empty[RunningTask]
  private val speculation = mutable.HashSet.empty[(Int, Int)]

  def attempts: Iterable[RunningTask] = tasks.values

  def start(event: SparkListenerTaskStart): Unit = {
    tasks.getOrElseUpdate(event.taskInfo.taskId,
      new RunningTask(event.stageId, event.stageAttemptId, event.taskInfo))
  }

  def gettingResult(info: TaskInfo): Unit = {
    tasks.get(info.taskId).foreach { task =>
      task.gettingResultTime = math.max(task.gettingResultTime, info.gettingResultTime)
      task.update(info.accumulables)
    }
  }

  def update(event: SparkListenerExecutorMetricsUpdate): Unit = {
    event.accumUpdates.foreach { case (id, stage, attempt, updates) =>
      tasks.get(id).foreach { task =>
        if (task.stageId == stage && task.stageAttemptId == attempt &&
            task.executorId == event.execId) {
          task.update(updates)
        }
      }
    }
  }

  // A speculative submission has no task ID. Only a task start identifies the extra attempt.
  def noteSpeculation(stageId: Int, attempt: Int): Unit = {
    speculation += ((stageId, attempt))
  }

  def hasSpeculation(task: RunningTask): Boolean = {
    speculation.contains((task.stageId, task.stageAttemptId))
  }

  def finish(taskId: Long): Unit = {
    tasks.remove(taskId)
  }

  def removeStages(stageIds: Set[Int]): Unit = {
    tasks --= tasks.valuesIterator.filter(t => stageIds.contains(t.stageId)).map(_.taskId).toList
    speculation --= speculation.iterator.filter(s => stageIds.contains(s._1)).toList
  }
}
