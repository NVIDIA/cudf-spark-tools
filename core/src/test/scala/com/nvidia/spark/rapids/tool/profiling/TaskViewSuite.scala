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

package com.nvidia.spark.rapids.tool.profiling

import java.io.File

import com.github.tototoshi.csv.CSVReader
import com.nvidia.spark.rapids.BaseNoSparkSuite
import com.nvidia.spark.rapids.tool.{EventLogPathProcessor, ToolTestUtils}
import com.nvidia.spark.rapids.tool.views.TaskView

import org.apache.spark.sql.TrampolineUtil
import org.apache.spark.sql.rapids.tool.profiling.ApplicationInfo
import org.apache.spark.sql.rapids.tool.util.RapidsToolsConfUtil

class TaskViewSuite extends BaseNoSparkSuite {
  test("task CSV includes retries and escapes reasons without adding a text table") {
    val conf = RapidsToolsConfUtil.newHadoopConf()
    val log = ToolTestUtils.getTestResourcePath("spark-events-qualification/rdd_only_eventlog")
    val app = new ApplicationInfo(conf, EventLogPathProcessor.getEventLogInfo(log, conf).head._1)
    val first = app.taskManager.taskIterator.next()
    val reason = "failed, \"quoted\"\nsecond line"
    app.taskManager.stageAttemptToTasks(0)(0) += first.copy(
      taskId = 1L, attempt = 1, endReason = reason, successful = false, taskStatus = "FAILED",
      speculative = true)

    TrampolineUtil.withTempDir { dir =>
      val writer = new ProfileOutputWriter(dir.getAbsolutePath, "profile", 1)
      try {
        TaskView.writeCSV(writer, app)
      } finally {
        writer.close()
      }
      val reader = CSVReader.open(new File(dir, "tasks.csv"))
      val rows = try { reader.allWithHeaders() } finally { reader.close() }
      assert(rows.map(_("taskId")) == Seq("0", "1"))
      assert(rows.head("duration") == "232")
      assert(rows.head("executorId") == first.executorId)
      assert(rows.head("host") == first.host)
      assert(rows.head("successful") == "true")
      assert(rows.last("attempt") == "1")
      assert(rows.last("endReason") == reason.replace("\n", "\\n"))
      assert(rows.last("taskStatus") == "FAILED")
      assert(rows.last("speculative") == "true")
      assert(new File(dir, "profile.log").length() == 0)
    }
  }
}
