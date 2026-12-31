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

package com.nvidia.spark.rapids.tool.planparser

import com.github.tototoshi.csv.CSVReader
import com.nvidia.spark.rapids.BaseWithSparkSuite
import com.nvidia.spark.rapids.tool.ToolTestUtils
import com.nvidia.spark.rapids.tool.planparser.ops.OpTypes
import com.nvidia.spark.rapids.tool.qualification.PluginTypeChecker
import com.nvidia.spark.rapids.tool.views.QualRawReportGenerator

import org.apache.spark.scheduler.SparkListenerEvent
import org.apache.spark.sql.TrampolineUtil
import org.apache.spark.sql.execution.SparkPlanInfo
import org.apache.spark.sql.rapids.tool.{AppBase, ToolUtils}
import org.apache.spark.sql.rapids.tool.store.WriteOperationRecord

class NoopWriteExecParserSuite extends BaseWithSparkSuite {
  private val writer = "org.apache.spark.sql.execution.datasources.noop.NoopWrite$@1e2c0292"
  private val modes = Map("AppendData" -> "Append", "OverwriteByExpression" -> "Overwrite")
  // Distinct scores verify that both commands look up their own full executor names.
  private val checker = new PluginTypeChecker() {
    override def getSpeedupFactor(execOrExpr: String): Double = execOrExpr match {
      case "AppendDataExec" => 2.0
      case "OverwriteByExpressionExec" => 3.0
      case _ => super.getSpeedupFactor(execOrExpr)
    }
  }

  private def parse(name: String, sink: String = writer, version: String = "3.3.0",
      databricks: Boolean = false, iceberg: Boolean = false):
      (ExecInfo, Iterable[WriteOperationRecord]) = {
    val app = new AppBase(None, None) {
      override def processEvent(event: SparkListenerEvent): Boolean = false
      override def isIcebergEnabled: Boolean = iceberg
    }
    app.sparkVersion = version
    app.dbPlugin.isEnabled = databricks
    val desc = name + " DataSourceV2Strategy$$Lambda$1747/0x1234@abcd, " + sink
    val plan = new SparkPlanInfo(name, desc, Seq.empty, Map.empty, Seq.empty)
    app.sqlManager.addNewExecution(1L, plan, desc)
    app.sqlManager.buildPlanGraph(app)
    val parsed = SQLPlanParser.parseSQLPlan(app.sqlPlans(1L), 1L, "", checker, app)
    (parsed.execInfo.head, app.getWriteOperationRecords())
  }

  modes.foreach { case (name, mode) =>
    test(s"$name recognizes the noop writer even when Iceberg is enabled") {
      val (exec, records) = parse(name, iceberg = true)
      assert(exec.opType == OpTypes.WriteExec && exec.isSupported)
      assert(!exec.dataSet && !exec.shouldIgnore)
      assert(exec.speedupFactor == checker.getSpeedupFactor(name + "Exec"))
      assert(records.size == 1)
      val meta = records.head.operationMeta
      assert(meta.execName() == name && meta.dataFormat() == "Noop")
      assert(meta.writeMode() == mode)
    }

    test(s"$name keeps other V2 writers on their existing path") {
      Seq("org.example.NoopWrite$@1234", "org.example." + writer,
        "org.example.OtherWrite@abcd", "").foreach { sink =>
        val (exec, records) = parse(name, sink)
        assert(!exec.isSupported && exec.opType != OpTypes.WriteExec)
        assert(records.isEmpty)
      }
    }

    test(s"$name requires Spark 3.3 or later and a non-Databricks runtime") {
      assert(parse(name, version = "4.0.0")._1.isSupported)
      Seq(parse(name, version = ""), parse(name, version = "3.2.4"),
        parse(name, version = "3.5.1", databricks = true)).foreach { case (exec, records) =>
        assert(!exec.isSupported && exec.opType != OpTypes.WriteExec)
        assert(records.isEmpty)
      }
    }
  }

  test("AppendData still extracts metadata for Iceberg writes") {
    val (_, records) = parse("AppendData", "IcebergWrite(table=local.db.tbl, format=PARQUET)",
      version = "3.5.1", iceberg = true)
    assert(records.size == 1)
    assert(records.head.operationMeta.dataFormat() == "IcebergParquet")
  }

  runConditionalTest("Qualification reports noop writes from a Spark event log",
    () => (ToolUtils.isSpark330OrLater(), "Requires Spark 3.3+")) {
    TrampolineUtil.withTempDir { dir =>
      val (eventLog, _) = ToolTestUtils.generateEventLog(dir, "noop-writes") { spark =>
        val df = spark.range(3).toDF()
        df.write.format("noop").mode("append").save()
        df.write.format("noop").mode("overwrite").save()
        df
      }
      val app = createAppFromEventlog(eventLog)
      val summary = app.aggregateStats().get
      val writes = summary.planInfo.flatMap(_.execInfo).filter(_.opType == OpTypes.WriteExec)
      assert(writes.size == 2)
      assert(writes.forall(e => e.isSupported && !e.dataSet && !e.shouldIgnore))
      assert(app.getWriteDataFormats() == Set("Noop"))
      assert(summary.writeDataFormat.isEmpty)

      QualRawReportGenerator.generateRawMetricQualViewAndGetDataSourceInfo(dir.toString, app)
      assert(app.sqlIDToDataSetOrRDDCase.isEmpty)
      val csv = CSVReader.open(s"$dir/raw_metrics/${app.appId}/write_operations.csv")
      val rows = try csv.allWithHeaders() finally csv.close()
      assert(rows.size == 2 && rows.forall(_("format") == "Noop"))
      assert(rows.map(row => row("execName") -> row("writeMode")).toMap == modes)
    }
  }
}
