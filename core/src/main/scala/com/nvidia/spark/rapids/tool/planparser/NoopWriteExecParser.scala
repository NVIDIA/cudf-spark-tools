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

import java.util.regex.Pattern

import com.nvidia.spark.rapids.tool.planparser.ops.OpTypes
import com.nvidia.spark.rapids.tool.qualification.PluginTypeChecker

import org.apache.spark.sql.rapids.tool.{AppBase, ToolUtils}
import org.apache.spark.sql.rapids.tool.plangraph.SparkPlanGraphNode
import org.apache.spark.sql.rapids.tool.store.{WriteOperationMetaBuilder, WriteOperationMetadataTrait}
import org.apache.spark.sql.rapids.tool.util.StringUtils

/** Spark's built-in noop sink shares its V2 command names with other data sources. */
object NoopWriteExecParser {
  private val Format = "Noop"
  private val Modes = Map("AppendData" -> "Append", "OverwriteByExpression" -> "Overwrite")
  private val WriterClass = "org.apache.spark.sql.execution.datasources.noop.NoopWrite$"
  private val Writer = ("""(?:^|[,\s])""" + Pattern.quote(WriterClass) +
    """(?:@[0-9a-fA-F]+)?(?:$|[,\s])""").r

  def accepts(node: SparkPlanGraphNode, app: AppBase): Boolean = {
    Modes.contains(node.name) && Writer.findFirstIn(node.desc).isDefined &&
      !app.dbPlugin.isEnabled && Option(app.sparkVersion).exists(ToolUtils.isSpark330OrLater)
  }

  def parseNode(node: SparkPlanGraphNode, checker: PluginTypeChecker, sqlID: Long): ExecInfo = {
    val exec = node.name + "Exec"
    val supported = checker.isExecSupported(exec) && checker.isWriteFormatSupported(Format)
    // The DataSourceV2Strategy lambda in the description is not a Dataset or RDD operation.
    ExecInfo.createExecNoNode(sqlID, s"${node.name} noop", "Format: noop",
      speedupFactor = if (supported) checker.getSpeedupFactor(exec) else 1.0,
      duration = None, nodeId = node.id, opType = OpTypes.WriteExec, isSupported = supported,
      children = None, expressions = Seq.empty)
  }

  def getWriteOpMetaFromNode(node: SparkPlanGraphNode): WriteOperationMetadataTrait = {
    WriteOperationMetaBuilder.build(node.name, Format,
      outputPath = None, outputColumns = None, writeMode = Modes(node.name),
      tableName = StringUtils.UNKNOWN_EXTRACT, dataBaseName = StringUtils.UNKNOWN_EXTRACT,
      partitionCols = None, opOptions = None, fullDescr = Some(node.desc))
  }
}
