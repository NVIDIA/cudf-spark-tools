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

package org.apache.spark.sql.rapids.tool.util.stubs

import org.apache.spark.scheduler.SparkListenerEvent

/**
 * API for the JSON operations the tools need from json4s, in types that do not name json4s.
 *
 * Spark 3.x ships json4s 3.x and Spark 4 ships json4s 4.x, which moved the AST classes. A call
 * compiled against one json4s fails to link against the other, so the tools reach json4s through
 * the implementation that JsonAPIHelper picks for the runtime.
 */
trait JsonAPI {
  /**
   * Reads one event log line into a Spark event with Spark's JsonProtocol.
   *
   * An error thrown by JsonProtocol stays wrapped in an InvocationTargetException. An error
   * parsing the line, on Spark releases whose JsonProtocol takes a parsed value, is thrown as is.
   *
   * @param line one JSON line of an event log
   * @return the event
   */
  def eventFromJson(line: String): SparkListenerEvent

  /**
   * Reads an integer field of a JSON object.
   *
   * @param json the JSON text
   * @param field the field name
   * @return the value when the field holds a JSON integer within the Int range. None when the
   *         JSON is malformed, the field is absent, or it holds anything else.
   */
  def readIntField(json: String, field: String): Option[Int]

  /**
   * Parses JSON text and extracts it into a T with json4s's DefaultFormats.
   *
   * @param json the JSON text
   * @return the extracted value. Errors are json4s's own, as a direct call throws them.
   */
  def extract[T](json: String)(implicit mf: Manifest[T]): T

  /**
   * Writes a value as compact JSON with json4s's DefaultFormats.
   */
  def write(value: AnyRef): String

  /**
   * Writes a value as indented JSON with json4s's DefaultFormats.
   */
  def writePretty(value: AnyRef): String
}
