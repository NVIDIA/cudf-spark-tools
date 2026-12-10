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

import org.scalatest.funsuite.AnyFunSuite
import org.slf4j.Logger

class ToolsLoggingSuite extends AnyFunSuite {

  test("a message is built only when its level is on") {
    // Both test log4j profiles, log4j2.properties and log4j.properties, set the root to INFO.
    var built = 0
    ToolsLoggingProbe.debug { built += 1; "debug message" }
    ToolsLoggingProbe.debug({ built += 1; "debug message" }, new IllegalStateException("debug"))
    assert(built == 0)
    ToolsLoggingProbe.info { built += 1; "info message" }
    ToolsLoggingProbe.info({ built += 1; "info message" }, new IllegalStateException("info"))
    assert(built == 2)
  }

  test("log returns the same logger on each call") {
    assert(ToolsLoggingProbe.logger eq ToolsLoggingProbe.logger)
  }

  test("an object's logger is named after its class, without the trailing $") {
    assert(ToolsLoggingProbe.logger.getName ==
      "org.apache.spark.sql.rapids.tool.util.stubs.ToolsLoggingProbe")
  }

  test("initializing again leaves a configured log4j alone") {
    val logger = ToolsLoggingProbe.logger
    ToolsLogging.initializeIfNecessary()
    ToolsLogging.initializeIfNecessary()
    assert(logger.isInfoEnabled)
    assert(!logger.isDebugEnabled)
  }
}

/**
 * Opens the trait's protected methods to the suite.
 */
object ToolsLoggingProbe extends ToolsLogging {
  def debug(msg: => String): Unit = logDebug(msg)

  def debug(msg: => String, throwable: Throwable): Unit = logDebug(msg, throwable)

  def info(msg: => String): Unit = logInfo(msg)

  def info(msg: => String, throwable: Throwable): Unit = logInfo(msg, throwable)

  def logger: Logger = log
}
