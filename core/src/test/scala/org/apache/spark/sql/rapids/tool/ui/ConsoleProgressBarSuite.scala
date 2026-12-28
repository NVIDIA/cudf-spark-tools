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

package org.apache.spark.sql.rapids.tool.ui

import org.scalatest.funsuite.AnyFunSuite

class ConsoleProgressBarSuite extends AnyFunSuite {
  import ConsoleProgressBar._

  test("finishAll counts only unreported inputs as N/A") {
    val bar = new ConsoleProgressBar("test", 6L)
    bar.reportSuccessfulProcess()
    bar.reportFailedProcess()
    bar.reportSkippedProcess()
    bar.reportUnknownStatusProcesses(1)
    bar.finishAll()

    assert(bar.getCounterByName(PROCESS_SUCCESS_COUNT).exists(_.get() == 1L))
    assert(bar.getCounterByName(PROCESS_FAILURE_COUNT).exists(_.get() == 1L))
    assert(bar.getCounterByName(PROCESS_SKIPPED_COUNT).exists(_.get() == 1L))
    assert(bar.getCounterByName(PROCESS_NOT_AVAILABLE_COUNT).exists(_.get() == 3L))
    assert(bar.getCounterByName(EXECUTION_TOTAL_COUNTER).exists(_.get() == 6L))
  }

  test("finishAll preserves complete counts") {
    val bar = new ConsoleProgressBar("test", 2L)
    bar.reportSuccessfulProcesses(2)
    bar.finishAll()

    assert(bar.getCounterByName(PROCESS_NOT_AVAILABLE_COUNT).exists(_.get() == 0L))
    assert(bar.getCounterByName(EXECUTION_TOTAL_COUNTER).exists(_.get() == 2L))
  }

  test("a late result after a timeout does not count an input twice") {
    val bar = new ConsoleProgressBar("test", 1L)
    bar.finishAll()
    bar.reportSuccessfulProcess()
    bar.finishAll()

    assert(bar.getCounterByName(PROCESS_SUCCESS_COUNT).exists(_.get() == 0L))
    assert(bar.getCounterByName(PROCESS_NOT_AVAILABLE_COUNT).exists(_.get() == 1L))
    assert(bar.getCounterByName(EXECUTION_TOTAL_COUNTER).exists(_.get() == 1L))
  }
}
