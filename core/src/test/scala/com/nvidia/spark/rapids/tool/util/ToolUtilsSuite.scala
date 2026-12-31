/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.tool.util

import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar

import scala.concurrent.duration._

import com.nvidia.spark.rapids.tool.profiling.{ProfileOutputWriter, ProfileResult}
import org.scalatest.AppendedClues.convertToClueful
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers.{convertToAnyShouldWrapper, equal, not}

import org.apache.spark.internal.Logging
import org.apache.spark.network.util.ByteUnit
import org.apache.spark.sql.TrampolineUtil
import org.apache.spark.sql.rapids.tool.{InvalidMemoryUnitFormatException, ToolUtils}
import org.apache.spark.sql.rapids.tool.util._

class ToolUtilsSuite extends AnyFunSuite with Logging {
  test("recognize plugin jars and dependencies under both artifact names") {
    val legacy = "file:/jars/rapids-4-spark_2.12-25.08.0.jar"
    val renamed = """C:\jars\cudf-spark_2.13-26.10.0.jar"""
    val distributed = Seq(
      "/ivy/com.nvidia_cudf-spark_2.12-26.10.0-SNAPSHOT-cuda12-arm64.jar",
      "rapids-4-spark-private_2.12-25.08.0.jar",
      "cudf-spark-private_2.13-26.10.0.jar",
      "spark-rapids-jni-25.08.0.jar",
      "cudf-spark-jni-26.10.0.jar",
      "rapids-4-spark-benchmarks_2.12-0.4.0-SNAPSHOT-jar-with-dependencies.jar",
      "cudf-0.19.2-cuda11.jar")
    val unrelated = Seq("cudf-spark-tools_2.13-26.10.0.jar",
      "rapids-4-spark-tools_2.12-25.08.0.jar", "/cudf-spark_2.13-26.10.0/other.jar")
    val props = Map("spark.yarn.dist.jars" -> (distributed ++ unrelated).mkString(", "),
      "spark.executor.extraClassPath" -> s"$legacy:/other.jar",
      "spark.driver.extraClassPath" -> s"$renamed;other.jar",
      "other.property" -> "cudf-spark_2.12-26.12.0.jar")
    ToolUtils.extractRAPIDSJarsFromProps(props) shouldBe (distributed.toSet + legacy + renamed)
  }

  test("Hadoop Configuration should load system properties") {
    // Tests that Hadoop configurations can load the system property passed to the
    // command line. i.e., "-Drapids.tools.hadoop.property.key=value"
    TrampolineUtil.cleanupAnyExistingSession()
    // sets a hadoop property through Rapids-Tools prefix
    System.setProperty("rapids.tools.hadoop.property.key1", "value1")
    lazy val hadoopConf = RapidsToolsConfUtil.newHadoopConf()
    hadoopConf.get("property.key1") shouldBe "value1"
    System.clearProperty("rapids.tools.hadoop.property.key1")
  }

  test("parse timeFormat 'HH:MM:SS.FFF' to Long") {
    val currCalendar = Calendar.getInstance()
    val acceptedTimeFormat = new SimpleDateFormat("HH:mm:ss.SSS")

    val hour = currCalendar.get(Calendar.HOUR_OF_DAY)
    val minute = currCalendar.get(Calendar.MINUTE)
    val seconds = currCalendar.get(Calendar.SECOND)
    val millis = currCalendar.get(Calendar.MILLISECOND)
    val currTimeAsStr = acceptedTimeFormat.format(currCalendar.getTime)
    val duration =
      hour.hours.toMillis + minute.minutes.toMillis + seconds.seconds.toMillis + millis
    // test successful parsing
    StringUtils.parseFromDurationToLongOption(currTimeAsStr).get shouldBe duration
    // test non-successful with milliseconds is not 3 digits
    val timeNoMillisAsStr = f"$hour:$minute%02d:$seconds%02d.1"
    StringUtils.parseFromDurationToLongOption(timeNoMillisAsStr).get shouldBe {
      duration - millis + 100
    }
    // test successful with high number of hours
    StringUtils.parseFromDurationToLongOption("50:30:30.000").get shouldBe {
      50.hours.toMillis + 30.minutes.toMillis + 30.seconds.toMillis
    }
    // test incorrect format with overflowing minutes
    val timeBrokenMinutesAsString = f"$hour:${minute + 60}%02d:$seconds%02d.$millis%03d"
    StringUtils.parseFromDurationToLongOption(timeBrokenMinutesAsString) should not be 'defined
    // test random string won't cause any exceptions
    StringUtils.parseFromDurationToLongOption("Hello Worlds") should not be 'defined
  }

  test("parse memory sizes from RAPIDS metrics") {
    // This unit test is to evaluate the parser used to handle the new GPU metrics introduced in
    // https://github.com/NVIDIA/cudf-spark/pull/12517
    // Note that:
    // - the metrics are in human readable format (e.g., 0.74GB (11534336000 bytes)).
    // - we do not care to evaluate the case when the metric is just "0" because this would be
    //   handled by a different parser EventUtils.parseAccumFieldToLong

    // test default case
    StringUtils.parseFromGPUMemoryMetricToLongOption("41.47GB (44533943056 bytes)") shouldBe
      Some(44533943056L)
    // test no floating point
    StringUtils.parseFromGPUMemoryMetricToLongOption("41GB (44533943056 bytes)") shouldBe
      Some(44533943056L)
    // test lower case
    StringUtils.parseFromGPUMemoryMetricToLongOption("41gb (44533943056 bytes)") shouldBe
      Some(44533943056L)
    // test different formatting
    StringUtils.parseFromGPUMemoryMetricToLongOption("41GiB (44533943056 bytes)") shouldBe
      Some(44533943056L)
    // test bytes as unit
    StringUtils.parseFromGPUMemoryMetricToLongOption(
      "44533943056B (44533943056 bytes)") shouldBe Some(44533943056L)
    // test correct formatting with 0.
    StringUtils.parseFromGPUMemoryMetricToLongOption("0B (0 bytes)") shouldBe Some(0)
    // test incorrect formatting with W/S separating memory units
    StringUtils.parseFromGPUMemoryMetricToLongOption("41 GiB (44533943056 bytes)") shouldBe
      None
  }

  test("output non-english characters") {
    val nonEnglishString = "你好"
    TrampolineUtil.withTempDir { tempDir =>
      val filePrefix = "non-english"
      val tableHeader = "Non-English"
      val textFilePath = s"${tempDir.getAbsolutePath}/$filePrefix.log"
      val csvFilePath = s"${tempDir.getAbsolutePath}/$filePrefix.csv"
      val profOutputWriter =
        new ProfileOutputWriter(tempDir.getAbsolutePath, filePrefix, 1000, outputCSV = true)
      val profResults = Seq(
        MockProfileResults("appID-0", nonEnglishString, Seq(1, 2, 3).mkString(","))
      )
      try {
        profOutputWriter.writeTable(tableHeader, profResults)
      } finally {
        profOutputWriter.close()
      }
      val csvFile = new File(csvFilePath)
      val textFile = new File(textFilePath)
      assert(csvFile.exists())
      assert(textFile.exists())
      val expectedCSVFileContent =
        s"""appID,nonEnglishField,parentIDs
           |appID-0,"你好","1,2,3"""".stripMargin
      val expectedTXTContent =
        s"""
           |Non-English:
           |+-------+---------------+---------+
           ||appID  |nonEnglishField|parentIDs|
           |+-------+---------------+---------+
           ||appID-0|你好           |1,2,3    |
           |+-------+---------------+---------+""".stripMargin
      val actualCSVContent = FSUtils.readFileContentAsUTF8(csvFilePath)
      val actualTXTContent = FSUtils.readFileContentAsUTF8(textFilePath)
      actualCSVContent should equal (expectedCSVFileContent)
      actualTXTContent should equal (expectedTXTContent)
    }
  }

  test("Finding median of arrays") {
    val testSet: Map[String, (Array[Long], Long)] = Map(
      "All same values" -> (Array[Long](5, 5, 5, 5) -> 5L),
      "Odd number of values [9, 7, 5, 3, 1]" -> (Array[Long](9, 7, 5, 3, 1) -> 5L),
      "Even number of values [11, 9, 7, 5, 3, 1]" -> (Array[Long](11, 9, 7, 5, 3, 1) -> 6),
      "Even number of values(2) [15, 13, 11, 9, 7, 5, 3, 1]" ->
        (Array[Long](15, 13, 11, 9, 7, 5, 3, 1) -> 8),
      "Even number of values(3) [3, 13, 11, 9, 7, 5, 15, 1]" ->
        (Array[Long](3, 13, 11, 9, 7, 5, 15, 1) -> 8),
      "Single element" -> (Array[Long](1) -> 1),
      "Two elements" -> (Array[Long](1, 2).reverse -> 1)
    )
    for ((desc, (arr, expectedMedian)) <- testSet) {
      val actualMedian =
        InPlaceMedianArrView.findMedianInPlace(arr)(InPlaceMedianArrView.chooseMidpointPivotInPlace)
      actualMedian shouldBe expectedMedian withClue s"Failed for $desc. " +
        s"Expected: $expectedMedian, " +
        s"Actual: $actualMedian"
    }
  }

  test("parseAccumFieldToLong normalizes each serialized form to a canonical unit") {
    // The three branches produce Longs in three DIFFERENT units, and the function does not say
    // which. That is the reason a downstream caller must not convert again.
    EventUtils.parseAccumFieldToLong("1773") shouldBe Some(1773L)          // raw
    EventUtils.parseAccumFieldToLong("00:00:01.773") shouldBe Some(1773L)  // MILLISECONDS
    EventUtils.parseAccumFieldToLong("1.01GB (1085796899 bytes)") shouldBe
      Some(1085796899L)                                                    // BYTES
    // a decimal is not readable without a declared storage scale
    EventUtils.parseAccumFieldToLong("0.5") shouldBe None
    EventUtils.parseAccumFieldToLong("[]") shouldBe None
  }

  test("parseScaledDecimalToLong stores decimals as fixed point") {
    EventUtils.parseScaledDecimalToLong("0.5", 1000L) shouldBe Some(500L)
    EventUtils.parseScaledDecimalToLong("2.6666666666666665", 1000L) shouldBe Some(2667L)
    EventUtils.parseScaledDecimalToLong("3.0", 1000L) shouldBe Some(3000L)
    // the accumulator's zero case arrives as a plain integer and must scale the same way, so
    // that every value of the metric is stored in the same units
    EventUtils.parseScaledDecimalToLong("0", 1000L) shouldBe Some(0L)
    EventUtils.parseScaledDecimalToLong("7", 1000L) shouldBe Some(7000L)
    EventUtils.parseScaledDecimalToLong("-1.5", 1000L) shouldBe Some(-1500L)
  }

  test("parseScaledDecimalToLong accepts exponent form, which Double.toString emits") {
    // java.lang.Double.toString switches to E-notation below 1e-3, and this metric is an
    // average that can legitimately land there. Rejecting the shape would drop the sample and
    // remove the task from the denominator of the mean.
    EventUtils.parseScaledDecimalToLong("5.0E-4", 1000L) shouldBe Some(1L)
    EventUtils.parseScaledDecimalToLong("2.5E-4", 1000L) shouldBe Some(0L)
    EventUtils.parseScaledDecimalToLong("1.0E4", 1000L) shouldBe Some(10000000L)
    EventUtils.parseScaledDecimalToLong("1.5e2", 1000L) shouldBe Some(150000L)
  }

  test("parseScaledDecimalToLong rejects everything Double.parseDouble would wrongly accept") {
    // Double.parseDouble accepts all of these. "Infinity" in particular would become
    // Long.MaxValue and overflow the running total to a negative number.
    Seq("NaN", "Infinity", "-Infinity", "3d", "5f", "0x1p3", "", " ",
      "1.2.3", "[]", "null", "1,5", "1e", "e5", "--1").foreach { bad =>
      EventUtils.parseScaledDecimalToLong(bad, 1000L) shouldBe None
    }
    // A value that would overflow after scaling is rejected rather than wrapping, and the
    // bound is symmetric: the negative mirror must not be clamped to Long.MinValue, which is
    // what a strict lower bound did -- double spacing near 2^63 is 2048, so a true value beyond
    // the range rounds onto the representable -2^63.
    EventUtils.parseScaledDecimalToLong("9223372036854775.0", 1000L) shouldBe None
    EventUtils.parseScaledDecimalToLong("-9223372036854775.0", 1000L) shouldBe None
    EventUtils.parseScaledDecimalToLong("-9223372036854776.0", 1000L) shouldBe None
    EventUtils.parseScaledDecimalToLong("1e300", 1000L) shouldBe None
    EventUtils.parseScaledDecimalToLong("-1e300", 1000L) shouldBe None
    // negatives well inside range still work
    EventUtils.parseScaledDecimalToLong("-1.5", 1000L) shouldBe Some(-1500L)
  }

  test("parseAccumFieldToLong with a scale routes to the right parser") {
    // scale 1 is the pre-existing behaviour, unchanged
    EventUtils.parseAccumFieldToLong("00:00:01.773", 1L) shouldBe Some(1773L)
    EventUtils.parseAccumFieldToLong("0.5", 1L) shouldBe None
    // a scaled metric reads decimals and scales plain integers alike
    EventUtils.parseAccumFieldToLong("0.5", 1000L) shouldBe Some(500L)
    EventUtils.parseAccumFieldToLong("0", 1000L) shouldBe Some(0L)
  }

  test("convertMemorySizeToBytes should correctly parse memory sizes") {
    // Test basic unit conversions with default ByteUnit.BYTE
    StringUtils.convertMemorySizeToBytes("1024b", None) shouldBe 1024L
    StringUtils.convertMemorySizeToBytes("1k", None) shouldBe 1024L
    StringUtils.convertMemorySizeToBytes("1m", None) shouldBe 1024L * 1024
    StringUtils.convertMemorySizeToBytes("1g", None) shouldBe 1024L * 1024 * 1024

    // Test decimal values
    StringUtils.convertMemorySizeToBytes("1.5k", None) shouldBe (1.5 * 1024).toLong
    StringUtils.convertMemorySizeToBytes("2.5g", None) shouldBe (2.5 * 1024 * 1024 * 1024).toLong

    // Test case insensitivity
    StringUtils.convertMemorySizeToBytes("1K", None) shouldBe 1024L
    StringUtils.convertMemorySizeToBytes("1KB", None) shouldBe 1024L
    StringUtils.convertMemorySizeToBytes("1KiB", None) shouldBe 1024L
    StringUtils.convertMemorySizeToBytes("1M", None) shouldBe 1024L * 1024
    StringUtils.convertMemorySizeToBytes("1G", None) shouldBe 1024L * 1024 * 1024

    // Test with different default units
    // When unit is specified in string, defaultUnit should be ignored
    StringUtils.convertMemorySizeToBytes("1024b", Some(ByteUnit.KiB)) shouldBe 1024L
    StringUtils.convertMemorySizeToBytes("1k", Some(ByteUnit.MiB)) shouldBe 1024L
    StringUtils.convertMemorySizeToBytes("1m", Some(ByteUnit.GiB)) shouldBe 1024L * 1024

    // When no unit in string, defaultUnit should be used
    StringUtils.convertMemorySizeToBytes("1", Some(ByteUnit.KiB)) shouldBe 1024L
    StringUtils.convertMemorySizeToBytes("1", Some(ByteUnit.MiB)) shouldBe 1024L * 1024
    StringUtils.convertMemorySizeToBytes("1", Some(ByteUnit.GiB)) shouldBe 1024L * 1024 * 1024

    // Test decimal values with different default units
    StringUtils.convertMemorySizeToBytes("1.5", Some(ByteUnit.KiB)) shouldBe (
      1.5 * 1024).toLong
    StringUtils.convertMemorySizeToBytes("2.5", Some(ByteUnit.GiB)) shouldBe (
      2.5 * 1024 * 1024 * 1024).toLong
    StringUtils.convertMemorySizeToBytes("0.5", Some(ByteUnit.TiB)) shouldBe (
      0.5 * 1024 * 1024 * 1024 * 1024).toLong

    // Test zero values
    StringUtils.convertMemorySizeToBytes("0b", None) shouldBe 0L
    StringUtils.convertMemorySizeToBytes("0k", None) shouldBe 0L
    StringUtils.convertMemorySizeToBytes("0", Some(ByteUnit.GiB)) shouldBe 0L
  }

  test("convertMemorySizeToBytes should handle invalid input") {
    intercept[InvalidMemoryUnitFormatException] {
      StringUtils.convertMemorySizeToBytes("invalid", None)
    }
    intercept[InvalidMemoryUnitFormatException] {
      StringUtils.convertMemorySizeToBytes("invalid", Some(ByteUnit.GiB))
    }
    intercept[InvalidMemoryUnitFormatException] {
      StringUtils.convertMemorySizeToBytes("1z", None)
    }
    intercept[InvalidMemoryUnitFormatException] {
      StringUtils.convertMemorySizeToBytes("-1k", None)
    }
    intercept[InvalidMemoryUnitFormatException] {
      StringUtils.convertMemorySizeToBytes("1.5", None)
    }
  }

  test("convertBytesToLargestUnit should convert bytes to appropriate units") {
    // Test exact conversions that result in whole numbers
    StringUtils.convertBytesToLargestUnit(1024) shouldBe "1k"
    StringUtils.convertBytesToLargestUnit(4194304) shouldBe "4m"
    StringUtils.convertBytesToLargestUnit(2147483648L) shouldBe "2g"
    StringUtils.convertBytesToLargestUnit(5497558138880L) shouldBe "5t"

    // Test values that should remain in bytes to avoid fractions
    StringUtils.convertBytesToLargestUnit(1536) shouldBe "1536b"
    StringUtils.convertBytesToLargestUnit(1) shouldBe "1b"
    StringUtils.convertBytesToLargestUnit(0) shouldBe "0b"

    // Test falling back to lower units to avoid fractions
    // 1.5m -> fallback to 1536k
    StringUtils.convertBytesToLargestUnit(1536 * 1024) shouldBe "1536k"
    // 1.5g -> fallback to 1536m
    StringUtils.convertBytesToLargestUnit(1536 * 1024 * 1024) shouldBe "1536m"

    // Test complex fallback cases
    // 1g + 1 byte -> bytes
    StringUtils.convertBytesToLargestUnit(1024 * 1024 * 1024 + 1) shouldBe "1073741825b"
    // 2m + 1k -> k
    StringUtils.convertBytesToLargestUnit(2048 * 1024 + 1024) shouldBe "2049k"
    // 3t + 1m -> m
    StringUtils.convertBytesToLargestUnit(3L * 1024 * 1024 * 1024 * 1024 + 1024 * 1024) shouldBe
      "3145729m"

    // Test large values that don't perfectly align with units
    StringUtils.convertBytesToLargestUnit(1234567) shouldBe "1234567b"
  }

  test("optionToString applies the formatter and honours the empty marker") {
    // Every production caller takes the default marker, so a regression that ignored the third
    // argument would still pass every other test in the tree.
    val longFmt = (v: Long) => v.toString
    val doubleFmt = (v: Double) => v.toString
    assert(StringUtils.optionToString(Some(42L), longFmt) == "42")
    assert(StringUtils.optionToString(Some(1.5), doubleFmt) == "1.5")
    assert(StringUtils.optionToString(None, longFmt) == "")
    assert(StringUtils.optionToString(None, longFmt, "N/A") == "N/A")
    assert(StringUtils.optionToString(None, doubleFmt, "NaN") == "NaN")
    // the formatter is applied rather than bypassed by a toString on the Option
    assert(StringUtils.optionToString(Some(7L), (v: Long) => s"<$v>") == "<7>")
  }

  test("formatDoublePrecision rounds HALF_UP, not floor or HALF_EVEN") {
    // 0.714 renders 0.71 under every rounding mode, so the existing cases pin nothing.
    // 1.005 separates HALF_UP from HALF_EVEN, HALF_DOWN and FLOOR, which all give 1.
    assert(ToolUtils.formatDoublePrecision(1.005) == "1.01")
    assert(ToolUtils.formatDoublePrecision(-1.005) == "-1.01")
    assert(ToolUtils.formatDoublePrecision(2.675) == "2.68")
  }

  test("formatDoublePrecision avoids scientific notation and keeps whole values integral") {
    // Double.toString switches to scientific notation at 1e7, which would corrupt a byte column.
    assert(ToolUtils.formatDoublePrecision(1411606730.0) == "1411606730")
    assert(ToolUtils.formatDoublePrecision(1.0e7) == "10000000")
    assert(ToolUtils.formatDoublePrecision(852.0) == "852")
    assert(ToolUtils.formatDoublePrecision(0.0) == "0")
  }

  test("formatDoublePrecision is locale independent") {
    // A comma decimal separator inside a comma-delimited CSV shifts every later column.
    val original = java.util.Locale.getDefault
    try {
      Seq(java.util.Locale.GERMANY, java.util.Locale.FRANCE, java.util.Locale.US).foreach { loc =>
        java.util.Locale.setDefault(loc)
        assert(ToolUtils.formatDoublePrecision(59.78) == "59.78", s"broken under $loc")
        assert(!ToolUtils.formatDoublePrecision(59.78).contains(","), s"comma under $loc")
      }
    } finally {
      java.util.Locale.setDefault(original)
    }
  }

  test("formatDoublePrecision honours a caller supplied precision") {
    assert(ToolUtils.formatDoublePrecision(0.714, 3) == "0.714")
    assert(ToolUtils.formatDoublePrecision(59.784, 1) == "59.8")
  }

  case class MockProfileResults(appID: String, nonEnglishField: String,
      parentIDs: String) extends ProfileResult {
    override val outputHeaders: Array[String] = Array("appID", "nonEnglishField",
      "parentIDs")

    override def convertToSeq(): Array[String] = {
      Array(appID, nonEnglishField, parentIDs)
    }

    override def convertToCSVSeq(): Array[String] = {
      Array(appID, StringUtils.reformatCSVString(nonEnglishField),
        StringUtils.reformatCSVString(parentIDs))
    }
  }
}
