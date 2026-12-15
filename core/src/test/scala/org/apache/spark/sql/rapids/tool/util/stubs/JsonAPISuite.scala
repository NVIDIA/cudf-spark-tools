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

import java.lang.reflect.InvocationTargetException

import scala.util.control.NonFatal

import com.fasterxml.jackson.core.JsonParseException
import org.json4s.{DefaultFormats, Formats}
import org.json4s.jackson.{JsonMethods, Serialization}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.scheduler.{SparkListenerApplicationEnd, SparkListenerApplicationStart}
import org.apache.spark.sql.rapids.tool.ToolUtils
import org.apache.spark.sql.rapids.tool.util.EventUtils
import org.apache.spark.sql.rapids.tool.util.stubs.JsonAPISuite.{Tag, TagReport}

class JsonAPISuite extends AnyFunSuite {

  private lazy val api: JsonAPI = JsonAPIHelper.api

  test("the helper picks the json4s line of the Spark runtime") {
    val isSpark4 = ToolUtils.isSpark400OrLater()
    val expected: Class[_] = if (isSpark4) classOf[Json4s4API] else classOf[Json4s3API]
    val other = if (isSpark4) "json4s 3.x" else "json4s 4.x"
    assert(api.getClass == expected)
    val otherProbe = JsonAPIHelper.probe(JsonAPIHelper.candidates.toMap.apply(other))
    assert(otherProbe.isFailure)
    val error = otherProbe.failed.get
    assert(NonFatal(error))
    assert(error.isInstanceOf[ReflectiveOperationException], error)
  }

  test("eventFromJson reads application start and end events") {
    // scalastyle:off line.size.limit
    val start = api.eventFromJson(
      """{"Event":"SparkListenerApplicationStart","App Name":"JsonStub","App ID":"local-json-stub","Timestamp":123456,"User":"testUser"}""")
    // scalastyle:on line.size.limit
    start match {
      case e: SparkListenerApplicationStart =>
        assert(e.appName == "JsonStub")
        assert(e.appId.contains("local-json-stub"))
        assert(e.time == 123456L)
        assert(e.sparkUser == "testUser")
      case e => fail(s"Expected SparkListenerApplicationStart, got $e")
    }
    val end = api.eventFromJson(
      """{"Event":"SparkListenerApplicationEnd","Timestamp":123460,"ExitCode":13}""")
    end match {
      case e: SparkListenerApplicationEnd => assert(e.time == 123460L)
      case e => fail(s"Expected SparkListenerApplicationEnd, got $e")
    }
  }

  test("eventFromJson throws the parse errors that EventUtils handles") {
    val error = intercept[Exception] {
      api.eventFromJson("""{"Event":"SparkListenerApplicationEnd","Timestamp":}""")
    }
    val parseError = if (ToolUtils.isSpark340OrLater()) {
      // JsonProtocol parses the line, so its error comes wrapped by the reflective call.
      assert(error.isInstanceOf[InvocationTargetException], error)
      error.getCause
    } else {
      // json4s parses the line before JsonProtocol is called.
      error
    }
    assert(parseError.isInstanceOf[JsonParseException], parseError)
  }

  test("readIntField returns what readApplicationExitCode returns") {
    val cases = Seq(
      """{"Event":"SparkListenerApplicationEnd","ExitCode":13}""" -> Some(13),
      """{"Event":"SparkListenerApplicationEnd","ExitCode":-1}""" -> Some(-1),
      """{"Event":"SparkListenerApplicationEnd"}""" -> None,
      """{"Event":"SparkListenerApplicationEnd","ExitCode":"13"}""" -> None,
      """{"Event":"SparkListenerApplicationEnd","ExitCode":1.5}""" -> None,
      """{"Event":"SparkListenerApplicationEnd","ExitCode":2147483648}""" -> None,
      """{"Event":"SparkListenerApplicationEnd","ExitCode":""" -> None,
      """not json""" -> None)
    cases.foreach { case (json, expected) =>
      assert(api.readIntField(json, "ExitCode") == expected, json)
      assert(EventUtils.readApplicationExitCode(json) == expected, json)
    }
  }

  test("extract reads a list of a case class") {
    val json = """[{"key":"Vendor","value":"Databricks"},{"key":"JobId","value":"215"}]"""
    assert(api.extract[List[Tag]](json) ==
      List(Tag("Vendor", "Databricks"), Tag("JobId", "215")))
  }

  test("extract reads a map of string lists") {
    val json = """{"PhotonProject":["Project"],"PhotonFilter":["Filter","Where"]}"""
    assert(api.extract[Map[String, List[String]]](json) ==
      Map("PhotonProject" -> List("Project"), "PhotonFilter" -> List("Filter", "Where")))
  }

  test("extract throws the errors that json4s throws") {
    implicit val formats: Formats = DefaultFormats
    Seq("""{"PhotonProject":""", """not json""", """{"PhotonProject":1}""").foreach { json =>
      val direct = intercept[Exception] {
        JsonMethods.parse(json).extract[Map[String, List[String]]]
      }
      val stub = intercept[Exception](api.extract[Map[String, List[String]]](json))
      assert(stub.getClass == direct.getClass, json)
    }
  }

  test("write and writePretty match json4s's Serialization") {
    val values: Seq[AnyRef] = Seq(
      Tag("Vendor", "Databricks"),
      List(Tag("Vendor", "Databricks"), Tag("JobId", "215")),
      Map("PhotonProject" -> List("Project"), "PhotonFilter" -> List.empty[String]),
      TagReport("job-215-run-1", 7L, 0.5, None, Seq(Tag("JobId", "215"))),
      TagReport("job-215-run-1", 7L, 0.5, Some("note"), Seq.empty))
    values.foreach { value =>
      assert(api.write(value) == Serialization.write(value)(DefaultFormats), value)
      assert(api.writePretty(value) == Serialization.writePretty(value)(DefaultFormats), value)
    }
    assert(api.write(Tag("Vendor", "Databricks")) == """{"key":"Vendor","value":"Databricks"}""")
  }
}

object JsonAPISuite {
  case class Tag(key: String, value: String)

  case class TagReport(
      clusterName: String,
      count: Long,
      ratio: Double,
      note: Option[String],
      tags: Seq[Tag])
}
