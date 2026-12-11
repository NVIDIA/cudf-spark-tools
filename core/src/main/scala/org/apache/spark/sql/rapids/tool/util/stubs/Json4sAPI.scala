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

import java.lang.reflect.{Constructor, InvocationTargetException, Method}

import scala.util.Try

import org.json4s.{DefaultFormats, Formats}
import org.json4s.jackson.Serialization

import org.apache.spark.scheduler.SparkListenerEvent
import org.apache.spark.sql.rapids.tool.annotation.ToolsReflection

/**
 * Implementation that reaches one json4s line by reflection.
 *
 * json4s 3.x and 4.x give the AST classes, and every member that takes or returns one, different
 * names or descriptors. This class looks those up once, when it is built, so that a tools jar
 * built against either json4s links against the other. A member is called directly only when the
 * call compiles the same against both, as Serialization.write does. Building an instance fails
 * with a ReflectiveOperationException when the runtime has the other json4s line.
 *
 * @param jValueClassName the json4s class of any JSON value
 * @param jIntClassName the json4s class of a JSON integer
 */
@ToolsReflection("Common",
  "json4s 4.x moved the AST classes that json4s 3.x defines in JsonAST.")
abstract class Json4sAPI(jValueClassName: String, jIntClassName: String) extends JsonAPI {

  private val jValueClass: Class[_] = Class.forName(jValueClassName)
  private val jIntClass: Class[_] = Class.forName(jIntClassName)
  private val jIntNum: Method = jIntClass.getMethod("num")
  private val monadicCtor: Constructor[_] =
    Class.forName("org.json4s.MonadicJValue").getConstructor(jValueClass)
  private val monadicField: Method =
    monadicCtor.getDeclaringClass.getMethod("$bslash", classOf[String])
  // json4s 4.x makes ExtractableJsonAstNode a value class, so a direct call to its extract
  // compiles to a companion that json4s 3.x lacks. On both lines that extract calls this one.
  private val extraction: AnyRef = module("org.json4s.Extraction$")
  private val extractMethod: Method = extraction.getClass.getMethod("extract", jValueClass,
    classOf[Formats], classOf[Manifest[_]])

  protected val jsonMethods: AnyRef = module("org.json4s.jackson.JsonMethods$")
  // The defaults that JsonMethods.parse(json) passes, read from the runtime's json4s.
  protected val useBigDecimalForDouble: AnyRef =
    invoke(jsonMethods.getClass.getMethod("parse$default$2"), jsonMethods)
  protected val useBigIntForLong: AnyRef =
    invoke(jsonMethods.getClass.getMethod("parse$default$3"), jsonMethods)

  // Spark 3.2 and 3.3 read an event from a parsed JValue. Later releases, and Databricks, read
  // it from the line itself. A vendor can back-port either one, so the Spark version cannot
  // tell which one this runtime has.
  private val sparkEventFromJson: Method = {
    val jsonProtocol = Class.forName("org.apache.spark.util.JsonProtocol")
    try {
      jsonProtocol.getDeclaredMethod("sparkEventFromJson", jValueClass)
    } catch {
      case _: NoSuchMethodException =>
        jsonProtocol.getDeclaredMethod("sparkEventFromJson", classOf[String])
    }
  }
  private val eventFromParsedLine: Boolean =
    sparkEventFromJson.getParameterTypes()(0) == jValueClass

  /**
   * Parses JSON text into the runtime's JValue, as JsonMethods.parse(json) does, and throws
   * what it throws.
   */
  protected def parse(json: String): AnyRef

  override def eventFromJson(line: String): SparkListenerEvent = {
    val arg = if (eventFromParsedLine) parse(line) else line
    sparkEventFromJson.invoke(null, arg).asInstanceOf[SparkListenerEvent]
  }

  override def readIntField(json: String, field: String): Option[Int] = {
    Try(invoke(monadicField, construct(monadicCtor, parse(json)), field)).toOption.flatMap {
      value =>
        if (jIntClass.isInstance(value)) {
          val num = invoke(jIntNum, value).asInstanceOf[BigInt]
          if (num.isValidInt) Some(num.toInt) else None
        } else {
          None
        }
    }
  }

  override def extract[T](json: String)(implicit mf: Manifest[T]): T = {
    invoke(extractMethod, extraction, parse(json), DefaultFormats, mf).asInstanceOf[T]
  }

  override def write(value: AnyRef): String = Serialization.write(value)(DefaultFormats)

  override def writePretty(value: AnyRef): String =
    Serialization.writePretty(value)(DefaultFormats)

  /**
   * The instance of a Scala object, by the name of its class.
   */
  protected def module(className: String): AnyRef =
    Class.forName(className).getField("MODULE$").get(null)

  /**
   * Calls a json4s member found by reflection, and throws what the member throws, as a direct
   * call does.
   */
  protected def invoke(method: Method, target: AnyRef, args: AnyRef*): AnyRef = {
    try {
      method.invoke(target, args: _*)
    } catch {
      case e: InvocationTargetException if e.getCause != null => throw e.getCause
    }
  }

  private def construct(ctor: Constructor[_], arg: AnyRef): AnyRef = {
    try {
      ctor.newInstance(arg).asInstanceOf[AnyRef]
    } catch {
      case e: InvocationTargetException if e.getCause != null => throw e.getCause
    }
  }
}

/**
 * Implementation for json4s 3.x, which Spark 3.x ships.
 */
@ToolsReflection("Spark 3.x",
  "json4s 3.x defines the AST classes in JsonAST and parses a String through a JsonInput.")
class Json4s3API extends Json4sAPI("org.json4s.JsonAST$JValue", "org.json4s.JsonAST$JInt") {

  private val json4sPackage: AnyRef = module("org.json4s.package$")
  private val string2JsonInput: Method =
    json4sPackage.getClass.getMethod("string2JsonInput", classOf[String])
  private val parseInput: Method = jsonMethods.getClass.getMethod("parse",
    Class.forName("org.json4s.JsonInput"), classOf[Boolean], classOf[Boolean])

  override protected def parse(json: String): AnyRef = {
    invoke(parseInput, jsonMethods, invoke(string2JsonInput, json4sPackage, json),
      useBigDecimalForDouble, useBigIntForLong)
  }
}

/**
 * Implementation for json4s 4.x, which Spark 4 ships.
 */
@ToolsReflection("Spark 4.x",
  "json4s 4.x defines the AST classes in the org.json4s package and parses a String through " +
    "an AsJsonInput instance.")
class Json4s4API extends Json4sAPI("org.json4s.JValue", "org.json4s.JInt") {

  private val stringAsJsonInput: AnyRef = {
    val instances = module("org.json4s.AsJsonInput$")
    invoke(instances.getClass.getMethod("stringAsJsonInput"), instances)
  }
  private val parseValue: Method = jsonMethods.getClass.getMethod("parse", classOf[AnyRef],
    classOf[Boolean], classOf[Boolean], Class.forName("org.json4s.AsJsonInput"))

  override protected def parse(json: String): AnyRef = {
    invoke(parseValue, jsonMethods, json, useBigDecimalForDouble, useBigIntForLong,
      stringAsJsonInput)
  }
}
