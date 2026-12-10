/*
 * Copyright (c) 2021-2026, NVIDIA CORPORATION.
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
package org.apache.spark.sql

import java.io.File
import java.lang.reflect.InvocationTargetException

import org.apache.spark.SparkConf
import org.apache.spark.io.CompressionCodec
import org.apache.spark.util.Utils

object TrampolineUtil {
  // Spark 3 defines cleanupAnyExistingSession on object org.apache.spark.sql.SparkSession, and
  // Spark 4 on object org.apache.spark.sql.classic.SparkSession. The lookup runs once, in a lazy
  // val, so a failed lookup breaks only cleanupAnyExistingSession, not the whole object.
  private lazy val cleanupSession: () => Unit = {
    val companion: Class[_] = try {
      Class.forName("org.apache.spark.sql.classic.SparkSession$")
    } catch {
      case _: ClassNotFoundException => Class.forName("org.apache.spark.sql.SparkSession$")
    }
    val module = companion.getField("MODULE$").get(null)
    val method = companion.getMethod("cleanupAnyExistingSession")
    () => try method.invoke(module) catch {
      case e: InvocationTargetException => throw e.getCause
    }
  }

  /** Shuts down and cleans up any existing Spark session */
  def cleanupAnyExistingSession(): Unit = cleanupSession()

  def withTempPath(f: File => Unit): Unit = {
    val path = Utils.createTempDir(namePrefix = "toolTestDir")
    path.delete()
    try f(path) finally Utils.deleteRecursively(path)
  }

  def withTempDir(f: File => Unit): Unit = {
    val path = Utils.createTempDir(namePrefix = "toolTestDir")
    try f(path) finally Utils.deleteRecursively(path)
  }

  def createTempDir(prefix: Option[String] = None): File = {
    Utils.createTempDir(namePrefix = prefix.getOrElse("toolTestDir"))
  }

  def deleteRecursively(f: File): Unit = {
    Utils.deleteRecursively(f)
  }

  def createCodec(conf: SparkConf, codecName: String): CompressionCodec =
    CompressionCodec.createCodec(conf, codecName)
}
