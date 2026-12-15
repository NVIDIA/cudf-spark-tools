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

import java.io.File
import java.lang.management.ManagementFactory
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.util.concurrent.TimeUnit

import scala.jdk.CollectionConverters._

import com.nvidia.spark.rapids.tool.ToolTestUtils
import org.scalatest.funsuite.AnyFunSuite
import org.slf4j.Logger

import org.apache.spark.sql.TrampolineUtil

class ToolsLoggingSuite extends AnyFunSuite {

  // A line in the layout of Spark's default log4j profiles: "yy/MM/dd HH:mm:ss LEVEL Logger: ".
  private val InfoLine = """(?m)^\d\d/\d\d/\d\d \d\d:\d\d:\d\d INFO \S+: """.r
  private val WarnLine = """(?m)^\d\d/\d\d/\d\d \d\d:\d\d:\d\d WARN \S+: """.r
  // The build information, which the tools log as a run starts, before any Spark class logs.
  private val BuildInfoLine = """(?m)^\d\d/\d\d/\d\d \d\d:\d\d:\d\d INFO RuntimeUtil: """.r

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

  test("a run with no log4j configuration loads Spark's default profile") {
    TrampolineUtil.withTempDir { dir =>
      val (exitCode, output) = runQualification(dir, Seq.empty)
      assert(exitCode == 0, output)
      assert(output.contains("Using Spark's default log4j profile"), output)
      // Spark's own Logging loads the same profile when a Spark class first logs, so only a line
      // the tools log before then shows that their own startup loaded it.
      assert(BuildInfoLine.findFirstIn(output).isDefined, output)
    }
  }

  test("a run with a log4j configuration of its own keeps it") {
    TrampolineUtil.withTempDir { dir =>
      val pattern = "%d{yy/MM/dd HH:mm:ss} %p %c{1}: %m%n"
      val log4j2 = new File(dir, "log4j2-warn.properties")
      Files.write(log4j2.toPath, Seq(
        "rootLogger.level = warn",
        "rootLogger.appenderRef.console.ref = console",
        "appender.console.type = Console",
        "appender.console.name = console",
        "appender.console.target = SYSTEM_ERR",
        "appender.console.layout.type = PatternLayout",
        s"appender.console.layout.pattern = $pattern").asJava)
      val log4j1 = new File(dir, "log4j-warn.properties")
      Files.write(log4j1.toPath, Seq(
        "log4j.rootCategory = WARN, console",
        "log4j.appender.console = org.apache.log4j.ConsoleAppender",
        "log4j.appender.console.target = System.err",
        "log4j.appender.console.layout = org.apache.log4j.PatternLayout",
        s"log4j.appender.console.layout.ConversionPattern = $pattern").asJava)
      // Each log4j line reads only its own property, so one run covers whichever the build binds.
      val (exitCode, output) = runQualification(dir, Seq(
        s"-Dlog4j2.configurationFile=${log4j2.getPath}",
        s"-Dlog4j.configuration=${log4j1.toURI}"))
      assert(exitCode == 0, output)
      assert(!output.contains("Using Spark's default log4j profile"), output)
      assert(InfoLine.findFirstIn(output).isEmpty, output)
      assert(WarnLine.findFirstIn(output).isDefined, output)
    }
  }

  /**
   * Runs Qualification on a small event log in a child JVM and returns its exit code and console
   * output. This JVM has the test log4j profiles on its classpath, under the test classes, so the
   * child gets the same classpath without them, as a user's run of the tools jar would.
   */
  private def runQualification(dir: File, jvmArgs: Seq[String]): (Int, String) = {
    val testClasses = new File(
      getClass.getProtectionDomain.getCodeSource.getLocation.toURI).getCanonicalPath
    val suiteClasspath = System.getProperty("java.class.path").split(File.pathSeparator)
    val classpath = suiteClasspath.filterNot(new File(_).getCanonicalPath == testClasses)
    assert(classpath.length == suiteClasspath.length - 1,
      s"$testClasses is not on the classpath: ${suiteClasspath.mkString(File.pathSeparator)}")
    val java = new File(new File(System.getProperty("java.home"), "bin"), "java").getPath
    // The module flags this JVM runs with on Java 9 and later, which Spark needs.
    val moduleArgs = ManagementFactory.getRuntimeMXBean.getInputArguments.asScala
      .filter(_.startsWith("--add-opens")).toSeq
    val command = Seq(java) ++ moduleArgs ++ jvmArgs ++ Seq(
      s"-Djava.io.tmpdir=${System.getProperty("java.io.tmpdir")}",
      "-cp", classpath.mkString(File.pathSeparator),
      "com.nvidia.spark.rapids.tool.qualification.QualificationMain",
      "--output-directory", new File(dir, "out").getPath,
      ToolTestUtils.getTestResourcePath("spark-events-profiling/rp_nosql_eventlog"))
    val console = new File(dir, "console.log")
    val child = new ProcessBuilder(command.asJava).redirectErrorStream(true)
      .redirectOutput(console).start()
    if (!child.waitFor(3, TimeUnit.MINUTES)) {
      child.destroyForcibly()
      fail(s"Qualification did not finish in 3 minutes: ${command.mkString(" ")}")
    }
    (child.exitValue(), new String(Files.readAllBytes(console.toPath), StandardCharsets.UTF_8))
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
