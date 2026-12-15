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

import java.net.URL

import scala.util.control.NonFatal

import org.slf4j.{Logger, LoggerFactory}

import org.apache.spark.sql.rapids.tool.annotation.ToolsReflection

/**
 * Logging for the tools' classes, in place of Spark's internal Logging trait.
 *
 * A class that mixes in a trait gets a copy of each of the trait's methods as the trait was at
 * compile time. Spark 4's Logging adds methods that name classes Spark 3.5 lacks, so a tools jar
 * built on Spark 4 failed on Spark 3.5. This trait names only slf4j, which every Spark ships.
 * It keeps the names and signatures of Spark's methods, and builds a message only when its level
 * is on.
 */
@ToolsReflection("Common",
  "Spark 4's Logging adds methods that name classes Spark 3.5 lacks, so the tools log through " +
    "their own trait.")
trait ToolsLogging {
  // Transient, so that an object that logs can still be serialized, as with Spark's trait.
  @transient private var log_ : Logger = null

  // A Scala object's class name ends in $, which Spark's trait also drops.
  protected def logName: String = this.getClass.getName.stripSuffix("$")

  protected def log: Logger = {
    if (log_ == null) {
      ToolsLogging.initializeIfNecessary()
      log_ = LoggerFactory.getLogger(logName)
    }
    log_
  }

  protected def logInfo(msg: => String): Unit = {
    if (log.isInfoEnabled) log.info(msg)
  }

  protected def logDebug(msg: => String): Unit = {
    if (log.isDebugEnabled) log.debug(msg)
  }

  protected def logTrace(msg: => String): Unit = {
    if (log.isTraceEnabled) log.trace(msg)
  }

  protected def logWarning(msg: => String): Unit = {
    if (log.isWarnEnabled) log.warn(msg)
  }

  protected def logError(msg: => String): Unit = {
    if (log.isErrorEnabled) log.error(msg)
  }

  protected def logInfo(msg: => String, throwable: Throwable): Unit = {
    if (log.isInfoEnabled) log.info(msg, throwable)
  }

  protected def logDebug(msg: => String, throwable: Throwable): Unit = {
    if (log.isDebugEnabled) log.debug(msg, throwable)
  }

  protected def logTrace(msg: => String, throwable: Throwable): Unit = {
    if (log.isTraceEnabled) log.trace(msg, throwable)
  }

  protected def logWarning(msg: => String, throwable: Throwable): Unit = {
    if (log.isWarnEnabled) log.warn(msg, throwable)
  }

  protected def logError(msg: => String, throwable: Throwable): Unit = {
    if (log.isErrorEnabled) log.error(msg, throwable)
  }
}

@ToolsReflection("Common",
  "Spark 3.2 logs through log4j 1.2, and later releases through log4j 2.")
object ToolsLogging {
  @volatile private var initialized = false
  private val initLock = new Object()

  private val Log4j2Factory = "org.apache.logging.slf4j.Log4jLoggerFactory"
  private val Log4j1Factory = "org.slf4j.impl.Log4jLoggerFactory"

  /**
   * Gives log4j Spark's default profile when nothing has configured it, once, as Spark's Logging
   * does on first use. The tools ship no log4j configuration, and log4j's built-in default prints
   * errors only.
   */
  private[stubs] def initializeIfNecessary(): Unit = {
    if (!initialized) {
      initLock.synchronized {
        if (!initialized) {
          try {
            loadSparkProfileIfUnconfigured()
          } catch {
            // Logging is not set up yet, so report on stderr, as Spark's Logging does. A reflective
            // call wraps log4j's own error, so name the cause as well.
            // scalastyle:off println
            case NonFatal(e) => System.err.println(s"Unable to load Spark's log4j profile: $e" +
              Option(e.getCause).map(c => s", caused by $c").getOrElse(""))
            // scalastyle:on println
          }
          initialized = true
        }
      }
    }
  }

  // Spark 3.2 binds slf4j to log4j 1.2, and later releases to log4j 2. The tools compile against
  // either one, so both are reached by reflection, which runs once.
  private def loadSparkProfileIfUnconfigured(): Unit = {
    LoggerFactory.getILoggerFactory.getClass.getName match {
      case Log4j2Factory if isLog4j2Unconfigured =>
        load("org/apache/spark/log4j2-defaults.properties") { url =>
          val context = log4j2Context()
          context.getClass.getMethod("setConfigLocation", classOf[java.net.URI])
            .invoke(context, url.toURI)
        }
      case Log4j1Factory if isLog4j1Unconfigured =>
        load("org/apache/spark/log4j-defaults.properties") { url =>
          Class.forName("org.apache.log4j.PropertyConfigurator")
            .getMethod("configure", classOf[URL]).invoke(null, url)
        }
      case _ => // configured already, or another slf4j binding with its own configuration
    }
  }

  // scalastyle:off println
  private def load(profile: String)(configure: URL => Unit): Unit = {
    Option(getClass.getClassLoader.getResource(profile)) match {
      case Some(url) =>
        configure(url)
        System.err.println(s"Using Spark's default log4j profile: $profile")
      case None =>
        System.err.println(s"Spark was unable to load $profile")
    }
  }
  // scalastyle:on println

  private def log4j2Context(): AnyRef =
    Class.forName("org.apache.logging.log4j.LogManager")
      .getMethod("getContext", classOf[Boolean]).invoke(null, java.lang.Boolean.FALSE)

  // As Spark's Logging.islog4j2DefaultConfigured: log4j 2 runs on its built-in default when the
  // root logger has no appender, or one appender at ERROR under the DefaultConfiguration.
  private def isLog4j2Unconfigured: Boolean = {
    val root = Class.forName("org.apache.logging.log4j.LogManager")
      .getMethod("getRootLogger").invoke(null)
    val appenders = root.getClass.getMethod("getAppenders").invoke(root)
      .asInstanceOf[java.util.Map[_, _]]
    val error = Class.forName("org.apache.logging.log4j.Level").getField("ERROR").get(null)
    appenders.isEmpty || (appenders.size == 1 &&
      root.getClass.getMethod("getLevel").invoke(root) == error && {
        val context = log4j2Context()
        val config = context.getClass.getMethod("getConfiguration").invoke(context)
        Class.forName("org.apache.logging.log4j.core.config.DefaultConfiguration")
          .isInstance(config)
      })
  }

  // As Spark 3.2's Logging: log4j 1.2 is unconfigured when the root logger has no appender.
  private def isLog4j1Unconfigured: Boolean = {
    val root = Class.forName("org.apache.log4j.LogManager").getMethod("getRootLogger").invoke(null)
    !root.getClass.getMethod("getAllAppenders").invoke(root)
      .asInstanceOf[java.util.Enumeration[_]].hasMoreElements
  }
}
