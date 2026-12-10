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

import scala.collection.mutable
import scala.util.{Failure, Success, Try}

import org.apache.spark.internal.Logging

/**
 * Helper object to load the JsonAPI implementation that works with the runtime's json4s, once.
 */
object JsonAPIHelper extends Logging {
  private val PROBE_JSON = """{"a":1}"""

  /**
   * The implementations, by name, in the order they are tried.
   */
  private[stubs] val candidates: Seq[(String, () => JsonAPI)] = Seq(
    "json4s 3.x" -> (() => new Json4s3API()),
    "json4s 4.x" -> (() => new Json4s4API()))

  /**
   * Builds an implementation and checks that it reads a JSON field.
   *
   * Building one for the other json4s line fails with a ClassNotFoundException or a
   * NoSuchMethodException, so a NonFatal catch is enough. A LinkageError escapes: it means the
   * implementation names a json4s class directly.
   *
   * @return the implementation, or the error that stopped it
   */
  private[stubs] def probe(build: () => JsonAPI): Try[JsonAPI] = {
    Try(build()).flatMap { candidate =>
      val read = candidate.readIntField(PROBE_JSON, "a")
      if (read.contains(1)) {
        Success(candidate)
      } else {
        Failure(new IllegalStateException(s"Read $read from $PROBE_JSON"))
      }
    }
  }

  private def loadRuntimeJsonAPI(): JsonAPI = {
    val failures = mutable.ArrayBuffer[Throwable]()
    val picked = candidates.iterator.map { case (name, build) => (name, probe(build)) }.find {
      case (_, Success(_)) => true
      case (_, Failure(e)) =>
        failures += e
        false
    }
    picked match {
      case Some((name, Success(api))) =>
        logDebug(s"Using runtime API [$name] to read and write JSON")
        api
      case _ =>
        val e = new IllegalStateException("No runtime JSON API works with this json4s. Tried: " +
          candidates.map(_._1).mkString(", "))
        failures.foreach(e.addSuppressed)
        throw e
    }
  }

  // Caches the API, so that each call reuses the members it looked up.
  lazy val api: JsonAPI = loadRuntimeJsonAPI()
}
