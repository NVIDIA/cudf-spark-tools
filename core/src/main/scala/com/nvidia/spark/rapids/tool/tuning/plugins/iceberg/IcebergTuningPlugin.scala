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

package com.nvidia.spark.rapids.tool.tuning.plugins.iceberg

import com.nvidia.spark.rapids.tool.plugins.ConditionTrait
import com.nvidia.spark.rapids.tool.tuning.AutoTuner
import com.nvidia.spark.rapids.tool.tuning.plugins.BaseTuningPlugin

/**
 * Activates when the application has Iceberg scans with input.
 * Catalog settings alone do not show whether the application read Iceberg data.
 */
class IcebergTuningPlugin(tunerInst: AutoTuner) extends BaseTuningPlugin(tunerInst) {
  override val activationCond: ConditionTrait[AutoTuner] =
    (tuner: AutoTuner) => tuner.appInfoProvider.scanInputs.iceberg.nonEmpty
}
