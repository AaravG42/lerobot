#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("keyboard")
@dataclass
class KeyboardTeleopConfig(TeleoperatorConfig):
    # TODO(Steven): Consider setting in here the keys that we want to capture/listen
    mock: bool = False


@TeleoperatorConfig.register_subclass("keyboard_ee")
@dataclass
class KeyboardEndEffectorTeleopConfig(KeyboardTeleopConfig):
    use_gripper: bool = True


@TeleoperatorConfig.register_subclass("keyboard_ee_so101")
@dataclass
class KeyboardEndEffectorSO101TeleopConfig(KeyboardTeleopConfig):
    urdf_path: str = "./so101_new_calib.urdf"
    use_gripper: bool = True
    target_frame_name: str = "gripper_frame_link"
    end_effector_step_sizes: dict[str, float] = field(
        default_factory=lambda: {"x": 0.02, "y": 0.02, "z": 0.02}
    )
    max_gripper_pos: float = 50


@TeleoperatorConfig.register_subclass("cv_webcam_ee_so101")
@dataclass
class CVWebcamEndEffectorSO101TeleopConfig(KeyboardEndEffectorSO101TeleopConfig):
    sensitivity: float = 0.8
    smoothing_alpha: float = 0.7
    webcam_index: int = 0
    debug: bool = False
    pinch_threshold: float = 0.04
