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

import logging
import os
import sys
import time
from queue import Queue
from typing import Any

import numpy as np

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.model.kinematics import RobotKinematics

from ..teleoperator import Teleoperator
from .configuration_keyboard import (
    CVWebcamEndEffectorSO101TeleopConfig,
    KeyboardEndEffectorSO101TeleopConfig,
    KeyboardEndEffectorTeleopConfig,
    KeyboardTeleopConfig,
)

try:
    import cv2
    CV_AVAILABLE = True
except ImportError:
    cv2 = None
    CV_AVAILABLE = False
    logging.warning("opencv-python not available. CV teleoperation will not work.")

try:
    import mediapipe as mp
    if hasattr(mp, 'solutions'):
        MP_SOLUTIONS_AVAILABLE = True
    else:
        MP_SOLUTIONS_AVAILABLE = False
        logging.warning(
            "MediaPipe 0.10.x detected - 'solutions' API not available. "
            "Please install an older version: pip install 'mediapipe==0.9.3.0'"
        )
except ImportError:
    mp = None
    MP_SOLUTIONS_AVAILABLE = False
    logging.warning("mediapipe not available. CV teleoperation will not work.")
except Exception as e:
    mp = None
    MP_SOLUTIONS_AVAILABLE = False
    logging.warning(f"Error importing mediapipe: {e}. CV teleoperation will not work.")

PYNPUT_AVAILABLE = True
try:
    if ("DISPLAY" not in os.environ) and ("linux" in sys.platform):
        logging.info("No DISPLAY set. Skipping pynput import.")
        raise ImportError("pynput blocked intentionally due to no display.")

    from pynput import keyboard
except ImportError:
    keyboard = None
    PYNPUT_AVAILABLE = False
except Exception as e:
    keyboard = None
    PYNPUT_AVAILABLE = False
    logging.info(f"Could not import pynput: {e}")


class KeyboardTeleop(Teleoperator):
    """
    Teleop class to use keyboard inputs for control.
    """

    config_class = KeyboardTeleopConfig
    name = "keyboard"

    def __init__(self, config: KeyboardTeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = config.type

        self.event_queue = Queue()
        self.current_pressed = {}
        self.listener = None
        self.logs = {}

    @property
    def action_features(self) -> dict:
        return {
            "dtype": "float32",
            "shape": (len(self.arm),),
            "names": {"motors": list(self.arm.motors)},
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return PYNPUT_AVAILABLE and isinstance(self.listener, keyboard.Listener) and self.listener.is_alive()

    @property
    def is_calibrated(self) -> bool:
        pass

    def connect(self) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(
                "Keyboard is already connected. Do not run `robot.connect()` twice."
            )

        if PYNPUT_AVAILABLE:
            logging.info("pynput is available - enabling local keyboard listener.")
            self.listener = keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self.listener.start()
        else:
            logging.info("pynput not available - skipping local keyboard listener.")
            self.listener = None

    def calibrate(self) -> None:
        pass

    def _on_press(self, key):
        if hasattr(key, "char"):
            self.event_queue.put((key.char, True))

    def _on_release(self, key):
        if hasattr(key, "char"):
            self.event_queue.put((key.char, False))
        if key == keyboard.Key.esc:
            logging.info("ESC pressed, disconnecting.")
            self.disconnect()

    def _drain_pressed_keys(self):
        while not self.event_queue.empty():
            key_char, is_pressed = self.event_queue.get_nowait()
            self.current_pressed[key_char] = is_pressed

    def configure(self):
        pass

    def get_action(self) -> dict[str, Any]:
        before_read_t = time.perf_counter()

        if not self.is_connected:
            raise DeviceNotConnectedError(
                "KeyboardTeleop is not connected. You need to run `connect()` before `get_action()`."
            )

        self._drain_pressed_keys()

        # Generate action based on current key states
        action = {key for key, val in self.current_pressed.items() if val}
        self.logs["read_pos_dt_s"] = time.perf_counter() - before_read_t

        return dict.fromkeys(action, None)

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "KeyboardTeleop is not connected. You need to run `robot.connect()` before `disconnect()`."
            )
        if self.listener is not None:
            self.listener.stop()


class KeyboardEndEffectorTeleop(KeyboardTeleop):
    """
    Teleop class to use keyboard inputs for end effector control.
    Designed to be used with the `So100FollowerEndEffector` robot.
    """

    config_class = KeyboardEndEffectorTeleopConfig
    name = "keyboard_ee"

    def __init__(self, config: KeyboardEndEffectorTeleopConfig):
        super().__init__(config)
        self.config = config
        self.misc_keys_queue = Queue()

    @property
    def action_features(self) -> dict:
        if self.config.use_gripper:
            return {
                "dtype": "float32",
                "shape": (4,),
                "names": {"delta_x": 0, "delta_y": 1, "delta_z": 2, "gripper": 3},
            }
        else:
            return {
                "dtype": "float32",
                "shape": (3,),
                "names": {"delta_x": 0, "delta_y": 1, "delta_z": 2},
            }

    def _on_press(self, key):
        if hasattr(key, "char"):
            key = key.char
        self.event_queue.put((key, True))

    def _on_release(self, key):
        if hasattr(key, "char"):
            key = key.char
        self.event_queue.put((key, False))

    def get_action(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "KeyboardTeleop is not connected. You need to run `connect()` before `get_action()`."
            )

        self._drain_pressed_keys()
        delta_x = 0.0
        delta_y = 0.0
        delta_z = 0.0
        gripper_action = 1.0

        # Generate action based on current key states
        for key, val in self.current_pressed.items():
            if key == keyboard.Key.up:
                delta_y = -int(val)
            elif key == keyboard.Key.down:
                delta_y = int(val)
            elif key == keyboard.Key.left:
                delta_x = int(val)
            elif key == keyboard.Key.right:
                delta_x = -int(val)
            elif key == keyboard.Key.shift:
                delta_z = -int(val)
            elif key == keyboard.Key.shift_r:
                delta_z = int(val)
            elif key == keyboard.Key.ctrl_r:
                # Gripper actions are expected to be between 0 (close), 1 (stay), 2 (open)
                gripper_action = int(val) + 1
            elif key == keyboard.Key.ctrl_l:
                gripper_action = int(val) - 1
            elif val:
                # If the key is pressed, add it to the misc_keys_queue
                # this will record key presses that are not part of the delta_x, delta_y, delta_z
                # this is useful for retrieving other events like interventions for RL, episode success, etc.
                self.misc_keys_queue.put(key)

        self.current_pressed.clear()

        action_dict = {
            "delta_x": delta_x,
            "delta_y": delta_y,
            "delta_z": delta_z,
        }

        if self.config.use_gripper:
            action_dict["gripper"] = gripper_action

        return action_dict


class KeyboardEndEffectorSO101Teleop(KeyboardEndEffectorTeleop):
    """
    Teleop class for keyboard end-effector control that works directly with SO101Follower robot.
    This teleoperator converts end-effector deltas to joint space actions internally.
    """

    config_class = KeyboardEndEffectorSO101TeleopConfig
    name = "keyboard_ee_so101"

    def __init__(self, config: KeyboardEndEffectorSO101TeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot = None
        self.kinematics = None
        self.current_joint_pos = None
        self.current_ee_pos = None

    def set_robot(self, robot):
        """Set the robot reference for reading current joint positions."""
        self.robot = robot
        if self.robot is not None:
            joint_names = list(self.robot.bus.motors.keys())
            self.kinematics = RobotKinematics(
                urdf_path=self.config.urdf_path,
                target_frame_name=self.config.target_frame_name,
                joint_names=joint_names,
            )

    @property
    def action_features(self) -> dict:
        if self.robot is None:
            return {
                "dtype": "float32",
                "shape": (6,),
                "names": {
                    "shoulder_pan.pos": 0,
                    "shoulder_lift.pos": 1,
                    "elbow_flex.pos": 2,
                    "wrist_flex.pos": 3,
                    "wrist_roll.pos": 4,
                    "gripper.pos": 5,
                },
            }
        return {f"{motor}.pos": float for motor in self.robot.bus.motors}

    def get_action(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "KeyboardTeleop is not connected. You need to run `connect()` before `get_action()`."
            )

        if self.robot is None:
            raise DeviceNotConnectedError(
                "Robot reference not set. Call set_robot() before using this teleoperator."
            )

        if not self.robot.is_connected:
            raise DeviceNotConnectedError("Robot is not connected.")

        ee_action = super().get_action()

        if self.current_joint_pos is None:
            current_joint_pos = self.robot.bus.sync_read("Present_Position")
            self.current_joint_pos = np.array(
                [current_joint_pos[name] for name in self.robot.bus.motors.keys()]
            )

        if self.current_ee_pos is None:
            self.current_ee_pos = self.kinematics.forward_kinematics(self.current_joint_pos)

        delta_ee = np.array(
            [
                ee_action["delta_x"] * self.config.end_effector_step_sizes["x"],
                ee_action["delta_y"] * self.config.end_effector_step_sizes["y"],
                ee_action["delta_z"] * self.config.end_effector_step_sizes["z"],
            ],
            dtype=np.float32,
        )

        desired_ee_pos = np.eye(4)
        desired_ee_pos[:3, :3] = self.current_ee_pos[:3, :3]
        desired_ee_pos[:3, 3] = self.current_ee_pos[:3, 3] + delta_ee

        target_joint_values_in_degrees = self.kinematics.inverse_kinematics(
            self.current_joint_pos, desired_ee_pos
        )

        joint_action = {
            f"{key}.pos": target_joint_values_in_degrees[i]
            for i, key in enumerate(self.robot.bus.motors.keys())
        }

        if self.config.use_gripper and "gripper" in ee_action:
            joint_action["gripper.pos"] = np.clip(
                self.current_joint_pos[-1]
                + (ee_action["gripper"] - 1) * self.config.max_gripper_pos,
                5,
                self.config.max_gripper_pos,
            )
        else:
            joint_action["gripper.pos"] = self.current_joint_pos[-1]

        self.current_ee_pos = desired_ee_pos.copy()
        self.current_joint_pos = target_joint_values_in_degrees.copy()
        self.current_joint_pos[-1] = joint_action["gripper.pos"]

        return joint_action


class CVWebcamEndEffectorSO101Teleop(KeyboardEndEffectorSO101Teleop):
    """
    Teleop class for CV-based end-effector control using webcam hand tracking.
    Extends KeyboardEndEffectorSO101Teleop to use computer vision instead of keyboard input.
    Uses MediaPipe Hands to track hand position and convert to end-effector deltas.
    """

    config_class = CVWebcamEndEffectorSO101TeleopConfig
    name = "cv_webcam_ee_so101"

    def __init__(self, config: CVWebcamEndEffectorSO101TeleopConfig):
        super().__init__(config)
        self.config = config
        
        if not CV_AVAILABLE:
            raise ImportError(
                "CV dependencies not available. Install with: pip install opencv-python mediapipe"
            )
        
        self.cap = None
        self.hands = None
        self.mp_hands = None
        self._initialized = False
        
        self.smoothed_delta = np.array([0.0, 0.0, 0.0])
        self.smoothed_gripper = 1.0
        self.reference_position = None

    def connect(self) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(
                "CV Webcam teleop is already connected. Do not run `connect()` twice."
            )
        
        if not CV_AVAILABLE:
            raise ImportError(
                "opencv-python not available. Install with: pip install opencv-python"
            )
        
        if not MP_SOLUTIONS_AVAILABLE:
            raise ImportError(
                "MediaPipe 'solutions' API not available. MediaPipe 0.10.x removed this API. "
                "Your script requires the old API. Options:\n"
                "1. Use a different hand tracking method\n"
                "2. Update the code to use MediaPipe Tasks API (mediapipe.tasks)\n"
                "3. The old MediaPipe versions are no longer available on PyPI"
            )
        
        try:
            self.cap = cv2.VideoCapture(self.config.webcam_index)
            if not self.cap.isOpened():
                logging.warning(f"Unable to open webcam (index {self.config.webcam_index}). Trying index 0...")
                self.cap = cv2.VideoCapture(0)
                if not self.cap.isOpened():
                    raise RuntimeError("Unable to open any webcam.")
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            mp_hands = mp.solutions.hands
            self.mp_hands = mp_hands
            self.hands = mp_hands.Hands(
                model_complexity=1,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            
            self._initialized = True
            logging.info("CV Webcam teleop connected successfully.")
            
        except Exception as e:
            logging.error(f"Error initializing CV webcam teleop: {e}")
            raise

    @property
    def is_connected(self) -> bool:
        return self._initialized and self.cap is not None and self.cap.isOpened()

    def disconnect(self) -> None:
        if not self.is_connected:
            return
        
        try:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
        except Exception as e:
            logging.warning(f"Error releasing webcam: {e}")
        
        try:
            cv2.destroyAllWindows()
        except Exception as e:
            logging.warning(f"Error destroying CV windows: {e}")
        
        try:
            if self.hands is not None:
                self.hands.close()
                self.hands = None
        except Exception as e:
            logging.warning(f"Error closing MediaPipe: {e}")
        
        self._initialized = False
        logging.info("CV Webcam teleop disconnected.")

    def _read_frame(self):
        if not self._initialized or self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        frame = cv2.flip(frame, 1)
        return frame

    def _extract_hand_landmarks(self, frame):
        if not self._initialized or self.hands is None:
            return None
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        if not results.multi_hand_landmarks:
            return None
        return results.multi_hand_landmarks[0]

    def _compute_ee_action_from_hand(self, hand_landmarks, frame_shape):
        h, w, _ = frame_shape
        
        lm = hand_landmarks
        idx_tip = lm.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        thumb_tip = lm.landmark[self.mp_hands.HandLandmark.THUMB_TIP]
        wrist = lm.landmark[self.mp_hands.HandLandmark.WRIST]
        
        if self.reference_position is None:
            self.reference_position = np.array([idx_tip.x, idx_tip.y, idx_tip.z])
            return {"delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0, "gripper": 1.0}
        
        x_norm = 2.0 * (idx_tip.x - 0.5)
        y_norm = 2.0 * (0.5 - idx_tip.y)
        z_raw = idx_tip.z
        z_norm = np.clip(-z_raw, -1.0, 1.0)
        
        dx = float(np.clip(x_norm * self.config.sensitivity, -1.0, 1.0))
        dy = float(np.clip(y_norm * self.config.sensitivity, -1.0, 1.0))
        dz = float(np.clip(z_norm * self.config.sensitivity, -1.0, 1.0))
        
        self.smoothed_delta = (
            self.config.smoothing_alpha * self.smoothed_delta
            + (1 - self.config.smoothing_alpha) * np.array([dx, dy, dz])
        )
        
        dist_xy = np.sqrt(
            (idx_tip.x - thumb_tip.x) ** 2 + (idx_tip.y - thumb_tip.y) ** 2
        )
        
        if dist_xy < self.config.pinch_threshold:
            gripper_val = 0.0
        else:
            gripper_val = 2.0
        
        self.smoothed_gripper = (
            self.config.smoothing_alpha * self.smoothed_gripper
            + (1 - self.config.smoothing_alpha) * gripper_val
        )
        
        if self.config.debug:
            try:
                frame = self._read_frame()
                if frame is not None:
                    cv2.putText(
                        frame,
                        f"dx: {self.smoothed_delta[0]:.2f} dy: {self.smoothed_delta[1]:.2f} dz: {self.smoothed_delta[2]:.2f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"gripper: {self.smoothed_gripper:.2f}",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.imshow("CV Webcam Teleop", frame)
                    cv2.waitKey(1)
            except Exception as e:
                if self.config.debug:
                    logging.debug(f"Could not display debug window: {e}")
        
        return {
            "delta_x": float(self.smoothed_delta[0]),
            "delta_y": float(self.smoothed_delta[1]),
            "delta_z": float(self.smoothed_delta[2]),
            "gripper": float(self.smoothed_gripper),
        }

    def get_action(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "CV Webcam teleop is not connected. You need to run `connect()` before `get_action()`."
            )
        
        if self.robot is None:
            raise DeviceNotConnectedError(
                "Robot reference not set. Call set_robot() before using this teleoperator."
            )
        
        if not self.robot.is_connected:
            raise DeviceNotConnectedError("Robot is not connected.")
        
        frame = self._read_frame()
        if frame is None:
            ee_action = {"delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0, "gripper": self.smoothed_gripper}
            self.reference_position = None
        else:
            hand_lm = self._extract_hand_landmarks(frame)
            if hand_lm is None:
                ee_action = {"delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0, "gripper": self.smoothed_gripper}
                self.reference_position = None
            else:
                ee_action = self._compute_ee_action_from_hand(hand_lm, frame.shape)
        
        if self.current_joint_pos is None:
            current_joint_pos = self.robot.bus.sync_read("Present_Position")
            self.current_joint_pos = np.array(
                [current_joint_pos[name] for name in self.robot.bus.motors.keys()]
            )
        
        if self.current_ee_pos is None:
            self.current_ee_pos = self.kinematics.forward_kinematics(self.current_joint_pos)
        
        delta_ee = np.array(
            [
                ee_action["delta_x"] * self.config.end_effector_step_sizes["x"],
                ee_action["delta_y"] * self.config.end_effector_step_sizes["y"],
                ee_action["delta_z"] * self.config.end_effector_step_sizes["z"],
            ],
            dtype=np.float32,
        )
        
        desired_ee_pos = np.eye(4)
        desired_ee_pos[:3, :3] = self.current_ee_pos[:3, :3]
        desired_ee_pos[:3, 3] = self.current_ee_pos[:3, 3] + delta_ee
        
        target_joint_values_in_degrees = self.kinematics.inverse_kinematics(
            self.current_joint_pos, desired_ee_pos
        )
        
        joint_action = {
            f"{key}.pos": target_joint_values_in_degrees[i]
            for i, key in enumerate(self.robot.bus.motors.keys())
        }
        
        if self.config.use_gripper and "gripper" in ee_action:
            joint_action["gripper.pos"] = np.clip(
                self.current_joint_pos[-1]
                + (ee_action["gripper"] - 1) * self.config.max_gripper_pos,
                5,
                self.config.max_gripper_pos,
            )
        else:
            joint_action["gripper.pos"] = self.current_joint_pos[-1]
        
        self.current_ee_pos = desired_ee_pos.copy()
        self.current_joint_pos = target_joint_values_in_degrees.copy()
        self.current_joint_pos[-1] = joint_action["gripper.pos"]
        
        return joint_action
