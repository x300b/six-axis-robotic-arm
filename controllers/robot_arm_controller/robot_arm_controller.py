"""Webots controller and localhost command bridge for the 6-DOF robot arm."""

import json
import math
import select
import socket
import time

from controller import Supervisor


TIME_STEP = 32
HOST = "127.0.0.1"
PORT = 8765
PROTOCOL_VERSION = 1

JOINT_SPEED = 0.3
GRIPPER_SPEED = 0.006
CONVEYOR_SPEED = 0.05
HOME_POSITION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
GRIPPER_OPEN_POSITION = 0.06
GRIPPER_CLOSED_POSITION = 0.0

POSITION_TOLERANCE = 0.015
GRIPPER_TOLERANCE = 0.002
CONTACT_THRESHOLD = 0.15
CONTACT_DEBOUNCE_STEPS = 5
GRIPPER_SENSOR_RANGE_TOLERANCE = 0.0005
GRIPPER_SENSOR_NAMES = ("left_finger_sensor", "right_finger_sensor")
# Mirrored physical axes make both raw joint coordinates increase while opening.
# left logical = 1.0 * left raw + 0.0
# right logical = 1.0 * right raw + 0.0
GRIPPER_RAW_SCALES = (1.0, 1.0)
GRIPPER_RAW_OFFSETS = (0.0, 0.0)
MAX_REQUEST_BYTES = 16_384
CLIENT_TIMEOUT = 0.25


class BilateralContactVerifier:
    """Debounce two force sensors without using finger position as grasp evidence."""

    def __init__(self, threshold, debounce_steps):
        if threshold <= 0:
            raise ValueError("contact threshold must be positive.")
        if debounce_steps < 2:
            raise ValueError("contact debounce must span multiple simulation steps.")
        self.threshold = float(threshold)
        self.debounce_steps = int(debounce_steps)
        self.reset()

    @staticmethod
    def _valid_force(value):
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
        )

    def reset(self):
        self.left_contact = False
        self.right_contact = False
        self.stable_steps = 0
        self.grasp_verified = False
        self.last_grasp_error = None

    def update(self, left_force, right_force, gripper_state):
        left_valid = self._valid_force(left_force)
        right_valid = self._valid_force(right_force)
        self.left_contact = left_valid and abs(left_force) >= self.threshold
        self.right_contact = right_valid and abs(right_force) >= self.threshold
        bilateral_contact = self.left_contact and self.right_contact
        was_verified = self.grasp_verified

        if gripper_state not in ("closing", "closed"):
            self.stable_steps = 0
            self.grasp_verified = False
            self.last_grasp_error = (
                "contact_lost" if was_verified and not bilateral_contact else None
            )
        elif bilateral_contact:
            self.stable_steps = min(
                self.stable_steps + 1,
                self.debounce_steps,
            )
            self.grasp_verified = self.stable_steps >= self.debounce_steps
            self.last_grasp_error = (
                None if self.grasp_verified else "contact_debouncing"
            )
        else:
            self.stable_steps = 0
            self.grasp_verified = False
            if was_verified:
                self.last_grasp_error = "contact_lost"
            elif not left_valid or not right_valid:
                self.last_grasp_error = "touch_sensor_unavailable"
            elif self.left_contact != self.right_contact:
                self.last_grasp_error = "bilateral_contact_required"
            else:
                self.last_grasp_error = "no_bilateral_contact"

        return {
            "left_contact": self.left_contact,
            "right_contact": self.right_contact,
            "grasp_verified": self.grasp_verified,
            "last_grasp_error": self.last_grasp_error,
            "stable_steps": self.stable_steps,
        }


class RobotArmController:
    """Own the Webots devices and service local JSON requests."""

    def __init__(self, robot):
        self.robot = robot
        self.started_at = time.monotonic()
        self.last_error = None
        self.last_action = "startup"
        self.paused = (
            self.robot.simulationGetMode() == self.robot.SIMULATION_MODE_PAUSE
        )
        self.reset_pending = False

        self.joint_motors = [
            self._required_device(f"joint{index}") for index in range(1, 7)
        ]
        self.joint_sensors = [
            self._required_device(f"joint{index}_sensor") for index in range(1, 7)
        ]
        self.gripper_motors = [
            self._required_device("left_finger_motor"),
            self._required_device("right_finger_motor"),
        ]
        self.gripper_sensors = [
            self._required_device("left_finger_sensor"),
            self._required_device("right_finger_sensor"),
        ]
        self.gripper_touch_sensors = [
            self._required_device("left_finger_touch"),
            self._required_device("right_finger_touch"),
        ]
        self.grasp_verifier = BilateralContactVerifier(
            CONTACT_THRESHOLD,
            CONTACT_DEBOUNCE_STEPS,
        )
        self.left_finger_contact = False
        self.right_finger_contact = False
        self.grasp_verified = False
        self.last_grasp_error = None
        self.finger_contact_forces = [None, None]
        self.raw_finger_positions = [None, None]
        self.gripper_sensor_error = None
        self.gripper_sensor_corrections = []
        self.gripper_initialized = False

        self.joint_limits = [
            (motor.getMinPosition(), motor.getMaxPosition())
            for motor in self.joint_motors
        ]
        self.joint_targets = list(HOME_POSITION)
        self.gripper_target = GRIPPER_CLOSED_POSITION
        self.gripper_state = "closed"

        self._configure_devices()
        self._command_joint_targets(HOME_POSITION)
        self.server_socket = self._create_server_socket()

    def _required_device(self, name):
        device = self.robot.getDevice(name)
        if device is None:
            raise RuntimeError(f'Required Webots device "{name}" was not found.')
        return device

    def _configure_devices(self):
        for motor in self.joint_motors:
            motor.setVelocity(JOINT_SPEED)
        for sensor in self.joint_sensors:
            sensor.enable(TIME_STEP)

        for motor in self.gripper_motors:
            motor.setVelocity(GRIPPER_SPEED)
        for sensor in self.gripper_sensors:
            sensor.enable(TIME_STEP)
        for sensor in self.gripper_touch_sensors:
            sensor.enable(TIME_STEP)

    def _create_server_socket(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((HOST, PORT))
            server.listen(8)
            server.setblocking(False)
        except OSError as error:
            server.close()
            self.last_error = f"Unable to bind {HOST}:{PORT}: {error}"
            print(self.last_error)
            return None

        print(f"Robot arm command bridge listening on {HOST}:{PORT}")
        return server

    @staticmethod
    def _sensor_values(sensors):
        values = []
        for sensor in sensors:
            try:
                value = float(sensor.getValue())
            except (TypeError, ValueError, RuntimeError):
                value = None
            if value is not None and not math.isfinite(value):
                value = None
            values.append(value)
        return values

    def _simulation_mode_name(self):
        mode = self.robot.simulationGetMode()
        if mode == self.robot.SIMULATION_MODE_PAUSE:
            return "paused"
        if mode == self.robot.SIMULATION_MODE_FAST:
            return "fast"
        return "real_time"

    def _robot_status(self):
        positions = self._sensor_values(self.joint_sensors)
        finger_positions = self._update_gripper_state()
        self._update_grasp_verification()

        if all(position is not None for position in positions):
            moving = any(
                abs(position - target) > POSITION_TOLERANCE
                for position, target in zip(positions, self.joint_targets)
            )
        else:
            moving = None

        gripper_moving = self.gripper_state in ("opening", "closing")

        return {
            "connected": True,
            "protocol_version": PROTOCOL_VERSION,
            "controller": "robot_arm_controller",
            "endpoint": f"{HOST}:{PORT}",
            "simulation_mode": self._simulation_mode_name(),
            "simulation_time": self.robot.getTime(),
            "uptime_seconds": round(time.monotonic() - self.started_at, 3),
            "joint_positions": positions,
            "joint_targets": list(self.joint_targets),
            "joint_limits": [list(limit) for limit in self.joint_limits],
            "moving": moving,
            "gripper_state": self.gripper_state,
            "left_finger_contact": self.left_finger_contact,
            "right_finger_contact": self.right_finger_contact,
            "grasp_verified": self.grasp_verified,
            "last_grasp_error": self.last_grasp_error,
            "sensor_range_error": self.gripper_sensor_error,
            "gripper": {
                "state": self.gripper_state,
                "moving": gripper_moving,
                "finger_positions": finger_positions,
                "raw_finger_positions": list(self.raw_finger_positions),
                "sensor_range_error": self.gripper_sensor_error,
                "sensor_corrections": list(self.gripper_sensor_corrections),
                "initialized_from_sensors": self.gripper_initialized,
                "contact_forces": list(self.finger_contact_forces),
                "left_finger_contact": self.left_finger_contact,
                "right_finger_contact": self.right_finger_contact,
                "grasp_verified": self.grasp_verified,
                "last_grasp_error": self.last_grasp_error,
                "contact_threshold": CONTACT_THRESHOLD,
                "contact_stable_steps": self.grasp_verifier.stable_steps,
                "contact_debounce_steps": CONTACT_DEBOUNCE_STEPS,
                "target": self.gripper_target,
                "open_position": GRIPPER_OPEN_POSITION,
                "closed_position": GRIPPER_CLOSED_POSITION,
            },
            "last_action": self.last_action,
            "last_error": self.last_error,
        }

    def _validate_joint_targets(self, positions):
        if not isinstance(positions, list) or len(positions) != 6:
            raise ValueError("positions must be a JSON list containing exactly 6 values.")

        validated = []
        for index, (value, limits) in enumerate(
            zip(positions, self.joint_limits), start=1
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"joint{index} target must be a number.")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"joint{index} target must be finite.")

            minimum, maximum = limits
            if minimum < maximum and not minimum <= value <= maximum:
                raise ValueError(
                    f"joint{index} target {value} is outside [{minimum}, {maximum}]."
                )
            validated.append(value)
        return validated

    def _command_joint_targets(self, positions):
        targets = self._validate_joint_targets(list(positions))
        for motor, target in zip(self.joint_motors, targets):
            motor.setPosition(target)
        self.joint_targets = targets

    @staticmethod
    def _logical_to_raw_finger_position(index, logical_position):
        scale = GRIPPER_RAW_SCALES[index]
        offset = GRIPPER_RAW_OFFSETS[index]
        return (logical_position - offset) / scale

    def _read_normalized_gripper_positions(self):
        self.raw_finger_positions = self._sensor_values(self.gripper_sensors)
        normalized = []
        errors = []
        corrections = []

        for index, (name, raw_position) in enumerate(
            zip(GRIPPER_SENSOR_NAMES, self.raw_finger_positions)
        ):
            if raw_position is None:
                errors.append(
                    {
                        "type": "sensor_unavailable",
                        "sensor": name,
                        "raw_value": None,
                    }
                )
                normalized.append(None)
                continue

            logical_position = (
                GRIPPER_RAW_SCALES[index] * raw_position
                + GRIPPER_RAW_OFFSETS[index]
            )
            if (
                logical_position
                < GRIPPER_CLOSED_POSITION - GRIPPER_SENSOR_RANGE_TOLERANCE
                or logical_position
                > GRIPPER_OPEN_POSITION + GRIPPER_SENSOR_RANGE_TOLERANCE
            ):
                errors.append(
                    {
                        "type": "sensor_range_error",
                        "sensor": name,
                        "raw_value": raw_position,
                        "logical_value": logical_position,
                        "expected_logical_range": [
                            GRIPPER_CLOSED_POSITION,
                            GRIPPER_OPEN_POSITION,
                        ],
                    }
                )
                normalized.append(None)
                continue

            corrected_position = min(
                GRIPPER_OPEN_POSITION,
                max(GRIPPER_CLOSED_POSITION, logical_position),
            )
            if corrected_position != logical_position:
                corrections.append(
                    {
                        "sensor": name,
                        "raw_value": raw_position,
                        "logical_value": logical_position,
                        "corrected_value": corrected_position,
                    }
                )
            normalized.append(corrected_position)

        self.gripper_sensor_error = errors[0] if errors else None
        self.gripper_sensor_corrections = corrections
        return normalized

    def _initialize_gripper_from_sensors(self):
        finger_positions = self._read_normalized_gripper_positions()
        if not all(position is not None for position in finger_positions):
            return finger_positions

        for index, (motor, logical_position) in enumerate(
            zip(self.gripper_motors, finger_positions)
        ):
            motor.setVelocity(GRIPPER_SPEED)
            motor.setPosition(
                self._logical_to_raw_finger_position(index, logical_position)
            )

        self.gripper_target = sum(finger_positions) / len(finger_positions)
        if all(
            abs(position - GRIPPER_CLOSED_POSITION) <= GRIPPER_TOLERANCE
            for position in finger_positions
        ):
            self.gripper_state = "closed"
            self.gripper_target = GRIPPER_CLOSED_POSITION
        elif all(
            abs(position - GRIPPER_OPEN_POSITION) <= GRIPPER_TOLERANCE
            for position in finger_positions
        ):
            self.gripper_state = "open"
            self.gripper_target = GRIPPER_OPEN_POSITION
        elif self.gripper_target >= (
            GRIPPER_CLOSED_POSITION + GRIPPER_OPEN_POSITION
        ) / 2:
            self.gripper_state = "open"
        else:
            self.gripper_state = "closed"

        self.gripper_initialized = True
        self.grasp_verifier.reset()
        return finger_positions

    def _update_gripper_state(self):
        if not getattr(self, "gripper_initialized", True):
            finger_positions = self._initialize_gripper_from_sensors()
        else:
            finger_positions = self._read_normalized_gripper_positions()
        if not all(position is not None for position in finger_positions):
            return finger_positions

        if self.gripper_state == "opening" and all(
            abs(position - GRIPPER_OPEN_POSITION) <= GRIPPER_TOLERANCE
            for position in finger_positions
        ):
            self.gripper_state = "open"
        elif self.gripper_state == "closing" and all(
            abs(position - GRIPPER_CLOSED_POSITION) <= GRIPPER_TOLERANCE
            for position in finger_positions
        ):
            self.gripper_state = "closed"
        return finger_positions

    def _update_grasp_verification(self):
        if getattr(self, "gripper_sensor_error", None) is not None:
            self.grasp_verifier.reset()
            self.left_finger_contact = False
            self.right_finger_contact = False
            self.grasp_verified = False
            self.last_grasp_error = "sensor_range_error"
            return {
                "left_contact": False,
                "right_contact": False,
                "grasp_verified": False,
                "last_grasp_error": self.last_grasp_error,
                "stable_steps": 0,
            }

        self.finger_contact_forces = self._sensor_values(
            self.gripper_touch_sensors
        )
        result = self.grasp_verifier.update(
            self.finger_contact_forces[0],
            self.finger_contact_forces[1],
            self.gripper_state,
        )
        self.left_finger_contact = result["left_contact"]
        self.right_finger_contact = result["right_contact"]
        self.grasp_verified = result["grasp_verified"]
        self.last_grasp_error = result["last_grasp_error"]
        if self.gripper_state == "closing" and self.grasp_verified:
            self.gripper_state = "closed"
        return result

    def _command_gripper(self, target, force=False):
        finger_positions = self._update_gripper_state()
        if not all(position is not None for position in finger_positions):
            error = self.gripper_sensor_error or {
                "type": "sensor_unavailable"
            }
            raise ValueError(
                f"gripper sensor validation failed: "
                f"{json.dumps(error, separators=(',', ':'))}"
            )
        opening = abs(target - GRIPPER_OPEN_POSITION) <= GRIPPER_TOLERANCE
        motion_state = "opening" if opening else "closing"
        final_state = "open" if opening else "closed"

        if not force and self.gripper_state in ("opening", "closing"):
            return False
        if not force and self.gripper_state == final_state:
            return False

        for motor in self.gripper_motors:
            motor.setVelocity(GRIPPER_SPEED)
        for index, motor in enumerate(self.gripper_motors):
            motor.setPosition(
                self._logical_to_raw_finger_position(index, target)
            )
        self.grasp_verifier.reset()
        self.left_finger_contact = False
        self.right_finger_contact = False
        self.grasp_verified = False
        self.last_grasp_error = None
        self.gripper_target = target
        self.gripper_state = motion_state
        self.gripper_initialized = True
        return True

    def _dispatch(self, action, payload):
        if action == "ping":
            return {
                "connected": True,
                "protocol_version": PROTOCOL_VERSION,
                "controller": "robot_arm_controller",
                "simulation_mode": self._simulation_mode_name(),
                "simulation_time": self.robot.getTime(),
            }

        if action == "get_joint_positions":
            return {
                "positions": self._sensor_values(self.joint_sensors),
                "units": "radians",
                "names": [f"joint{index}" for index in range(1, 7)],
            }

        if action == "set_joint_positions":
            targets = self._validate_joint_targets(payload.get("positions"))
            self._command_joint_targets(targets)
            return {
                "accepted": True,
                "targets": list(self.joint_targets),
                "units": "radians",
            }

        if action == "move_home":
            self._command_joint_targets(HOME_POSITION)
            return {
                "accepted": True,
                "targets": list(self.joint_targets),
                "units": "radians",
            }

        if action == "open_gripper":
            accepted = self._command_gripper(GRIPPER_OPEN_POSITION)
            return {
                "accepted": accepted,
                "ignored": not accepted,
                "state": self.gripper_state,
                "target": self.gripper_target,
                "units": "meters_per_finger",
            }

        if action == "close_gripper":
            accepted = self._command_gripper(GRIPPER_CLOSED_POSITION)
            return {
                "accepted": accepted,
                "ignored": not accepted,
                "state": self.gripper_state,
                "target": self.gripper_target,
                "units": "meters_per_finger",
            }

        if action == "get_robot_status":
            return self._robot_status()

        if action == "pause_simulation":
            self.robot.simulationSetMode(self.robot.SIMULATION_MODE_PAUSE)
            self.paused = True
            return {"accepted": True, "simulation_mode": "paused"}

        if action == "resume_simulation":
            self.robot.simulationSetMode(self.robot.SIMULATION_MODE_REAL_TIME)
            self.paused = False
            return {"accepted": True, "simulation_mode": "real_time"}

        if action == "reset_simulation":
            self.reset_pending = True
            self.joint_targets = list(HOME_POSITION)
            return {
                "accepted": True,
                "reset_requested": True,
                "home_targets": list(HOME_POSITION),
                "gripper_target": GRIPPER_CLOSED_POSITION,
            }

        raise ValueError(f'Unsupported action "{action}".')

    def _process_request(self, request):
        request_id = request.get("request_id") if isinstance(request, dict) else None
        action = request.get("action") if isinstance(request, dict) else None

        try:
            if not isinstance(request, dict):
                raise ValueError("Request must be a JSON object.")
            if request.get("protocol_version") != PROTOCOL_VERSION:
                raise ValueError(
                    f"protocol_version must be {PROTOCOL_VERSION}."
                )
            if not isinstance(action, str) or not action:
                raise ValueError("Request action must be a non-empty string.")

            payload = request.get("payload", {})
            if not isinstance(payload, dict):
                raise ValueError("Request payload must be a JSON object.")

            result = self._dispatch(action, payload)
            self.last_action = action
            self.last_error = None
            return {
                "ok": True,
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "action": action,
                "result": result,
            }
        except Exception as error:
            self.last_error = str(error)
            return {
                "ok": False,
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "action": action,
                "error": {
                    "type": type(error).__name__,
                    "message": str(error),
                },
            }

    def _read_request(self, connection):
        received = bytearray()
        while b"\n" not in received:
            chunk = connection.recv(4096)
            if not chunk:
                break
            received.extend(chunk)
            if len(received) > MAX_REQUEST_BYTES:
                raise ValueError(
                    f"Request exceeds the {MAX_REQUEST_BYTES}-byte limit."
                )

        if not received:
            raise ValueError("Empty request.")
        line = bytes(received).split(b"\n", 1)[0]
        return json.loads(line.decode("utf-8"))

    def _service_requests(self):
        if self.server_socket is None:
            if self.paused:
                time.sleep(0.02)
            return

        timeout = 0.02 if self.paused else 0.0
        try:
            readable, _, _ = select.select([self.server_socket], [], [], timeout)
        except OSError as error:
            self.last_error = f"Socket select failed: {error}"
            return
        if not readable:
            return

        for _ in range(8):
            try:
                connection, address = self.server_socket.accept()
            except BlockingIOError:
                break
            except OSError as error:
                self.last_error = f"Socket accept failed: {error}"
                break

            with connection:
                connection.settimeout(CLIENT_TIMEOUT)
                try:
                    if address[0] != HOST:
                        raise PermissionError("Only IPv4 loopback clients are allowed.")
                    request = self._read_request(connection)
                    response = self._process_request(request)
                except Exception as error:
                    self.last_error = str(error)
                    response = {
                        "ok": False,
                        "protocol_version": PROTOCOL_VERSION,
                        "request_id": None,
                        "action": None,
                        "error": {
                            "type": type(error).__name__,
                            "message": str(error),
                        },
                    }

                try:
                    encoded = (
                        json.dumps(
                            response,
                            allow_nan=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    ).encode("utf-8")
                    connection.sendall(encoded)
                except (OSError, ValueError) as error:
                    self.last_error = f"Unable to send response: {error}"

    def _after_step(self):
        if self.reset_pending:
            self.reset_pending = False
            self.robot.simulationReset()
            return

        self._update_gripper_state()
        self._update_grasp_verification()

    def run(self):
        try:
            while True:
                self._service_requests()
                step_duration = 0 if self.paused else TIME_STEP
                if self.robot.step(step_duration) == -1:
                    break
                self._after_step()
        finally:
            if self.server_socket is not None:
                self.server_socket.close()


class ConveyorBeltController:
    """Run the factory conveyor continuously in velocity-control mode."""

    def __init__(self, robot):
        self.robot = robot
        self.motor = self.robot.getDevice("conveyor_motor")
        if self.motor is None:
            raise RuntimeError('Required Webots device "conveyor_motor" was not found.')
        self.motor.setPosition(float("inf"))
        self.motor.setVelocity(CONVEYOR_SPEED)

    def run(self):
        while self.robot.step(TIME_STEP) != -1:
            pass


def main():
    controller_robot = Supervisor()
    if controller_robot.getName() == "conveyor_belt":
        ConveyorBeltController(controller_robot).run()
    else:
        RobotArmController(controller_robot).run()


if __name__ == "__main__":
    main()
