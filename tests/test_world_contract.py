import hashlib
import math
import re
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_ROOT = PROJECT_ROOT / "backups" / "before_phase2_physics"
WORLD_PATH = PROJECT_ROOT / "worlds" / "robot_arm.wbt"
SNAPSHOT_WORLD_PATH = SNAPSHOT_ROOT / "worlds" / "robot_arm.wbt"
CONTROLLER_PATH = (
    PROJECT_ROOT
    / "controllers"
    / "robot_arm_controller"
    / "robot_arm_controller.py"
)
SNAPSHOT_CONTROLLER_PATH = (
    SNAPSHOT_ROOT
    / "controllers"
    / "robot_arm_controller"
    / "robot_arm_controller.py"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_blocks(text, pattern):
    return "\n".join(
        re.sub(r"\s+", " ", match.group(0)).strip()
        for match in re.finditer(pattern, text, re.DOTALL)
    )


def block_end(text, start):
    opening = text.index("{", start)
    depth = 0
    in_string = False
    escaped = False
    for index in range(opening, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index
    raise AssertionError("unbalanced node block")


def top_level_robot_suffix(text):
    start = text.index("\nRobot {") + 1
    return text[block_end(text, start) + 1 :]


def matmul(left, right):
    return [
        [
            sum(left[row][index] * right[index][column] for index in range(3))
            for column in range(3)
        ]
        for row in range(3)
    ]


def matvec(matrix, vector):
    return [
        sum(matrix[row][index] * vector[index] for index in range(3))
        for row in range(3)
    ]


def add(left, right):
    return [left[index] + right[index] for index in range(3)]


def rotation_x(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]


def rotation_y(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]


def rotation_z(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]


def dot(left, right):
    return sum(left[index] * right[index] for index in range(3))


def subtract(left, right):
    return [left[index] - right[index] for index in range(3)]


def norm_squared(vector):
    return dot(vector, vector)


def segment_distance(first_start, first_end, second_start, second_end):
    first_direction = subtract(first_end, first_start)
    second_direction = subtract(second_end, second_start)
    offset = subtract(first_start, second_start)
    first_length = norm_squared(first_direction)
    second_length = norm_squared(second_direction)
    cross = dot(first_direction, second_direction)
    first_offset = dot(first_direction, offset)
    second_offset = dot(second_direction, offset)
    denominator = first_length * second_length - cross * cross
    small = 1e-12

    first_parameter = 0.0
    if denominator > small:
        first_parameter = min(
            1.0,
            max(
                0.0,
                (cross * second_offset - first_offset * second_length)
                / denominator,
            ),
        )
    second_parameter = (
        cross * first_parameter + second_offset
    ) / second_length
    if second_parameter < 0.0:
        second_parameter = 0.0
        first_parameter = min(1.0, max(0.0, -first_offset / first_length))
    elif second_parameter > 1.0:
        second_parameter = 1.0
        first_parameter = min(
            1.0,
            max(0.0, (cross - first_offset) / first_length),
        )

    first_closest = add(
        first_start,
        [component * first_parameter for component in first_direction],
    )
    second_closest = add(
        second_start,
        [component * second_parameter for component in second_direction],
    )
    return math.sqrt(norm_squared(subtract(first_closest, second_closest)))


def arm_segments(pose):
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    axes = (
        rotation_z,
        rotation_y,
        rotation_y,
        rotation_z,
        rotation_y,
        rotation_z,
    )
    lengths = (0.56, 0.60, 0.55, 0.36, 0.30, 0.40)
    position = [0.0, 0.0, 0.1]
    orientation = identity
    points = [position]
    for angle, axis_rotation, length in zip(pose, axes, lengths):
        orientation = matmul(orientation, axis_rotation(angle))
        position = add(position, matvec(orientation, [0, 0, length]))
        points.append(position)
    return list(zip(points[:-1], points[1:]))


class WorldContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = WORLD_PATH.read_text(encoding="utf-8")
        cls.snapshot_world = SNAPSHOT_WORLD_PATH.read_text(encoding="utf-8")

    def test_exactly_six_arm_motors_and_sensors(self):
        motors = re.findall(
            r'RotationalMotor\s*\{.*?name\s+"(joint[1-6])"',
            self.world,
            re.DOTALL,
        )
        sensors = re.findall(
            r'PositionSensor\s*\{.*?name\s+"(joint[1-6]_sensor)"',
            self.world,
            re.DOTALL,
        )
        self.assertEqual(motors, [f"joint{index}" for index in range(1, 7)])
        self.assertEqual(
            sensors,
            [f"joint{index}_sensor" for index in range(1, 7)],
        )

    def test_joint_and_slider_contracts_are_unchanged(self):
        hinge_pattern = (
            r"HingeJoint\s*\{\s*jointParameters\s+HingeJointParameters\s*\{"
            r".*?\}\s*device\s*\[.*?\]\s*endPoint\s+Solid\s*\{\s*translation"
            r"\s+[^\r\n]+"
        )
        slider_pattern = (
            r"SliderJoint\s*\{\s*jointParameters\s+JointParameters\s*\{"
            r".*?\}\s*device\s*\[.*?\]\s*endPoint\s+Solid\s*\{\s*translation"
            r"\s+[^\r\n]+"
        )
        self.assertEqual(
            normalized_blocks(self.world, hinge_pattern),
            normalized_blocks(self.snapshot_world, hinge_pattern),
        )
        self.assertEqual(
            normalized_blocks(self.world, slider_pattern),
            normalized_blocks(self.snapshot_world, slider_pattern),
        )

    def test_gripper_devices_and_touch_sensors(self):
        for name in (
            "left_finger_motor",
            "right_finger_motor",
            "left_finger_sensor",
            "right_finger_sensor",
            "left_finger_touch",
            "right_finger_touch",
        ):
            self.assertEqual(self.world.count(f'"{name}"'), 1)
        gripper_proto = (
            PROJECT_ROOT / "protos" / "LinkageGripper.proto"
        ).read_text(encoding="utf-8")
        self.assertIn("TouchSensor {", gripper_proto)
        self.assertIn('type "force"', gripper_proto)
        self.assertRegex(gripper_proto, r"lookupTable\s*\[\s*\]")
        self.assertIn("resolution 0.001", gripper_proto)
        self.assertIn('contactMaterial "gripper_pad"', gripper_proto)
        self.assertIn("padRotation 0 1 0 -1.5708", self.world)
        self.assertIn("padRotation 0 1 0 1.5708", self.world)

    def test_controller_mcp_and_environment_contracts(self):
        controller_text = CONTROLLER_PATH.read_text()
        snapshot_controller_text = SNAPSHOT_CONTROLLER_PATH.read_text()
        self.assertIn('HOST = "127.0.0.1"', controller_text)
        self.assertIn("PORT = 8765", controller_text)
        for status_field in (
            "gripper_state",
            "left_finger_contact",
            "right_finger_contact",
            "grasp_verified",
            "last_grasp_error",
        ):
            self.assertIn(f'"{status_field}"', controller_text)
        for action in (
            "ping",
            "get_joint_positions",
            "set_joint_positions",
            "move_home",
            "open_gripper",
            "close_gripper",
            "get_robot_status",
            "pause_simulation",
            "resume_simulation",
            "reset_simulation",
        ):
            self.assertIn(f'"{action}"', controller_text)
        self.assertEqual(
            top_level_robot_suffix(self.world),
            top_level_robot_suffix(self.snapshot_world),
        )
        factory_floor_start = self.world.index(
            "Solid {\n  translation 0 0 -0.04"
        )
        snapshot_floor_start = self.snapshot_world.index(
            "Solid {\n  translation 0 0 -0.04"
        )
        factory_floor_end = self.world.index("\nRobot {", factory_floor_start)
        snapshot_floor_end = self.snapshot_world.index(
            "\nRobot {",
            snapshot_floor_start,
        )
        self.assertEqual(
            self.world[factory_floor_start:factory_floor_end],
            self.snapshot_world[
                snapshot_floor_start:snapshot_floor_end
            ],
        )
        self.assertEqual(
            sha256(PROJECT_ROOT / ".cursor" / "mcp.json"),
            sha256(SNAPSHOT_ROOT / ".cursor" / "mcp.json"),
        )
        self.assertEqual(
            sha256(PROJECT_ROOT / "mcp_server" / "robot_arm_mcp_server.py"),
            sha256(
                SNAPSHOT_ROOT
                / "mcp_server"
                / "robot_arm_mcp_server.py"
            ),
        )
        for constant in ("JOINT_SPEED", "CONVEYOR_SPEED"):
            current_value = re.search(
                rf"^{constant}\s*=\s*([^\r\n]+)",
                controller_text,
                re.MULTILINE,
            ).group(1)
            snapshot_value = re.search(
                rf"^{constant}\s*=\s*([^\r\n]+)",
                snapshot_controller_text,
                re.MULTILINE,
            ).group(1)
            self.assertEqual(current_value, snapshot_value)
        current_conveyor_class = controller_text[
            controller_text.index("class ConveyorBeltController:")
            : controller_text.index("\ndef main():")
        ]
        snapshot_conveyor_class = snapshot_controller_text[
            snapshot_controller_text.index("class ConveyorBeltController:")
            : snapshot_controller_text.index("\ncontroller_robot =")
        ]
        self.assertEqual(
            current_conveyor_class.strip(),
            snapshot_conveyor_class.strip(),
        )

    def test_conservative_gravity_torque_budget(self):
        gravity = 9.81
        finger_and_pad_mass = 2 * (0.09 + 0.015)
        shoulder_moment = (
            1.00 * 0.30
            + 0.70 * (0.60 + 0.275)
            + 0.40 * (0.60 + 0.55 + 0.180)
            + 0.28 * (0.60 + 0.55 + 0.36 + 0.150)
            + 0.35 * (0.60 + 0.55 + 0.36 + 0.30 + 0.080)
            + finger_and_pad_mass
            * (0.60 + 0.55 + 0.36 + 0.30 + 0.15 + 0.12)
        )
        elbow_moment = (
            0.70 * 0.275
            + 0.40 * (0.55 + 0.180)
            + 0.28 * (0.55 + 0.36 + 0.150)
            + 0.35 * (0.55 + 0.36 + 0.30 + 0.080)
            + finger_and_pad_mass * (0.55 + 0.36 + 0.30 + 0.15 + 0.12)
        )
        wrist_moment = (
            0.28 * 0.150
            + 0.35 * (0.30 + 0.080)
            + finger_and_pad_mass * (0.30 + 0.15 + 0.12)
        )
        self.assertLess(shoulder_moment * gravity, 35.0)
        self.assertLess(elbow_moment * gravity, 25.0)
        self.assertLess(wrist_moment * gravity, 8.0)

    def test_world_and_proto_delimiters(self):
        paths = [
            WORLD_PATH,
            PROJECT_ROOT / "protos" / "LowCostServoArm.proto",
            PROJECT_ROOT / "protos" / "HobbyServo.proto",
            PROJECT_ROOT / "protos" / "LinkageGripper.proto",
            PROJECT_ROOT / "protos" / "CableSleeve.proto",
        ]
        for path in paths:
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.splitlines()[0], "#VRML_SIM R2025a utf8")
            scrubbed = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
            scrubbed = re.sub(r"(?m)#.*$", "", scrubbed)
            stack = []
            pairs = {"}": "{", "]": "["}
            for character in scrubbed:
                if character in "[{":
                    stack.append(character)
                elif character in "]}":
                    self.assertTrue(stack, path)
                    self.assertEqual(stack.pop(), pairs[character], path)
            self.assertFalse(stack, path)

    def test_representative_pose_clearances(self):
        poses = (
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.8, -0.5, 0.7, 0.4, -0.3, 0.6),
            (-0.6, 0.35, -0.45, -0.4, 0.25, -0.5),
        )
        radii = (0.115, 0.115, 0.115, 0.11, 0.10, 0.09)
        for pose in poses:
            segments = arm_segments(pose)
            for first in range(len(segments)):
                for second in range(first + 2, len(segments)):
                    distance = segment_distance(
                        *segments[first],
                        *segments[second],
                    )
                    required = radii[first] + radii[second]
                    self.assertGreater(
                        distance,
                        required,
                        msg=(
                            f"pose {pose}, segments {first + 1} and "
                            f"{second + 1}: {distance} <= {required}"
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
