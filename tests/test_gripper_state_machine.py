import importlib.util
import sys
import types
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTROLLER_PATH = (
    PROJECT_ROOT
    / "controllers"
    / "robot_arm_controller"
    / "robot_arm_controller.py"
)


def load_controller_module():
    controller_stub = types.ModuleType("controller")
    controller_stub.Supervisor = object
    sys.modules.setdefault("controller", controller_stub)
    spec = importlib.util.spec_from_file_location(
        "robot_arm_controller_state_test",
        CONTROLLER_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


controller_module = load_controller_module()


class FakeMotor:
    def __init__(self):
        self.velocities = []
        self.positions = []

    def setVelocity(self, value):
        self.velocities.append(value)

    def setPosition(self, value):
        self.positions.append(value)


class FakeSensor:
    def __init__(self, value):
        self.value = value

    def getValue(self):
        return self.value


def make_controller(state, sensor_value):
    controller = object.__new__(controller_module.RobotArmController)
    controller.gripper_state = state
    controller.gripper_target = (
        controller_module.GRIPPER_OPEN_POSITION
        if state in ("opening", "open")
        else controller_module.GRIPPER_CLOSED_POSITION
    )
    controller.gripper_motors = [FakeMotor(), FakeMotor()]
    controller.gripper_sensors = [
        FakeSensor(sensor_value),
        FakeSensor(sensor_value),
    ]
    controller.grasp_verifier = controller_module.BilateralContactVerifier(
        controller_module.CONTACT_THRESHOLD,
        controller_module.CONTACT_DEBOUNCE_STEPS,
    )
    controller.left_finger_contact = False
    controller.right_finger_contact = False
    controller.grasp_verified = False
    controller.last_grasp_error = None
    return controller


class GripperStateMachineTests(unittest.TestCase):
    def test_speed_and_full_travel_time(self):
        self.assertEqual(controller_module.GRIPPER_SPEED, 0.006)
        travel = (
            controller_module.GRIPPER_OPEN_POSITION
            - controller_module.GRIPPER_CLOSED_POSITION
        )
        self.assertAlmostEqual(travel / controller_module.GRIPPER_SPEED, 10.0)

    def test_duplicate_open_is_ignored_while_opening(self):
        controller = make_controller("opening", 0.03)
        accepted = controller._command_gripper(
            controller_module.GRIPPER_OPEN_POSITION
        )
        self.assertFalse(accepted)
        self.assertFalse(controller.gripper_motors[0].positions)

    def test_reverse_is_ignored_while_opening(self):
        controller = make_controller("opening", 0.03)
        accepted = controller._command_gripper(
            controller_module.GRIPPER_CLOSED_POSITION
        )
        self.assertFalse(accepted)
        self.assertEqual(controller.gripper_state, "opening")

    def test_reverse_is_ignored_while_closing(self):
        controller = make_controller("closing", 0.03)
        accepted = controller._command_gripper(
            controller_module.GRIPPER_OPEN_POSITION
        )
        self.assertFalse(accepted)
        self.assertEqual(controller.gripper_state, "closing")

    def test_duplicate_terminal_commands_are_ignored(self):
        open_controller = make_controller(
            "open",
            controller_module.GRIPPER_OPEN_POSITION,
        )
        self.assertFalse(
            open_controller._command_gripper(
                controller_module.GRIPPER_OPEN_POSITION
            )
        )
        closed_controller = make_controller(
            "closed",
            controller_module.GRIPPER_CLOSED_POSITION,
        )
        self.assertFalse(
            closed_controller._command_gripper(
                controller_module.GRIPPER_CLOSED_POSITION
            )
        )

    def test_new_motion_reapplies_slow_velocity(self):
        controller = make_controller(
            "open",
            controller_module.GRIPPER_OPEN_POSITION,
        )
        accepted = controller._command_gripper(
            controller_module.GRIPPER_CLOSED_POSITION
        )
        self.assertTrue(accepted)
        self.assertEqual(controller.gripper_state, "closing")
        for motor in controller.gripper_motors:
            self.assertEqual(motor.velocities, [0.006])
            self.assertEqual(motor.positions, [0.0])

    def test_joint_targets_outside_preserved_limits_are_rejected(self):
        controller = object.__new__(controller_module.RobotArmController)
        controller.joint_limits = [
            (-3.14159, 3.14159),
            (-1.5708, 1.5708),
            (-2.2, 2.2),
            (-3.14159, 3.14159),
            (-1.5708, 1.5708),
            (-3.14159, 3.14159),
        ]
        with self.assertRaises(ValueError):
            controller._validate_joint_targets(
                [3.2, 0.0, 0.0, 0.0, 0.0, 0.0]
            )
        self.assertEqual(
            controller._validate_joint_targets(
                [0.8, -0.5, 0.7, 0.4, -0.3, 0.6]
            ),
            [0.8, -0.5, 0.7, 0.4, -0.3, 0.6],
        )


if __name__ == "__main__":
    unittest.main()
