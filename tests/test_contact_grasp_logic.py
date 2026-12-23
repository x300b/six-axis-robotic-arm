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
        "robot_arm_controller_contact_test",
        CONTROLLER_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


controller_module = load_controller_module()


class ContactGraspLogicTests(unittest.TestCase):
    def setUp(self):
        self.verifier = controller_module.BilateralContactVerifier(
            controller_module.CONTACT_THRESHOLD,
            controller_module.CONTACT_DEBOUNCE_STEPS,
        )

    def test_empty_gripper_closure_is_not_a_grasp(self):
        for _ in range(controller_module.CONTACT_DEBOUNCE_STEPS + 2):
            result = self.verifier.update(0.0, 0.0, "closed")
        self.assertFalse(result["grasp_verified"])
        self.assertEqual(result["last_grasp_error"], "no_bilateral_contact")

    def test_one_sided_contact_is_not_a_grasp(self):
        for _ in range(controller_module.CONTACT_DEBOUNCE_STEPS + 2):
            result = self.verifier.update(0.2, 0.0, "closing")
        self.assertTrue(result["left_contact"])
        self.assertFalse(result["right_contact"])
        self.assertFalse(result["grasp_verified"])
        self.assertEqual(
            result["last_grasp_error"],
            "bilateral_contact_required",
        )

    def test_bilateral_contact_requires_all_debounce_steps(self):
        for _ in range(controller_module.CONTACT_DEBOUNCE_STEPS - 1):
            result = self.verifier.update(0.2, 0.2, "closing")
            self.assertFalse(result["grasp_verified"])
        result = self.verifier.update(0.2, 0.2, "closing")
        self.assertTrue(result["grasp_verified"])
        self.assertIsNone(result["last_grasp_error"])

    def test_force_projection_sign_does_not_change_contact_detection(self):
        for _ in range(controller_module.CONTACT_DEBOUNCE_STEPS):
            result = self.verifier.update(-0.2, 0.2, "closing")
        self.assertTrue(result["grasp_verified"])

    def test_contact_loss_clears_verified_grasp(self):
        for _ in range(controller_module.CONTACT_DEBOUNCE_STEPS):
            result = self.verifier.update(0.2, 0.2, "closed")
        self.assertTrue(result["grasp_verified"])

        result = self.verifier.update(0.2, 0.0, "closed")
        self.assertFalse(result["grasp_verified"])
        self.assertEqual(result["last_grasp_error"], "contact_lost")

    def test_finger_position_is_not_part_of_verifier_api(self):
        result = self.verifier.update(0.0, 0.0, "closed")
        self.assertNotIn("finger_position", result)
        self.assertFalse(result["grasp_verified"])

    def test_verified_contact_completes_physical_close(self):
        controller = object.__new__(controller_module.RobotArmController)
        controller.gripper_state = "closing"
        controller.gripper_touch_sensors = [
            types.SimpleNamespace(getValue=lambda: 0.2),
            types.SimpleNamespace(getValue=lambda: 0.2),
        ]
        controller.grasp_verifier = self.verifier
        controller.left_finger_contact = False
        controller.right_finger_contact = False
        controller.grasp_verified = False
        controller.last_grasp_error = None
        controller.finger_contact_forces = [None, None]
        for _ in range(controller_module.CONTACT_DEBOUNCE_STEPS):
            controller._update_grasp_verification()
        self.assertTrue(controller.grasp_verified)
        self.assertEqual(controller.gripper_state, "closed")


if __name__ == "__main__":
    unittest.main()
