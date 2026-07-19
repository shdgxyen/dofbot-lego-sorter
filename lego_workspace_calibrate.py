#!/usr/bin/env python3
"""Calibrate pixel-to-arm XY mapping without closing the gripper."""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import argparse
import math
import time

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from Arm_Lib import Arm_Device
from dofbot_interface.srv import Kinemarics


OPEN_ANGLE = 60
VIEW_POSE = [90.0, 130.0, 0.0, 0.0, 90.0, float(OPEN_ANGLE)]
PITCH_RADIANS = math.radians(60.0)
HOVER_Z = 0.070
ALIGN_Z = 0.055

SAFE_PIXEL_RECT = (140, 100, 520, 255)
SAFE_ARM_X = (0.150, 0.230)
SAFE_ARM_Y = (-0.055, 0.065)
GUIDE_COLUMNS = (170, 330, 490)
GUIDE_ROWS = (120, 185, 250)
GUIDE_POINTS = tuple((x, y) for y in GUIDE_ROWS for x in GUIDE_COLUMNS)

MIN_CALIBRATION_POINTS = 9
MIN_POINT_DISTANCE_PX = 40.0
MIN_HULL_AREA_PX2 = 25000.0
RANSAC_THRESHOLD_M = 0.003
CALIBRATION_PATH = Path.home() / "lego_workspace_calibration.yaml"


class WorkspaceCalibration(Node):
    def __init__(self, enable_arm=True):
        super().__init__("lego_workspace_calibration")

        config_path = (
            Path(get_package_share_directory("dofbot_sorting"))
            / "config"
            / "offset.yaml"
        )
        config = yaml.safe_load(config_path.read_text())
        self.x_offset = float(config["x_offset"])
        self.y_offset = float(config["y_offset"])

        self.bridge = CvBridge()
        self.latest_frame = None
        self.frame_sequence = 0
        self.processed_sequence = -1
        self.history = deque(maxlen=10)
        self.last_detection = None

        self.create_subscription(Image, "/image_raw", self.image_callback, 1)
        self.ik_client = self.create_client(Kinemarics, "dofbot_kinemarics")
        if not self.ik_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("dofbot_kinemarics service is unavailable")

        self.points = []
        self.validation_points = []
        self.homography = None
        self.fit_stats = None
        self.load_data()

        self.arm = None
        self.state = "view"
        self.pending_mode = None
        self.pending_pixel = None
        self.pending_initial_xy = None
        self.current_xy = None
        self.current_z = HOVER_Z
        self.step_m = 0.002

        if enable_arm:
            self.arm = Arm_Device("/dev/ttyUSB0")
            self.arm.Arm_serial_set_torque(1)
            time.sleep(0.5)
            self.move_pose(VIEW_POSE, 3000)

        self.get_logger().info(
            f"Loaded {len(self.points)} calibration points and "
            f"{len(self.validation_points)} validation points"
        )

    def image_callback(self, message):
        self.latest_frame = self.bridge.imgmsg_to_cv2(message, "bgr8")
        self.frame_sequence += 1

    @staticmethod
    def detect_red(frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask_low = cv2.inRange(hsv, (0, 90, 70), (12, 255, 255))
        mask_high = cv2.inRange(hsv, (168, 90, 70), (179, 255, 255))
        mask = cv2.bitwise_or(mask_low, mask_high)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None

        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < 500:
            return None

        x, y, width, height = cv2.boundingRect(contour)
        center_x = x + width // 2
        center_y = y + height // 2
        return center_x, center_y, x, y, width, height, area

    def update_detection(self, frame):
        detection = self.detect_red(frame)
        if detection is None:
            self.history.clear()
            self.last_detection = None
            return None, False

        center_x, center_y = detection[:2]
        self.history.append((center_x, center_y))
        self.last_detection = detection

        stable = False
        if len(self.history) == self.history.maxlen:
            samples = np.asarray(self.history, dtype=np.float32)
            stable = bool(np.max(np.std(samples, axis=0)) <= 3.5)
        return detection, stable

    def factory_pixel_to_arm(self, center_x, center_y):
        arm_y = ((320.0 - center_x) / 4000.0) + self.y_offset
        arm_x = (
            ((480.0 - center_y) / 3000.0) * 0.8
            + 0.15
            + self.x_offset
        )
        return float(arm_x), float(arm_y)

    def calibrated_pixel_to_arm(self, center_x, center_y):
        if self.homography is None:
            raise RuntimeError("No fitted homography is available")
        source = np.array([center_x, center_y, 1.0], dtype=np.float64)
        target = self.homography @ source
        if abs(target[2]) < 1e-9:
            raise RuntimeError("Homography produced an invalid coordinate")
        return float(target[0] / target[2]), float(target[1] / target[2])

    @staticmethod
    def pixel_is_safe(center_x, center_y):
        left, top, right, bottom = SAFE_PIXEL_RECT
        return left <= center_x <= right and top <= center_y <= bottom

    @staticmethod
    def arm_xy_is_safe(arm_x, arm_y):
        return (
            SAFE_ARM_X[0] <= arm_x <= SAFE_ARM_X[1]
            and SAFE_ARM_Y[0] <= arm_y <= SAFE_ARM_Y[1]
        )

    def point_is_new(self, center_x, center_y):
        for point in self.points:
            old_x, old_y = point["pixel"]
            if math.hypot(center_x - old_x, center_y - old_y) < MIN_POINT_DISTANCE_PX:
                return False
        return True

    def solve_ik(self, arm_x, arm_y, arm_z):
        if not self.arm_xy_is_safe(arm_x, arm_y):
            raise RuntimeError(
                f"Target outside arm safety bounds: x={arm_x:.4f}, y={arm_y:.4f}"
            )

        request = Kinemarics.Request()
        request.tar_x = float(arm_x)
        request.tar_y = float(arm_y)
        request.tar_z = float(arm_z)
        request.roll = 0.0
        request.pitch = PITCH_RADIANS
        request.yaw = 0.0
        request.kin_name = "ik"

        future = self.ik_client.call_async(request)
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)

        if not future.done() or future.result() is None:
            raise RuntimeError("IK service timed out")

        response = future.result()
        raw = [
            response.joint1,
            response.joint2,
            response.joint3,
            response.joint4,
        ]
        if all(abs(value) < 0.001 for value in raw):
            raise RuntimeError("IK solver returned no solution")

        joints = [
            response.joint1,
            180.0 - response.joint2,
            180.0 - response.joint3,
            180.0 - response.joint4,
            90.0,
            float(OPEN_ANGLE),
        ]
        lower_limits = (5.0, 5.0, 3.0, 3.0)
        upper_limits = (175.0, 175.0, 175.0, 175.0)
        if not all(
            lower <= value <= upper
            for value, lower, upper in zip(joints[:4], lower_limits, upper_limits)
        ):
            raise RuntimeError(f"IK produced unsafe joints: {joints[:4]}")
        return joints

    def move_pose(self, joints, duration_ms):
        if self.arm is None:
            raise RuntimeError("Arm movement is disabled")
        self.arm.Arm_serial_set_torque(1)
        time.sleep(0.1)
        self.arm.Arm_serial_servo_write6_array(joints, duration_ms)
        time.sleep(duration_ms / 1000.0 + 0.35)

    def move_xy(self, arm_x, arm_y, arm_z, duration_ms):
        joints = self.solve_ik(arm_x, arm_y, arm_z)
        self.move_pose(joints, duration_ms)
        self.current_xy = [float(arm_x), float(arm_y)]
        self.current_z = float(arm_z)

    def start_alignment(self, detection, mode):
        center_x, center_y = detection[:2]
        if not self.pixel_is_safe(center_x, center_y):
            raise RuntimeError("LEGO is outside the initial safe pixel rectangle")
        if mode == "calibrate" and not self.point_is_new(center_x, center_y):
            raise RuntimeError("This point is too close to an existing calibration point")

        if mode == "calibrate":
            arm_x, arm_y = self.factory_pixel_to_arm(center_x, center_y)
        else:
            if not self.pixel_inside_calibrated_polygon(center_x, center_y):
                raise RuntimeError("Validation point is outside the calibrated polygon")
            arm_x, arm_y = self.calibrated_pixel_to_arm(center_x, center_y)

        self.solve_ik(arm_x, arm_y, HOVER_Z)
        self.solve_ik(arm_x, arm_y, ALIGN_Z)

        self.pending_mode = mode
        self.pending_pixel = [float(center_x), float(center_y)]
        self.pending_initial_xy = [float(arm_x), float(arm_y)]
        self.get_logger().info(
            f"{mode} pixel=({center_x}, {center_y}) -> "
            f"x={arm_x:.5f}, y={arm_y:.5f}"
        )
        self.move_xy(arm_x, arm_y, HOVER_Z, 2400)
        self.state = "align"
        self.history.clear()

    def adjust_xy(self, delta_x, delta_y):
        if self.current_xy is None:
            raise RuntimeError("No active alignment target")
        new_x = self.current_xy[0] + delta_x
        new_y = self.current_xy[1] + delta_y
        self.move_xy(new_x, new_y, self.current_z, 550)
        self.get_logger().info(
            f"Adjusted to x={new_x:.5f}, y={new_y:.5f}, "
            f"z={self.current_z:.3f}"
        )

    def lower_for_alignment(self):
        if self.current_xy is None or self.current_z <= ALIGN_Z + 1e-6:
            return
        self.move_xy(self.current_xy[0], self.current_xy[1], ALIGN_Z, 1400)
        self.get_logger().info("Lowered to precise alignment height")

    def raise_to_hover(self):
        if self.current_xy is None or self.current_z >= HOVER_Z - 1e-6:
            return
        self.move_xy(self.current_xy[0], self.current_xy[1], HOVER_Z, 1400)
        self.get_logger().info("Raised to safe hover height")

    def finish_alignment(self):
        if self.current_z > ALIGN_Z + 1e-6:
            raise RuntimeError("Press N to lower before saving the alignment")

        timestamp = datetime.now(timezone.utc).isoformat()
        if self.pending_mode == "calibrate":
            self.points.append(
                {
                    "pixel": [round(value, 3) for value in self.pending_pixel],
                    "arm_xy_m": [round(value, 6) for value in self.current_xy],
                    "recorded_at": timestamp,
                }
            )
            self.homography = None
            self.fit_stats = None
            self.get_logger().info(
                f"Saved calibration point {len(self.points)}/{MIN_CALIBRATION_POINTS}"
            )
        else:
            error_m = math.hypot(
                self.current_xy[0] - self.pending_initial_xy[0],
                self.current_xy[1] - self.pending_initial_xy[1],
            )
            self.validation_points.append(
                {
                    "pixel": [round(value, 3) for value in self.pending_pixel],
                    "predicted_arm_xy_m": [
                        round(value, 6) for value in self.pending_initial_xy
                    ],
                    "corrected_arm_xy_m": [
                        round(value, 6) for value in self.current_xy
                    ],
                    "error_mm": round(error_m * 1000.0, 3),
                    "recorded_at": timestamp,
                }
            )
            self.get_logger().info(f"Validation correction: {error_m * 1000.0:.2f} mm")

        self.save_data()
        self.return_to_view()

    def return_to_view(self):
        if self.current_xy is not None and self.current_z < HOVER_Z - 1e-6:
            self.move_xy(self.current_xy[0], self.current_xy[1], HOVER_Z, 1400)
        self.move_pose(VIEW_POSE, 2600)
        self.state = "view"
        self.pending_mode = None
        self.pending_pixel = None
        self.pending_initial_xy = None
        self.current_xy = None
        self.current_z = HOVER_Z
        self.history.clear()

    def undo_last_point(self):
        if not self.points:
            raise RuntimeError("There are no calibration points to undo")
        removed = self.points.pop()
        self.homography = None
        self.fit_stats = None
        self.validation_points = []
        self.save_data()
        self.get_logger().info(f"Removed point at pixel {removed['pixel']}")

    def fit_homography(self):
        if len(self.points) < MIN_CALIBRATION_POINTS:
            raise RuntimeError(
                f"Need {MIN_CALIBRATION_POINTS} points; currently have {len(self.points)}"
            )

        source = np.asarray([point["pixel"] for point in self.points], np.float64)
        target = np.asarray(
            [point["arm_xy_m"] for point in self.points], np.float64
        )
        hull = cv2.convexHull(source.astype(np.float32))
        hull_area = float(cv2.contourArea(hull))
        if hull_area < MIN_HULL_AREA_PX2:
            raise RuntimeError(
                f"Calibration points cover only {hull_area:.0f} px^2; spread them wider"
            )

        matrix, inlier_mask = cv2.findHomography(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=RANSAC_THRESHOLD_M,
            maxIters=3000,
            confidence=0.995,
        )
        if matrix is None or inlier_mask is None:
            raise RuntimeError("Homography fitting failed")

        projected = cv2.perspectiveTransform(
            source.reshape(-1, 1, 2), matrix
        ).reshape(-1, 2)
        errors = np.linalg.norm(projected - target, axis=1)
        inliers = inlier_mask.reshape(-1).astype(bool)
        if np.count_nonzero(inliers) < 7:
            raise RuntimeError("Too few consistent calibration points")

        self.homography = matrix
        self.fit_stats = {
            "point_count": int(len(source)),
            "inlier_count": int(np.count_nonzero(inliers)),
            "mean_error_mm": round(float(np.mean(errors[inliers]) * 1000.0), 3),
            "max_error_mm": round(float(np.max(errors[inliers]) * 1000.0), 3),
            "hull_area_px2": round(hull_area, 1),
        }
        self.validation_points = []
        self.save_data()
        self.get_logger().info(
            "Homography fitted: "
            f"mean={self.fit_stats['mean_error_mm']:.2f} mm, "
            f"max={self.fit_stats['max_error_mm']:.2f} mm"
        )

    def calibrated_polygon(self):
        if len(self.points) < 3:
            return None
        source = np.asarray([point["pixel"] for point in self.points], np.float32)
        return cv2.convexHull(source).reshape(-1, 2)

    def pixel_inside_calibrated_polygon(self, center_x, center_y):
        polygon = self.calibrated_polygon()
        if self.homography is None or polygon is None:
            return False
        return cv2.pointPolygonTest(
            polygon.reshape(-1, 1, 2),
            (float(center_x), float(center_y)),
            False,
        ) >= 0

    def serialize_data(self):
        polygon = self.calibrated_polygon()
        return {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "factory_offsets": {
                "x_offset": self.x_offset,
                "y_offset": self.y_offset,
            },
            "motion": {
                "pitch_deg": 60.0,
                "hover_z_m": HOVER_Z,
                "align_z_m": ALIGN_Z,
                "open_angle_deg": OPEN_ANGLE,
            },
            "safety": {
                "pixel_rect": list(SAFE_PIXEL_RECT),
                "arm_x_m": list(SAFE_ARM_X),
                "arm_y_m": list(SAFE_ARM_Y),
            },
            "calibration_points": self.points,
            "homography_pixel_to_arm_xy": (
                self.homography.tolist() if self.homography is not None else None
            ),
            "calibrated_polygon_pixels": (
                polygon.astype(float).tolist() if polygon is not None else None
            ),
            "fit": self.fit_stats,
            "validation_points": self.validation_points,
        }

    def save_data(self):
        temporary = CALIBRATION_PATH.with_suffix(".yaml.tmp")
        temporary.write_text(
            yaml.safe_dump(self.serialize_data(), sort_keys=False),
            encoding="utf-8",
        )
        temporary.replace(CALIBRATION_PATH)

    def load_data(self):
        if not CALIBRATION_PATH.exists():
            return
        data = yaml.safe_load(CALIBRATION_PATH.read_text(encoding="utf-8")) or {}
        self.points = list(data.get("calibration_points") or [])
        self.validation_points = list(data.get("validation_points") or [])
        matrix = data.get("homography_pixel_to_arm_xy")
        if matrix is not None:
            candidate = np.asarray(matrix, dtype=np.float64)
            if candidate.shape == (3, 3):
                self.homography = candidate
        self.fit_stats = data.get("fit")

    def check_guide_grid(self):
        failures = 0
        for center_x, center_y in GUIDE_POINTS:
            arm_x, arm_y = self.factory_pixel_to_arm(center_x, center_y)
            try:
                hover = self.solve_ik(arm_x, arm_y, HOVER_Z)
                align = self.solve_ik(arm_x, arm_y, ALIGN_Z)
                print(
                    f"VALID pixel=({center_x},{center_y}) "
                    f"xy=({arm_x:.5f},{arm_y:.5f}) "
                    f"hover={[round(value, 1) for value in hover[:4]]} "
                    f"align={[round(value, 1) for value in align[:4]]}"
                )
            except Exception as error:
                failures += 1
                print(f"INVALID pixel=({center_x},{center_y}): {error}")
        return failures


def draw_interface(frame, node, detection, stable):
    left, top, right, bottom = SAFE_PIXEL_RECT
    cv2.rectangle(frame, (left, top), (right, bottom), (150, 150, 150), 1)

    recorded_pixels = [point["pixel"] for point in node.points]
    for index, (guide_x, guide_y) in enumerate(GUIDE_POINTS, start=1):
        covered = any(
            math.hypot(guide_x - point_x, guide_y - point_y) < 65
            for point_x, point_y in recorded_pixels
        )
        color = (0, 180, 0) if covered else (180, 180, 180)
        cv2.circle(frame, (guide_x, guide_y), 9, color, 2)
        cv2.putText(
            frame,
            str(index),
            (guide_x + 11, guide_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )

    for point in node.points:
        point_x, point_y = (int(round(value)) for value in point["pixel"])
        cv2.circle(frame, (point_x, point_y), 5, (0, 255, 0), -1)

    polygon = node.calibrated_polygon()
    if node.homography is not None and polygon is not None:
        cv2.polylines(
            frame,
            [polygon.astype(np.int32).reshape(-1, 1, 2)],
            True,
            (255, 255, 0),
            2,
        )

    if detection is not None:
        center_x, center_y, x, y, width, height, area = detection
        color = (0, 255, 0) if stable else (0, 200, 255)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        cv2.circle(frame, (center_x, center_y), 5, (255, 0, 255), -1)
        cv2.putText(
            frame,
            f"({center_x}, {center_y}) area={int(area)}",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    if node.state == "view":
        status = f"VIEW  points={len(node.points)}/{MIN_CALIBRATION_POINTS}"
        if node.homography is not None:
            status += f"  validation={len(node.validation_points)}"
    else:
        arm_x, arm_y = node.current_xy
        status = (
            f"ALIGN  x={arm_x:.4f} y={arm_y:.4f} "
            f"z={node.current_z:.3f} step={node.step_m * 1000:.0f}mm"
        )

    status_color = (0, 255, 0) if stable and node.state == "view" else (0, 200, 255)
    cv2.putText(
        frame,
        status,
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        status_color,
        2,
    )


def print_controls():
    print("\nLEGO workspace calibration controls")
    print("  VIEW:  H=calibrate point, V=validate fitted map, F=fit, X=undo, Q=quit")
    print("  ALIGN: N=lower, U=raise, W/S=X +/- , A/D=Y +/-")
    print("         1/2/3=step mm, Enter=save, R or Esc=cancel")
    print("  Space never closes the gripper in this program.\n")


def run_ui(node):
    print_controls()
    stable = False
    should_quit = False

    while rclpy.ok() and not should_quit:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.latest_frame is None:
            continue

        frame = node.latest_frame.copy()
        if node.frame_sequence != node.processed_sequence:
            node.processed_sequence = node.frame_sequence
            detection, stable = node.update_detection(frame)
        else:
            detection = node.last_detection

        draw_interface(frame, node, detection, stable)
        cv2.imshow("LEGO Workspace Calibration", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            continue

        try:
            if node.state == "view":
                if key == ord("q"):
                    should_quit = True
                elif key == ord("h"):
                    if not stable or detection is None:
                        raise RuntimeError("Wait for a green stable detection")
                    node.start_alignment(detection, "calibrate")
                    stable = False
                elif key == ord("v"):
                    if not stable or detection is None:
                        raise RuntimeError("Wait for a green stable detection")
                    node.start_alignment(detection, "validate")
                    stable = False
                elif key == ord("f"):
                    node.fit_homography()
                elif key == ord("x"):
                    node.undo_last_point()
            else:
                if key == ord("n"):
                    node.lower_for_alignment()
                elif key == ord("u"):
                    node.raise_to_hover()
                elif key == ord("w"):
                    node.adjust_xy(node.step_m, 0.0)
                elif key == ord("s"):
                    node.adjust_xy(-node.step_m, 0.0)
                elif key == ord("a"):
                    node.adjust_xy(0.0, node.step_m)
                elif key == ord("d"):
                    node.adjust_xy(0.0, -node.step_m)
                elif key in (ord("1"), ord("2"), ord("3")):
                    node.step_m = float(chr(key)) / 1000.0
                    node.get_logger().info(f"Adjustment step: {node.step_m * 1000:.0f} mm")
                elif key in (10, 13):
                    node.finish_alignment()
                    stable = False
                elif key in (ord("r"), 27):
                    node.return_to_view()
                    stable = False
                elif key == ord("q"):
                    node.return_to_view()
                    should_quit = True
        except Exception as error:
            node.get_logger().error(str(error))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-grid",
        action="store_true",
        help="Check IK for the nine guide points without opening the arm serial port",
    )
    args = parser.parse_args()

    rclpy.init()
    node = None
    try:
        node = WorkspaceCalibration(enable_arm=not args.check_grid)
        if args.check_grid:
            raise SystemExit(node.check_guide_grid())
        run_ui(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
