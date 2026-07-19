#!/usr/bin/env python3
"""Detect a red LEGO brick, pick it, and drop it into the left bin."""

from collections import deque
from pathlib import Path
import math
import time

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from Arm_Lib import Arm_Device
from dofbot_interface.srv import Kinemarics


OPEN_ANGLE = 60
CLOSE_STAGES = (145, 151)
VIEW_POSE = [90.0, 130.0, 0.0, 0.0, 90.0, float(OPEN_ANGLE)]
LEFT_TRANSIT_POSE = [180.0, 90.0, 25.0, 30.0, 90.0, 151.0]
LEFT_DROP_POSE = [180.0, 70.0, 7.0, 56.0, 90.0, 151.0]
GRASP_PITCH_RADIANS = math.radians(60.0)
CARRY_PITCH_RADIANS = math.radians(45.0)
PREGRASP_Z = 0.07
GRASP_Z = 0.040
CARRY_Z = 0.13
WORKSPACE_CALIBRATION_PATH = Path.home() / "lego_workspace_calibration.yaml"
APPROACH_PITCH_DEGREES = (60, 65, 55, 70, 50, 75, 45, 80, 40, 85, 90)
CARRY_PITCH_DEGREES = (45, 50, 40, 55, 35, 60, 30, 65, 70, 75, 80, 85, 90)
MIN_JOINT_MARGIN_DEGREES = 3.0
PREFERRED_PITCH_MARGIN_DEGREES = 10.0
PITCH_CHANGE_PENALTY = 0.08
CAMERA_FRAME_SIZE = (640, 480)
STABILITY_FRAMES = 10
STABILITY_MAX_STDDEV_PX = 3.5
POST_PICK_SETTLE_FRAMES = 4
SUPPRESSION_CLEAR_FRAMES = 8
TRACK_MATCH_RADIUS_PX = 50.0
MIN_SUPPRESSION_RADIUS_PX = 18.0
MAX_SUPPRESSION_RADIUS_PX = 42.0
SUPPRESSION_RADIUS_SCALE = 0.35
OUTSIDE_WARNING_INTERVAL_SECONDS = 3.0


class IKError(RuntimeError):
    """The requested Cartesian pose has no safe arm solution."""


class PiecewiseWorkspace:
    def __init__(self, path):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        points = data.get("calibration_points") or []
        if len(points) < 5:
            raise RuntimeError("Five guided calibration points are required")

        self.source = np.asarray([point["pixel"] for point in points], np.float64)
        self.target = np.asarray(
            [point["arm_xy_m"] for point in points], np.float64
        )
        self.polygon = cv2.convexHull(self.source.astype(np.float32))
        self.hull_area_px2 = float(cv2.contourArea(self.polygon))
        self.triangles = self._build_triangles()
        if not self.triangles:
            raise RuntimeError("Calibration triangulation failed")

    def _build_triangles(self):
        width, height = CAMERA_FRAME_SIZE
        subdiv = cv2.Subdiv2D((0, 0, width, height))
        for point in self.source:
            center_x, center_y = point
            if not (0.0 <= center_x < width and 0.0 <= center_y < height):
                raise RuntimeError(f"Calibration point outside camera frame: {point}")
            subdiv.insert((float(center_x), float(center_y)))

        triangle_indexes = set()
        for triangle in subdiv.getTriangleList().reshape(-1, 3, 2):
            indexes = []
            for vertex in triangle:
                distances = np.linalg.norm(self.source - vertex, axis=1)
                index = int(np.argmin(distances))
                if distances[index] > 0.75:
                    break
                indexes.append(index)
            else:
                if len(set(indexes)) == 3:
                    triangle_indexes.add(tuple(sorted(indexes)))

        triangles = []
        for indexes in sorted(triangle_indexes):
            source_triangle = self.source[list(indexes)]
            barycentric_matrix = np.vstack(
                [source_triangle.T, np.ones(3, dtype=np.float64)]
            )
            triangles.append(
                (indexes, np.linalg.inv(barycentric_matrix))
            )
        return triangles

    def map_pixel(self, center_x, center_y):
        point = np.asarray([center_x, center_y, 1.0], dtype=np.float64)
        for indexes, inverse_matrix in self.triangles:
            weights = inverse_matrix @ point
            if np.min(weights) >= -1e-6 and np.max(weights) <= 1.0 + 1e-6:
                arm_xy = weights @ self.target[list(indexes)]
                return float(arm_xy[0]), float(arm_xy[1])
        raise IKError("Target is outside calibrated triangles")

    def contains(self, center_x, center_y):
        distance = cv2.pointPolygonTest(
            self.polygon,
            (float(center_x), float(center_y)),
            True,
        )
        return distance >= 0.0, float(distance)

    def draw_boundary(self, frame):
        points = np.rint(self.polygon).astype(np.int32)
        cv2.polylines(frame, [points], True, (255, 255, 0), 2)


class BilinearWorkspace(PiecewiseWorkspace):
    """Backward-compatible name for older calibration helpers."""


class LegoAutoPick(Node):
    def __init__(self):
        super().__init__("lego_auto_pick")

        self.workspace = PiecewiseWorkspace(WORKSPACE_CALIBRATION_PATH)

        self.bridge = CvBridge()
        self.latest_frame = None
        self.frame_sequence = 0
        self.processed_sequence = -1
        self.history = deque(maxlen=STABILITY_FRAMES)
        self.last_detection = None
        self.suppressed_targets = []
        self.visible_target_count = 0
        self.eligible_target_count = 0

        self.create_subscription(Image, "/image_raw", self.image_callback, 1)
        self.ik_client = self.create_client(Kinemarics, "dofbot_kinemarics")
        if not self.ik_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("dofbot_kinemarics service is unavailable")

        self.arm = Arm_Device("/dev/ttyUSB0")
        self.arm.Arm_serial_set_torque(1)
        time.sleep(0.5)
        self.move_pose(VIEW_POSE, 1800)
        self.get_logger().info(
            "Ready with guided piecewise calibration: "
            f"points={len(self.workspace.source)}, "
            f"triangles={len(self.workspace.triangles)}, "
            f"area={self.workspace.hull_area_px2:.0f} px^2"
        )

    def image_callback(self, message):
        self.latest_frame = self.bridge.imgmsg_to_cv2(message, "bgr8")
        self.frame_sequence += 1

    @staticmethod
    def detect_red_candidates(frame):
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
        detections = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area < 500:
                break

            x, y, width, height = cv2.boundingRect(contour)
            center_x = x + width // 2
            center_y = y + height // 2
            detection = (center_x, center_y, x, y, width, height, area)
            detections.append(detection)
        return detections, mask

    @staticmethod
    def center_distance(first, second):
        return math.hypot(first[0] - second[0], first[1] - second[1])

    def update_suppressions(self, valid_detections):
        active = []
        for target in self.suppressed_targets:
            present = any(
                self.center_distance(target["center"], detection[:2])
                <= target["radius"]
                for detection in valid_detections
            )
            target["absent_frames"] = 0 if present else target["absent_frames"] + 1
            if target["absent_frames"] < SUPPRESSION_CLEAR_FRAMES:
                active.append(target)
        self.suppressed_targets = active

    def is_suppressed(self, detection):
        return any(
            self.center_distance(target["center"], detection[:2])
            <= target["radius"]
            for target in self.suppressed_targets
        )

    def suppress_target(self, center_x, center_y, detection):
        radius = float(
            np.clip(
                max(detection[4], detection[5]) * SUPPRESSION_RADIUS_SCALE,
                MIN_SUPPRESSION_RADIUS_PX,
                MAX_SUPPRESSION_RADIUS_PX,
            )
        )
        self.suppressed_targets.append(
            {
                "center": (float(center_x), float(center_y)),
                "radius": radius,
                "absent_frames": 0,
            }
        )
        self.history.clear()
        self.last_detection = None
        self.get_logger().info(
            f"Temporarily suppressing attempted target near "
            f"({center_x}, {center_y}), radius={radius:.1f}px"
        )

    def select_detection(self, detections):
        valid = []
        outside = []
        for detection in detections:
            target_inside, _ = self.workspace.contains(*detection[:2])
            (valid if target_inside else outside).append(detection)

        self.update_suppressions(valid)
        eligible = [
            detection for detection in valid if not self.is_suppressed(detection)
        ]
        self.visible_target_count = len(valid)
        self.eligible_target_count = len(eligible)

        previous = self.last_detection
        if previous is not None and eligible:
            previous_inside, _ = self.workspace.contains(*previous[:2])
            if previous_inside:
                nearest = min(
                    eligible,
                    key=lambda detection: self.center_distance(
                        previous[:2], detection[:2]
                    ),
                )
                if (
                    self.center_distance(previous[:2], nearest[:2])
                    <= TRACK_MATCH_RADIUS_PX
                ):
                    return nearest
                self.history.clear()

        if eligible:
            return max(eligible, key=lambda detection: detection[6])
        if outside:
            return max(outside, key=lambda detection: detection[6])
        return None

    def update_detection(self, frame):
        detections, mask = self.detect_red_candidates(frame)
        detection = self.select_detection(detections)
        if detection is None:
            self.history.clear()
            self.last_detection = None
            return None, False, mask

        center_x, center_y = detection[:2]
        self.history.append((center_x, center_y))
        self.last_detection = detection

        stable = False
        if len(self.history) == self.history.maxlen:
            points = np.asarray(self.history, dtype=np.float32)
            stable = bool(
                np.max(np.std(points, axis=0)) <= STABILITY_MAX_STDDEV_PX
            )
        return detection, stable, mask

    def stable_center(self):
        if len(self.history) != self.history.maxlen:
            raise RuntimeError("Stable center requested before history is full")
        center = np.median(np.asarray(self.history, dtype=np.float32), axis=0)
        return int(round(float(center[0]))), int(round(float(center[1])))

    def pixel_to_arm(self, center_x, center_y):
        arm_x, arm_y = self.workspace.map_pixel(center_x, center_y)
        return round(arm_x, 5), round(arm_y, 5)

    def solve_ik(
        self,
        arm_x,
        arm_y,
        arm_z,
        gripper_angle,
        pitch_radians=GRASP_PITCH_RADIANS,
    ):
        request = Kinemarics.Request()
        request.tar_x = float(arm_x)
        request.tar_y = float(arm_y)
        request.tar_z = float(arm_z)
        request.roll = 0.0
        request.pitch = float(pitch_radians)
        request.yaw = 0.0
        request.kin_name = "ik"

        future = self.ik_client.call_async(request)
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)

        if not future.done() or future.result() is None:
            raise IKError("IK service timed out")

        response = future.result()
        raw = [
            response.joint1,
            response.joint2,
            response.joint3,
            response.joint4,
        ]
        if all(abs(value) < 0.001 for value in raw):
            raise IKError("IK solver returned no solution")

        joints = [
            response.joint1,
            180.0 - response.joint2,
            180.0 - response.joint3,
            180.0 - response.joint4,
            90.0,
            float(gripper_angle),
        ]
        if not all(0.0 <= value <= 180.0 for value in joints[:4]):
            raise IKError(f"IK produced unsafe joints: {joints[:4]}")
        return joints

    @staticmethod
    def joint_margin(joints):
        return min(min(value, 180.0 - value) for value in joints[:4])

    def select_pitch(self, arm_x, arm_y, poses, pitch_candidates):
        rejected = []
        valid = []
        preferred_pitch = pitch_candidates[0]
        for pitch_degrees in pitch_candidates:
            pitch_radians = math.radians(pitch_degrees)
            try:
                solutions = [
                    self.solve_ik(
                        arm_x,
                        arm_y,
                        arm_z,
                        gripper_angle,
                        pitch_radians,
                    )
                    for arm_z, gripper_angle in poses
                ]
            except IKError:
                continue

            margin = min(self.joint_margin(joints) for joints in solutions)
            if margin >= MIN_JOINT_MARGIN_DEGREES:
                if (
                    pitch_degrees == preferred_pitch
                    and margin >= PREFERRED_PITCH_MARGIN_DEGREES
                ):
                    return pitch_degrees, solutions
                valid.append((pitch_degrees, margin, solutions))
                continue
            rejected.append((pitch_degrees, margin))

        if valid:
            pitch_degrees, _, solutions = max(
                valid,
                key=lambda candidate: (
                    candidate[1]
                    - PITCH_CHANGE_PENALTY
                    * abs(candidate[0] - preferred_pitch)
                ),
            )
            return pitch_degrees, solutions

        detail = ", ".join(
            f"{pitch}deg/{margin:.1f}deg-margin"
            for pitch, margin in rejected
        )
        raise IKError(
            "No safe pitch for target"
            + (f"; near-limit candidates: {detail}" if detail else "")
        )

    def move_pose(self, joints, duration_ms):
        self.arm.Arm_serial_set_torque(1)
        time.sleep(0.02)
        self.arm.Arm_serial_servo_write6_array(joints, duration_ms)
        time.sleep(duration_ms / 1000.0 + 0.06)

    def set_gripper(self, angle, duration_ms=250):
        self.arm.Arm_serial_set_torque(1)
        time.sleep(0.02)
        self.arm.Arm_serial_servo_write(6, angle, duration_ms)
        time.sleep(duration_ms / 1000.0 + 0.04)

    def pick_and_drop(self, arm_x, arm_y):
        approach_pitch, approach_poses = self.select_pitch(
            arm_x,
            arm_y,
            (
                (PREGRASP_Z, OPEN_ANGLE),
                (GRASP_Z, OPEN_ANGLE),
            ),
            APPROACH_PITCH_DEGREES,
        )
        pregrasp_open, grasp_open = approach_poses
        carry_pitch, carry_poses = self.select_pitch(
            arm_x,
            arm_y,
            ((CARRY_Z, CLOSE_STAGES[-1]),),
            CARRY_PITCH_DEGREES,
        )
        carry_closed = carry_poses[0]
        left_transit_open = list(LEFT_TRANSIT_POSE)
        left_transit_open[5] = float(OPEN_ANGLE)

        self.get_logger().info(
            f"Picking x={arm_x:.5f}, y={arm_y:.5f}; "
            f"pitch={approach_pitch}/{carry_pitch} deg; "
            f"grasp joints={[round(v, 1) for v in grasp_open]}"
        )

        self.move_pose(pregrasp_open, 800)
        self.move_pose(grasp_open, 500)
        for angle in CLOSE_STAGES:
            self.set_gripper(angle)
        self.move_pose(carry_closed, 700)

        self.move_pose(LEFT_TRANSIT_POSE, 950)
        self.move_pose(LEFT_DROP_POSE, 350)
        self.set_gripper(OPEN_ANGLE, 250)
        self.move_pose(left_transit_open, 350)
        self.move_pose(VIEW_POSE, 700)

        self.history.clear()
        self.last_detection = None
        self.get_logger().info("Pick-to-left-bin cycle complete")


def draw_warning(frame, warning_text):
    if not warning_text:
        return
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, height - 42), (width, height), (0, 0, 0), -1)
    cv2.putText(
        frame,
        warning_text,
        (10, height - 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 0, 255),
        2,
    )


def draw_detection(
    frame,
    detection,
    stable,
    warning_text="",
    target_inside=True,
    armed=True,
    target_count=0,
):
    cv2.drawMarker(frame, (320, 240), (255, 255, 0), cv2.MARKER_CROSS, 20, 2)
    if detection is None:
        if not armed:
            status = "SETTLING FOR NEXT TARGET"
            color = (255, 180, 0)
        elif target_count:
            status = "PREVIOUS TARGET SUPPRESSED"
            color = (0, 200, 255)
        else:
            status = "SEARCHING"
            color = (0, 0, 255)
        cv2.putText(
            frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
        draw_warning(frame, warning_text)
        return

    center_x, center_y, x, y, width, height, area = detection
    if not armed:
        color = (255, 180, 0)
    elif not target_inside:
        color = (0, 0, 255)
    else:
        color = (0, 255, 0) if stable else (0, 200, 255)
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
    cv2.circle(frame, (center_x, center_y), 5, (255, 0, 255), -1)
    if not armed:
        status = "SETTLING FOR NEXT TARGET"
    elif not target_inside:
        status = "OUTSIDE CALIBRATION"
    else:
        status = "STABLE - AUTO PICK" if stable else "TRACKING"
    cv2.putText(
        frame,
        f"{status}  targets={target_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
    )
    cv2.putText(
        frame,
        f"center=({center_x}, {center_y})  area={int(area)}",
        (10, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )
    draw_warning(frame, warning_text)


def main():
    rclpy.init()
    node = LegoAutoPick()
    stable = False
    warning_text = ""
    warning_until = 0.0
    next_outside_warning = 0.0
    armed = True
    settle_frames = 0
    exit_code = 0

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.latest_frame is None:
                continue

            frame = node.latest_frame.copy()
            new_frame = node.frame_sequence != node.processed_sequence
            if new_frame:
                node.processed_sequence = node.frame_sequence
                detection, stable, _ = node.update_detection(frame)
            else:
                detection = node.last_detection

            target_inside = False
            if detection is not None:
                target_inside, _ = node.workspace.contains(*detection[:2])

            if not armed and new_frame:
                settle_frames += 1
                if settle_frames >= POST_PICK_SETTLE_FRAMES:
                    armed = True
                    settle_frames = 0
                    node.history.clear()
                    node.last_detection = None
                    stable = False
                    node.get_logger().info(
                        "Auto-pick ready to track the next unsuppressed target"
                    )

            if time.monotonic() >= warning_until:
                warning_text = ""
            node.workspace.draw_boundary(frame)
            draw_detection(
                frame,
                detection,
                stable,
                warning_text,
                target_inside,
                armed,
                node.visible_target_count,
            )
            cv2.imshow("LEGO Pick to Left Bin", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if armed and stable and detection is not None:
                if not target_inside:
                    now = time.monotonic()
                    if now >= next_outside_warning:
                        node.get_logger().warning(
                            "Auto-pick skipped: target is outside calibrated area"
                        )
                        next_outside_warning = (
                            now + OUTSIDE_WARNING_INTERVAL_SECONDS
                        )
                    node.history.clear()
                    warning_text = "OUTSIDE CALIBRATED AREA"
                    warning_until = time.monotonic() + 3.0
                    stable = False
                    continue
                center_x, center_y = node.stable_center()
                node.suppress_target(center_x, center_y, detection)
                armed = False
                settle_frames = 0
                try:
                    arm_x, arm_y = node.pixel_to_arm(center_x, center_y)
                    node.get_logger().info(
                        f"Stable target at pixel=({center_x}, {center_y}); "
                        "starting automatic pick"
                    )
                    node.pick_and_drop(arm_x, arm_y)
                except IKError as error:
                    node.get_logger().warning(f"Auto-pick skipped: {error}")
                    node.history.clear()
                    warning_text = "OUT OF REACH - MOVE LEGO CLOSER"
                    warning_until = time.monotonic() + 3.0
                stable = False
    except KeyboardInterrupt:
        pass
    except Exception as error:
        node.get_logger().error(str(error))
        exit_code = 1
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
