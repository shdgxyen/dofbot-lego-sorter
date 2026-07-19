#!/usr/bin/env python3
"""Five-point robot-guided workspace calibration."""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import math
import shutil
import time

import cv2
import numpy as np
import rclpy

import lego_workspace_calibrate as base


TARGETS = (
    (0.2150, 0.0480),
    (0.2150, -0.0320),
    (0.1805, 0.0480),
    (0.1805, -0.0320),
    (0.1975, 0.0080),
)
HOVER_Z = 0.070
PLACE_Z = 0.060
MIN_HULL_AREA_PX2 = 18000.0


def fit_mapping(node):
    source = np.asarray([point["pixel"] for point in node.points], np.float64)
    target = np.asarray(
        [point["arm_xy_m"] for point in node.points], np.float64
    )
    hull = cv2.convexHull(source.astype(np.float32))
    hull_area = float(cv2.contourArea(hull))
    if hull_area < MIN_HULL_AREA_PX2:
        raise RuntimeError(
            f"Captured points cover only {hull_area:.0f} px^2; calibration is too narrow"
        )

    matrix, _ = cv2.findHomography(source, target, method=0)
    if matrix is None:
        raise RuntimeError("Homography fitting failed")

    projected = cv2.perspectiveTransform(
        source.reshape(-1, 1, 2), matrix
    ).reshape(-1, 2)
    errors = np.linalg.norm(projected - target, axis=1)
    node.homography = matrix
    node.fit_stats = {
        "method": "five_point_robot_guided",
        "point_count": int(len(source)),
        "inlier_count": int(len(source)),
        "mean_error_mm": round(float(np.mean(errors) * 1000.0), 3),
        "max_error_mm": round(float(np.max(errors) * 1000.0), 3),
        "hull_area_px2": round(hull_area, 1),
    }
    node.validation_points = []
    node.save_data()
    node.get_logger().info(
        "Calibration complete: "
        f"mean={node.fit_stats['mean_error_mm']:.2f} mm, "
        f"max={node.fit_stats['max_error_mm']:.2f} mm"
    )


def reset_calibration():
    path = base.CALIBRATION_PATH
    if path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = path.with_name(f"{path.stem}.before_guided_{timestamp}.yaml")
        shutil.copy2(path, backup)
        print(f"Backed up old calibration to {backup}")
        path.unlink()


def draw_status(frame, node, state, index, detection, stable):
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

    if state == "complete":
        label = "COMPLETE"
        color = (0, 255, 0)
    elif state == "place":
        label = f"PLACE {index + 1}/{len(TARGETS)}"
        color = (0, 200, 255)
    elif state == "capture":
        label = f"CAPTURING {index + 1}/{len(TARGETS)}"
        color = (0, 255, 0) if stable else (0, 200, 255)
    else:
        label = f"READY {index + 1}/{len(TARGETS)}"
        color = (0, 255, 0)

    cv2.putText(
        frame,
        label,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )


def move_to_target(node, index):
    arm_x, arm_y = TARGETS[index]
    node.solve_ik(arm_x, arm_y, HOVER_Z)
    node.solve_ik(arm_x, arm_y, PLACE_Z)
    node.get_logger().info(
        f"Moving to guided point {index + 1}/{len(TARGETS)}: "
        f"x={arm_x:.4f}, y={arm_y:.4f}"
    )
    node.move_xy(arm_x, arm_y, HOVER_Z, 1500)
    node.move_xy(arm_x, arm_y, PLACE_Z, 650)


def return_to_view(node, index):
    arm_x, arm_y = TARGETS[index]
    node.move_xy(arm_x, arm_y, HOVER_Z, 650)
    node.move_pose(base.VIEW_POSE, 1600)
    node.current_xy = None
    node.current_z = HOVER_Z
    node.history.clear()


def run(node):
    index = len(node.points)
    state = "complete" if node.homography is not None else "ready"
    stable = False
    capture_after = 0.0

    print("\nGuided calibration")
    print("  READY: press Space with hands clear")
    print("  PLACE: put the red LEGO under the open gripper, then press Enter")
    print("  CAPTURING: do not move the LEGO; capture is automatic")
    print("  R/Esc: cancel current point and return; Q: quit\n")

    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.latest_frame is None:
            continue

        frame = node.latest_frame.copy()
        if node.frame_sequence != node.processed_sequence:
            node.processed_sequence = node.frame_sequence
            detection, stable = node.update_detection(frame)
        else:
            detection = node.last_detection

        if (
            state == "capture"
            and stable
            and detection is not None
            and time.monotonic() >= capture_after
        ):
            center_x, center_y = detection[:2]
            arm_x, arm_y = TARGETS[index]
            node.points.append(
                {
                    "pixel": [float(center_x), float(center_y)],
                    "arm_xy_m": [float(arm_x), float(arm_y)],
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            node.homography = None
            node.fit_stats = None
            node.save_data()
            node.get_logger().info(
                f"Captured point {index + 1}/{len(TARGETS)} "
                f"at pixel=({center_x}, {center_y})"
            )
            index += 1
            node.history.clear()
            stable = False
            if index == len(TARGETS):
                fit_mapping(node)
                state = "complete"
            else:
                state = "ready"

        draw_status(frame, node, state, index, detection, stable)
        cv2.imshow("LEGO Guided Calibration", frame)
        key = cv2.waitKey(1) & 0xFF

        try:
            if key == ord("q"):
                if state == "place":
                    return_to_view(node, index)
                break
            if state == "ready" and key == 32:
                move_to_target(node, index)
                state = "place"
                stable = False
            elif state == "place" and key in (10, 13):
                return_to_view(node, index)
                state = "capture"
                capture_after = time.monotonic() + 1.0
                stable = False
            elif state == "place" and key in (ord("r"), 27):
                return_to_view(node, index)
                state = "ready"
                stable = False
        except Exception as error:
            node.get_logger().error(str(error))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.reset:
        reset_calibration()

    rclpy.init()
    node = None
    try:
        node = base.WorkspaceCalibration(enable_arm=not args.check)
        if args.check:
            failures = 0
            for index, (arm_x, arm_y) in enumerate(TARGETS, start=1):
                try:
                    hover = node.solve_ik(arm_x, arm_y, HOVER_Z)
                    place = node.solve_ik(arm_x, arm_y, PLACE_Z)
                    print(
                        f"VALID {index}: xy=({arm_x:.4f},{arm_y:.4f}) "
                        f"hover={[round(v, 1) for v in hover[:4]]} "
                        f"place={[round(v, 1) for v in place[:4]]}"
                    )
                except Exception as error:
                    failures += 1
                    print(f"INVALID {index}: {error}")
            raise SystemExit(failures)
        run(node)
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
