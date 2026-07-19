#!/usr/bin/env python3
"""Append robot-guided boundary points to the LEGO workspace calibration."""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import rclpy
import yaml

from lego_auto_pick import (
    APPROACH_PITCH_DEGREES,
    LegoAutoPick,
    OPEN_ANGLE,
    PiecewiseWorkspace,
    VIEW_POSE,
    WORKSPACE_CALIBRATION_PATH,
)


EXPANSION_STAGE = "wide_boundary_v1"
EXPANSION_TARGETS = (
    ("mid_top", 0.220, -0.045),
    ("mid_bottom", 0.220, 0.060),
    ("far_top", 0.255, -0.045),
    ("far_bottom", 0.245, 0.060),
    ("near_top", 0.160, -0.015),
    ("near_bottom", 0.170, 0.045),
)
HOVER_Z = 0.075
PLACE_Z = 0.055
CAPTURE_DELAY_SECONDS = 1.0


def load_calibration():
    data = yaml.safe_load(WORKSPACE_CALIBRATION_PATH.read_text(encoding="utf-8"))
    if len(data.get("calibration_points") or []) < 5:
        raise RuntimeError("Existing five-point calibration is required")
    return data


def save_calibration(data):
    points = data["calibration_points"]
    source = np.asarray([point["pixel"] for point in points], np.float64)
    target = np.asarray([point["arm_xy_m"] for point in points], np.float64)

    center = np.mean(source, axis=0)
    scale = np.ptp(source, axis=0)
    normalized = (source - center) / scale
    design = np.column_stack(
        [
            np.ones(len(normalized)),
            normalized[:, 0],
            normalized[:, 1],
            normalized[:, 0] * normalized[:, 1],
        ]
    )
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    predicted = design @ coefficients
    errors_mm = np.linalg.norm(predicted - target, axis=1) * 1000.0

    polygon = cv2.convexHull(source.astype(np.float32))
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    data["calibrated_polygon_pixels"] = [
        [round(float(value), 3) for value in point]
        for point in polygon.reshape(-1, 2)
    ]
    data["fit"] = {
        "method": "piecewise_affine_delaunay",
        "point_count": int(len(source)),
        "control_point_mean_error_mm": 0.0,
        "control_point_max_error_mm": 0.0,
        "global_bilinear_mean_error_mm": round(float(np.mean(errors_mm)), 3),
        "global_bilinear_max_error_mm": round(float(np.max(errors_mm)), 3),
        "hull_area_px2": round(float(cv2.contourArea(polygon)), 1),
    }

    homography, _ = cv2.findHomography(source, target, method=0)
    if homography is not None:
        data["homography_pixel_to_arm_xy"] = [
            [float(value) for value in row] for row in homography
        ]

    temporary_path = WORKSPACE_CALIBRATION_PATH.with_suffix(".yaml.tmp")
    temporary_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    temporary_path.replace(WORKSPACE_CALIBRATION_PATH)


def completed_target_ids(data):
    return {
        point.get("target_id")
        for point in data["calibration_points"]
        if point.get("calibration_stage") == EXPANSION_STAGE
    }


def append_point(data, target, pixel):
    target_id, arm_x, arm_y = target
    data["calibration_points"].append(
        {
            "pixel": [round(float(pixel[0]), 3), round(float(pixel[1]), 3)],
            "arm_xy_m": [float(arm_x), float(arm_y)],
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "calibration_stage": EXPANSION_STAGE,
            "target_id": target_id,
        }
    )
    save_calibration(data)


def draw_status(frame, node, state, index, detection, stable):
    node.workspace.draw_boundary(frame)
    if detection is not None:
        center_x, center_y, x, y, width, height, _ = detection
        color = (0, 255, 0) if stable else (0, 200, 255)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        cv2.circle(frame, (center_x, center_y), 5, (255, 0, 255), -1)

    if state == "complete":
        label = "EXPANSION COMPLETE"
        color = (0, 255, 0)
    else:
        label = f"EXPAND {index + 1}/{len(EXPANSION_TARGETS)} {state.upper()}"
        color = (0, 255, 0) if state == "capture" and stable else (0, 200, 255)
    cv2.putText(
        frame,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )


def move_to_target(node, target):
    target_id, arm_x, arm_y = target
    pitch, poses = node.select_pitch(
        arm_x,
        arm_y,
        ((HOVER_Z, OPEN_ANGLE), (PLACE_Z, OPEN_ANGLE)),
        APPROACH_PITCH_DEGREES,
    )
    hover_pose, place_pose = poses
    node.get_logger().info(
        f"Expansion target {target_id}: x={arm_x:.3f}, y={arm_y:.3f}, "
        f"pitch={pitch} deg"
    )
    node.move_pose(hover_pose, 1400)
    node.move_pose(place_pose, 650)
    return hover_pose


def return_to_view(node, hover_pose):
    node.move_pose(hover_pose, 650)
    node.move_pose(VIEW_POSE, 1500)
    node.history.clear()


def run(node, data):
    completed = completed_target_ids(data)
    pending = [target for target in EXPANSION_TARGETS if target[0] not in completed]
    if not pending:
        node.get_logger().info("All expansion targets are already recorded")
        return

    state = "ready"
    index = 0
    stable = False
    hover_pose = None
    capture_after = 0.0

    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.latest_frame is None:
            continue

        frame = node.latest_frame.copy()
        if node.frame_sequence != node.processed_sequence:
            node.processed_sequence = node.frame_sequence
            detection, stable, _ = node.update_detection(frame)
        else:
            detection = node.last_detection

        if (
            state == "capture"
            and stable
            and detection is not None
            and time.monotonic() >= capture_after
        ):
            append_point(data, pending[index], detection[:2])
            node.workspace = PiecewiseWorkspace(WORKSPACE_CALIBRATION_PATH)
            node.get_logger().info(
                f"Recorded {pending[index][0]} at pixel={detection[:2]}"
            )
            index += 1
            node.history.clear()
            stable = False
            state = "complete" if index == len(pending) else "ready"

        draw_status(frame, node, state, index, detection, stable)
        cv2.imshow("LEGO Expand Calibration", frame)
        key = cv2.waitKey(1) & 0xFF

        try:
            if key == ord("q"):
                if state == "place" and hover_pose is not None:
                    return_to_view(node, hover_pose)
                break
            if state == "ready" and key == 32:
                hover_pose = move_to_target(node, pending[index])
                state = "place"
                stable = False
            elif state == "place" and key in (10, 13):
                return_to_view(node, hover_pose)
                state = "capture"
                capture_after = time.monotonic() + CAPTURE_DELAY_SECONDS
                stable = False
            elif state == "place" and key in (ord("r"), 27):
                return_to_view(node, hover_pose)
                state = "ready"
                stable = False
        except Exception as error:
            node.get_logger().error(str(error))


def main():
    data = load_calibration()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = Path.home() / (
        f"lego_workspace_calibration.before_expand_{timestamp}.yaml"
    )
    shutil.copy2(WORKSPACE_CALIBRATION_PATH, backup_path)

    rclpy.init()
    node = None
    try:
        node = LegoAutoPick()
        node.get_logger().info(f"Calibration backup: {backup_path}")
        run(node, data)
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
