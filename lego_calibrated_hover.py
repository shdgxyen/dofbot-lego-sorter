#!/usr/bin/env python3
"""Validate the guided workspace calibration with hover-only moves."""

from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml

from lego_auto_pick import (
    LegoAutoPick,
    OPEN_ANGLE,
    PREGRASP_Z,
    VIEW_POSE,
    draw_detection,
)


CALIBRATION_PATH = Path.home() / "lego_workspace_calibration.yaml"
EDGE_MARGIN_PX = 8.0


class BilinearWorkspace:
    def __init__(self, path):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        points = data.get("calibration_points") or []
        if len(points) < 5:
            raise RuntimeError("Five guided calibration points are required")

        self.source = np.asarray([point["pixel"] for point in points], np.float64)
        self.target = np.asarray(
            [point["arm_xy_m"] for point in points], np.float64
        )
        self.center = np.mean(self.source, axis=0)
        self.scale = np.ptp(self.source, axis=0)
        if np.any(self.scale < 1.0):
            raise RuntimeError("Calibration points do not cover a valid area")

        normalized = (self.source - self.center) / self.scale
        design = np.column_stack(
            [
                np.ones(len(normalized)),
                normalized[:, 0],
                normalized[:, 1],
                normalized[:, 0] * normalized[:, 1],
            ]
        )
        self.coefficients = np.linalg.lstsq(design, self.target, rcond=None)[0]
        self.polygon = cv2.convexHull(self.source.astype(np.float32))

        predicted = np.asarray([self.map_pixel(*point) for point in self.source])
        errors = np.linalg.norm(predicted - self.target, axis=1) * 1000.0
        self.mean_error_mm = float(np.mean(errors))
        self.max_error_mm = float(np.max(errors))

    def map_pixel(self, center_x, center_y):
        normalized = (
            np.asarray([center_x, center_y], dtype=np.float64) - self.center
        ) / self.scale
        features = np.asarray(
            [1.0, normalized[0], normalized[1], normalized[0] * normalized[1]]
        )
        arm_xy = features @ self.coefficients
        return float(arm_xy[0]), float(arm_xy[1])

    def contains(self, center_x, center_y):
        distance = cv2.pointPolygonTest(
            self.polygon,
            (float(center_x), float(center_y)),
            True,
        )
        return distance >= EDGE_MARGIN_PX, float(distance)


def main():
    workspace = BilinearWorkspace(CALIBRATION_PATH)
    rclpy.init()
    node = LegoAutoPick()
    node.get_logger().info(
        f"Bilinear map ready: mean={workspace.mean_error_mm:.2f} mm, "
        f"max={workspace.max_error_mm:.2f} mm"
    )
    state = "view"
    stable = False

    try:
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

            draw_detection(frame, detection, stable)
            status = "CALIBRATED READY" if state == "view" else "HOVER"
            cv2.putText(
                frame,
                status,
                (10, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            cv2.imshow("LEGO Calibrated Hover", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                if state == "hover":
                    node.move_pose(VIEW_POSE, 1400)
                break
            if state == "view" and key == 32:
                if not stable or detection is None:
                    node.get_logger().error("Wait for a green stable detection")
                    continue
                center_x, center_y = detection[:2]
                inside, distance = workspace.contains(center_x, center_y)
                if not inside:
                    node.get_logger().error(
                        f"Target outside calibrated area or edge margin: {distance:.1f} px"
                    )
                    continue
                arm_x, arm_y = workspace.map_pixel(center_x, center_y)
                hover_pose = node.solve_ik(
                    arm_x,
                    arm_y,
                    PREGRASP_Z,
                    OPEN_ANGLE,
                )
                node.get_logger().info(
                    f"Hover pixel=({center_x},{center_y}) -> "
                    f"x={arm_x:.5f}, y={arm_y:.5f}"
                )
                node.move_pose(hover_pose, 1300)
                node.history.clear()
                state = "hover"
                stable = False
            elif state == "hover" and key == ord("r"):
                node.move_pose(VIEW_POSE, 1400)
                node.history.clear()
                state = "view"
                stable = False
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
