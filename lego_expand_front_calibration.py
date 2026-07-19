#!/usr/bin/env python3
"""Extend the guided LEGO calibration toward the arm's forward limit."""

import lego_expand_calibration as calibration


calibration.EXPANSION_STAGE = "front_boundary_v1"
calibration.EXPANSION_TARGETS = (
    ("front_top", 0.270, -0.050),
    ("front_upper", 0.274, -0.025),
    ("front_center", 0.276, 0.000),
    ("front_lower", 0.274, 0.025),
    ("front_bottom", 0.270, 0.050),
)


if __name__ == "__main__":
    calibration.main()
