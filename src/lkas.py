"""Lane-assistance utilities for OpenCV lane detection.

This module contains reusable functions for preprocessing a road image,
detecting lane segments, averaging lane boundaries, and estimating steering.

The road image is assumed to use a vehicle-mounted forward camera.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Resize and normalize an RGB road frame for CNN inference."""
    height = frame.shape[0]
    frame = frame[int(height / 2):, :, :]
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    frame = cv2.resize(frame, (200, 66))
    return frame / 255.0


def detect_lane_lines(frame: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Detect left and right lane line candidates from an RGB frame."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    # Tunable for lane color and lighting conditions.
    lower_lane = np.array([60, 40, 40])
    upper_lane = np.array([150, 255, 255])
    mask = cv2.inRange(hsv, lower_lane, upper_lane)
    edges = cv2.Canny(mask, 200, 400)

    region_mask = np.zeros_like(edges)
    polygon = np.array([[
        (0, int(height * 0.5)),
        (width, int(height * 0.5)),
        (width, height),
        (0, height),
    ]], dtype=np.int32)
    cv2.fillPoly(region_mask, polygon, 255)
    cropped_edges = cv2.bitwise_and(edges, region_mask)

    segments = cv2.HoughLinesP(
        cropped_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=10,
        minLineLength=8,
        maxLineGap=4,
    )

    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    if segments is None:
        return left, right

    left_boundary = width * (2 / 3)
    right_boundary = width * (1 / 3)

    for segment in segments:
        x1, y1, x2, y2 = segment[0]
        if x1 == x2:
            continue

        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
        if slope < 0 and x1 < left_boundary and x2 < left_boundary:
            left.append(np.array([slope, intercept]))
        elif slope > 0 and x1 > right_boundary and x2 > right_boundary:
            right.append(np.array([slope, intercept]))

    return left, right


def fit_lane_line(frame: np.ndarray, fits: list[np.ndarray]) -> Optional[list[int]]:
    """Average lane fits and return two points for drawing the lane line."""
    if not fits:
        return None

    height, width = frame.shape[:2]
    slope, intercept = np.average(fits, axis=0)
    if abs(slope) < 1e-6:
        return None

    y1 = height
    y2 = int(height / 2)
    x1 = max(-width, min(2 * width, int((y1 - intercept) / slope)))
    x2 = max(-width, min(2 * width, int((y2 - intercept) / slope)))
    return [x1, y1, x2, y2]


def estimate_steering_angle(
    frame: np.ndarray,
    left_line: Optional[list[int]],
    right_line: Optional[list[int]],
) -> Optional[float]:
    """Estimate a steering angle; return None when lane context is insufficient."""
    if left_line is None or right_line is None:
        return None

    height, width = frame.shape[:2]
    left_x2 = left_line[2]
    right_x2 = right_line[2]
    lane_center = (left_x2 + right_x2) / 2

    x_offset = lane_center - (width / 2)
    y_offset = int(height / 2)
    angle_to_center = math.degrees(math.atan(x_offset / y_offset))
    return angle_to_center + 90
