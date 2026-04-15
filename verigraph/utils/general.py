"""General-purpose filesystem and geometry utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def ensure_path(*path_segments: str | Path) -> Path:
    """Create a directory or parent directory for the provided path."""
    path = Path(*path_segments)
    if path.suffix:
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_last_dir_name(path_str: str | Path) -> str:
    """Return the last directory name in a file or directory path."""
    path = Path(path_str)
    return path.name if path.is_dir() else path.parent.name


def read_file(
    path: str | Path,
    is_json: bool = False,
    separator: str | None = None,
) -> Any:
    """Read plain text or JSON content from disk."""
    with open(path, "r") as file_obj:
        if is_json:
            return json.load(file_obj)

        content = file_obj.read()
        return content if separator is None else content.split(separator)


def create_homogenous_matrix(
    position: np.ndarray | list[float],
    rotation_vec: np.ndarray | list[float],
) -> np.ndarray:
    """Create a 4x4 transform matrix from position and Rodrigues rotation."""
    rotation = np.asarray(rotation_vec)
    translation = np.asarray(position)

    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rotation)[0]
    transform[:3, 3] = translation
    return transform


def extract_pos_from_matrix(transform: np.ndarray) -> np.ndarray:
    """Extract translation and Rodrigues rotation vector from a 4x4 matrix."""
    position = transform[:3, 3]
    rotation_vec = cv2.Rodrigues(transform[:3, :3])[0].flatten()
    return np.concatenate([position, rotation_vec])


def get_euler_angles_from_matrix(rotation_matrix: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to Euler angles in degrees."""
    sy = np.sqrt(
        rotation_matrix[0, 0] * rotation_matrix[0, 0]
        + rotation_matrix[1, 0] * rotation_matrix[1, 0]
    )
    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        pitch = np.arctan2(-rotation_matrix[2, 0], sy)
        yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        roll = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        pitch = np.arctan2(-rotation_matrix[2, 0], sy)
        yaw = 0.0

    return np.array([roll, pitch, yaw]) * 180 / np.pi
