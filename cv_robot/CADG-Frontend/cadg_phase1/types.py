from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np


@dataclass
class CameraIntrinsics:
    fx: float = 525.0
    fy: float = 525.0
    cx: float = 319.5
    cy: float = 239.5
    depth_scale: float = 5000.0
    minimum_depth: float = 0.15
    maximum_depth: float = 4.0


@dataclass
class FrameRecord:
    frame_id: int
    timestamp: float
    rgb_path: Path
    depth_path: Path
    pose_path: Path


@dataclass
class RgbdFrame:
    frame_id: int
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray
    world_from_camera: np.ndarray


@dataclass
class Candidate:
    feature_id: int
    descriptor_distance: int
    reprojection_error: float
    depth_error: float
    scale_level: int
    orientation: float
    track_length: int
    keyframe_count: int
    feature_u: float
    feature_v: float
    feature_depth: float
    candidate_count: int
    source: str


@dataclass
class Observation:
    track_id: int
    feature_id: int
    pixel: tuple[float, float]
    world_point: np.ndarray
    depth: float
    association_probability: float = 0.5
    gat_dynamic_probability: float = -1.0
    # Legacy format-v6 payload only. C1 deliberately never consumes it.
    dynamic_identity_probability: float = -1.0
    motion_probability: float = 0.5
    refined_dynamic_probability: float = 0.1
    refinement_confidence: float = 0.0
    world_velocity_mps: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float64))


class LifecycleState(str, Enum):
    """Persistence state; deliberately separate from camera visibility."""

    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    STALE = "stale"
    REMOVED = "removed"


class VisibilityState(str, Enum):
    """Current observation explanation for a persistent belief."""

    VISIBLE = "visible"
    OCCLUDED = "occluded"
    OUT_OF_VIEW = "out_of_view"
    MISSING = "missing"


@dataclass
class Primitive:
    """One measured local surface patch, never an object-instance substitute."""

    primitive_id: int
    frame_id: int
    timestamp: float
    centroid: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    mean_rgb: np.ndarray
    dynamic_probability: float
    confidence: float
    point_count: int
    object_id: int = 0
    semantic_label: str = ""
    association_confidence: float = 0.0
    track_votes: dict[int, float] = field(default_factory=dict)
    seed_kind: str = "legacy"
    seed_pixel: tuple[int, int] = (-1, -1)
    seed_track_id: int = 0
    seed_association_probability: float = 0.0
    # Frame-local ID of the conservative measured RGB-D surface component.
    # It is grouping evidence, never a persistent object identity.
    surface_component_id: int = 0
    mean_normal: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float64))
    normal_variation: float = 0.0
    principal_axes: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    dynamic_identity_probability: float = -1.0
    instantaneous_motion_probability: float = 0.10
    motion_state: str = "unknown"
    object_is_movable: bool = True
    ever_observed_moving: bool = False
    motion_evidence_available: bool = False


@dataclass
class PrimitiveBelief:
    """Persistent physical belief corresponding to one local surface patch."""

    primitive_id: int
    object_id: int
    semantic_label: str
    centroid: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    mean_rgb: np.ndarray
    dynamic_probability: float
    point_count: int
    velocity: np.ndarray
    association_confidence: float
    first_seen: float
    last_seen: float
    window_support: int
    uncertainty: float
    lifecycle_state: LifecycleState = LifecycleState.CANDIDATE
    visibility_state: VisibilityState = VisibilityState.VISIBLE
    last_frame_id: int = -1
    seed_kind: str = "legacy"
    seed_track_id: int = 0
    seed_association_probability: float = 0.0
    surface_component_id: int = 0
    mean_normal: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float64))
    normal_variation: float = 0.0
    principal_axes: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    motion_speed_mps: float = 0.0
    motion_confidence: float = 0.0
    dynamic_identity_probability: float = -1.0
    instantaneous_motion_probability: float = 0.10
    motion_state: str = "unknown"
    object_is_movable: bool = True
    ever_observed_moving: bool = False
    motion_evidence_available: bool = False


@dataclass
class ObjectBelief:
    """Object-level belief shared by one or more persistent primitives."""

    object_id: int
    primitive_ids: tuple[int, ...]
    semantic_label: str
    pose: np.ndarray
    velocity: np.ndarray
    pose_covariance: np.ndarray
    visibility_state: VisibilityState
    occluded_by: tuple[int, ...]
    target_locked: bool
    first_seen: float
    last_seen: float
    last_reliable_observation: float
    uncertainty: float
    disappearance_evidence: float = 0.0
    dynamic_probability: float = 0.10
    motion_speed_mps: float = 0.0
    motion_confidence: float = 0.0
    dynamic_identity_probability: float = -1.0
    instantaneous_motion_probability: float = 0.10
    motion_state: str = "unknown"
    object_is_movable: bool = True
    ever_observed_moving: bool = False
    motion_evidence_available: bool = False


@dataclass
class FrameResult:
    frame_id: int
    timestamp: float
    observations: list[Observation] = field(default_factory=list)
    static_points_integrated: int = 0
    dynamic_points_observed: int = 0
    podp_primitives_observed: int = 0
    podp_points_observed: int = 0
    object_beliefs_active: int = 0
    object_beliefs_visible: int = 0
