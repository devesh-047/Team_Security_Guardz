"""
Motion Feature Extractor - Air-to-Art Sculptor (Improved Geometry Version)
Major upgrades:
✔ Circle least-squares fitting
✔ Angle progression test for circular motion
✔ Stable segment detection via direction histogram
✔ Removed bad curvature penalty
✔ Confidence dampening for ambiguous shapes
"""

import numpy as np
import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from scipy.signal import butter, filtfilt
from scipy.ndimage import gaussian_filter1d

# ==================== DATA CLASSES ====================

@dataclass
class ShapeScores:
    line: float = 0.0
    circle: float = 0.0
    square: float = 0.0
    triangle: float = 0.0
    u_shape: float = 0.0
    wave: float = 0.0
    spiral: float = 0.0
    unknown: float = 1.0

    def best_shape(self) -> Tuple[str, float]:
        scores = self.__dict__
        best = max(scores, key=scores.get)
        return best, scores[best]

    def top_candidates(self, n=3):
        return sorted(self.__dict__.items(), key=lambda x: x[1], reverse=True)[:n]


@dataclass
class GeometricFeatures:
    num_segments: int = 0
    corner_angles: List[float] = field(default_factory=list)
    mean_corner_angle: float = 0.0
    angle_variance: float = 0.0
    total_path_length: float = 0.0
    closure_distance: float = 0.0
    closure_ratio: float = 0.0
    mean_curvature: float = 0.0
    curvature_consistency: float = 0.0
    aspect_ratio: float = 1.0
    trajectory: Optional[np.ndarray] = None


@dataclass
class MotionFeatures:
    duration_seconds: float = 0.0
    sample_count: int = 0
    average_speed: float = 0.0
    max_speed: float = 0.0
    energy_level: str = "low"
    direction_changes: int = 0
    closure_ratio: float = 0.0
    smoothness: float = 0.0
    is_stationary: bool = False
    is_planar: bool = True
    dominant_axis: str = "XY"
    geometry: Optional[GeometricFeatures] = None
    shape_scores: Optional[ShapeScores] = None


# ==================== SIGNAL HELPERS ====================

def _lowpass_filter(data, cutoff=2.0, fs=20.0, order=2):
    try:
        nyq = 0.5 * fs
        b, a = butter(order, cutoff / nyq, btype='low')
        return filtfilt(b, a, data)
    except:
        return gaussian_filter1d(data, sigma=2)


def _remove_gravity(ax, ay, az):
    return ax - gaussian_filter1d(ax, 20), ay - gaussian_filter1d(ay, 20), az - gaussian_filter1d(az, 20)


# ==================== TRAJECTORY ====================

def _reconstruct_trajectory(ax, ay, dt):
    n = len(ax)
    vx = np.cumsum(ax) * dt
    vy = np.cumsum(ay) * dt
    px = np.cumsum(vx) * dt
    py = np.cumsum(vy) * dt
    traj = np.column_stack([px, py])
    traj -= np.min(traj, axis=0)
    scale = max(np.ptp(traj[:, 0]), np.ptp(traj[:, 1]), 1e-6)
    return traj / scale


# ==================== CIRCLE FITTING ====================

def _fit_circle(points):
    x, y = points[:, 0], points[:, 1]
    A = np.column_stack([2*x, 2*y, np.ones(len(points))])
    b = x**2 + y**2
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    xc, yc, d = c
    r = math.sqrt(d + xc**2 + yc**2)
    residual = np.mean(np.abs(np.sqrt((x-xc)**2+(y-yc)**2)-r))
    return xc, yc, r, residual


def _circle_fit_score(traj):
    if len(traj) < 10: return 0
    _, _, _, res = _fit_circle(traj)
    return math.exp(-res**2 / 0.002)


def _angle_progression_score(traj):
    xc, yc, _, _ = _fit_circle(traj)
    theta = np.unwrap(np.arctan2(traj[:,1]-yc, traj[:,0]-xc))
    dtheta = np.diff(theta)
    if len(dtheta) < 5: return 0
    consistency = 1 - np.std(dtheta)/(np.mean(np.abs(dtheta))+1e-6)
    return max(0, consistency)


# ==================== GEOMETRY ====================

def _extract_geometric_features(traj):
    geo = GeometricFeatures()
    geo.trajectory = traj

    diffs = np.diff(traj, axis=0)
    geo.total_path_length = float(np.sum(np.linalg.norm(diffs, axis=1)))
    geo.closure_distance = float(np.linalg.norm(traj[-1] - traj[0]))
    geo.closure_ratio = geo.closure_distance / (geo.total_path_length + 1e-6)

    angles = np.unwrap(np.arctan2(diffs[:,1], diffs[:,0]))
    hist, _ = np.histogram(angles, bins=8)
    geo.num_segments = int(np.sum(hist > np.max(hist)*0.25))

    x_range, y_range = np.ptp(traj[:,0]), np.ptp(traj[:,1])
    geo.aspect_ratio = max(x_range, y_range)/(min(x_range,y_range)+1e-6)

    return geo


# ==================== SHAPE SCORING ====================

def _compute_shape_scores(geo):
    scores = ShapeScores()

    fit_score = _circle_fit_score(geo.trajectory)
    angle_score = _angle_progression_score(geo.trajectory)

    circle_geo = (1-geo.closure_ratio)*0.4 + math.exp(-(geo.aspect_ratio-1)**2)*0.2
    scores.circle = max(circle_geo, fit_score, angle_score)

    scores.line = geo.closure_ratio * (geo.aspect_ratio/5)
    scores.square = math.exp(-(geo.num_segments-4)**2)
    scores.triangle = math.exp(-(geo.num_segments-3)**2)

    # Confidence dampening
    vals = sorted([scores.line, scores.circle, scores.square, scores.triangle], reverse=True)
    if len(vals)>1 and abs(vals[0]-vals[1])<0.1:
        scores.unknown += 0.3

    return scores


# ==================== MAIN ====================

def extract_motion_features(payload):
    features = MotionFeatures()
    samples = payload.get("samples", [])
    if len(samples) < 5:
        features.is_stationary = True
        return features

    ax = np.array([s['ax'] for s in samples])/16384
    ay = np.array([s['ay'] for s in samples])/16384
    az = np.array([s['az'] for s in samples])/16384 - 1

    ax, ay, az = _remove_gravity(ax, ay, az)
    dt = 1/payload.get("sample_rate_hz",20)

    traj = _reconstruct_trajectory(ax, ay, dt)
    geo = _extract_geometric_features(traj)
    scores = _compute_shape_scores(geo)

    features.geometry = geo
    features.shape_scores = scores
    return features
