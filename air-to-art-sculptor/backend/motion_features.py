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
    polygon: float = 0.0
    u_shape: float = 0.0
    wave: float = 0.0
    spiral: float = 0.0
    unknown: float = 0.0  # Changed from 1.0 to 0.0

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


def _rdp(points, epsilon):
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    line = end - start
    line_norm = np.linalg.norm(line)
    dmax, index = 0.0, 0
    for i in range(1, len(points) - 1):
        d = np.linalg.norm(np.cross(line, points[i] - start)) / (line_norm + 1e-6)
        if d > dmax:
            index, dmax = i, d
    if dmax > epsilon:
        res1 = _rdp(points[:index+1], epsilon)
        res2 = _rdp(points[index:], epsilon)
        return np.vstack((res1[:-1], res2))
    return np.vstack((start, end))


# ==================== GEOMETRY ====================

def _extract_geometric_features(traj):
    geo = GeometricFeatures()
    geo.trajectory = traj

    diffs = np.diff(traj, axis=0)
    geo.total_path_length = float(np.sum(np.linalg.norm(diffs, axis=1)))
    geo.closure_distance = float(np.linalg.norm(traj[-1] - traj[0]))
    geo.closure_ratio = geo.closure_distance / (geo.total_path_length + 1e-6)

    # Detect corners using RDP simplification + angle fallback
    if len(traj) > 10:
        # RDP simplification is more stable for hand-drawn polygons
        eps = 0.02  # Trajectory is normalized to ~[0,1]
        simplified = _rdp(traj, eps)
        is_closed = geo.closure_ratio < 0.2
        if is_closed:
            if np.linalg.norm(simplified[0] - simplified[-1]) > eps:
                simplified = np.vstack([simplified, simplified[0]])
        corners_rdp = max(0, (len(simplified) - 1) if is_closed else len(simplified))

        # Angle-based fallback for noisy or overly simplified paths
        angles = []
        indices = []
        for i in range(2, len(traj) - 2):
            v1 = traj[i] - traj[i-2]
            v2 = traj[i+2] - traj[i]
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            if len1 > 0.02 and len2 > 0.02:
                v1 = v1 / len1
                v2 = v2 / len2
                dot = np.clip(np.dot(v1, v2), -1, 1)
                angle_deg = np.degrees(np.arccos(dot))
                angles.append(angle_deg)
                indices.append(i)

        corners_angle = 0
        if len(angles) > 5:
            angles = np.array(angles)
            corner_threshold = 40.0  # Stricter threshold
            corners = []
            for i, angle in enumerate(angles):
                if angle > corner_threshold:
                    corners.append(indices[i])

            import sys
            print(f"[DIRECTION DEBUG] angles (deg): min={np.min(angles):.1f}, max={np.max(angles):.1f}, mean={np.mean(angles):.1f}, threshold={corner_threshold}°, found={len(corners)}", file=sys.stderr)

            if corners:
                min_spacing = max(5, int(len(traj) * 0.12))  # More aggressive merging
                merged = [corners[0]]
                for idx in corners[1:]:
                    if idx - merged[-1] > min_spacing:
                        merged.append(idx)
                corners_angle = len(merged)
                print(f"[CORNER DEBUG] raw_corners={len(corners)}, after_merge={len(merged)}, spacing={min_spacing}", file=sys.stderr)

        # Prefer RDP when it yields a plausible polygon; otherwise fall back
        if 3 <= corners_rdp <= 6:
            geo.num_segments = corners_rdp
        elif corners_angle > 0:
            geo.num_segments = corners_angle
        else:
            geo.num_segments = 0
    else:
        geo.num_segments = 0

    x_range, y_range = np.ptp(traj[:,0]), np.ptp(traj[:,1])
    geo.aspect_ratio = max(x_range, y_range)/(min(x_range,y_range)+1e-6)

    return geo


# ==================== SHAPE SCORING ====================

def _compute_shape_scores(geo):
    scores = ShapeScores()

    fit_score = _circle_fit_score(geo.trajectory)
    angle_score = _angle_progression_score(geo.trajectory)

    # CIRCLE: Reward closed paths with low aspect ratio
    if geo.closure_ratio < 0.35:  # More forgiving: allow slightly open circles
        circle_geo = (1-geo.closure_ratio)*0.6 + math.exp(-(geo.aspect_ratio-1)**2)*0.4
        circle_score = max(circle_geo, fit_score * 0.75, angle_score * 0.75)

        # STRONGLY penalize circle when polygon-like corners appear
        corner_damp = 1.0
        if geo.num_segments >= 3:
            # Harsh penalty: drop quickly with corner count
            corner_damp = max(0.15, 1.0 - 0.35 * (geo.num_segments - 2))

        # Mild extra penalty for non-circular aspect when corners are present
        aspect_damp = 1.0
        if geo.num_segments >= 3 and geo.aspect_ratio > 1.2:
            aspect_damp = math.exp(-((geo.aspect_ratio - 1.2) / 0.7) ** 2)

        scores.circle = circle_score * corner_damp * aspect_damp
    else:
        scores.circle = 0.25  # Very open path: low confidence

    # LINE: Open path with few corners (straight motion)
    # Don't over-rely on aspect ratio - IMU noise can make lines appear less elongated
    if geo.closure_ratio > 0.4:  # Reasonably open path
        # Base line score on openness
        line_openness = min(1.0, (geo.closure_ratio - 0.3) / 0.5)  # Scale 0.3-0.8 → 0-1
        
        # Aspect helps but isn't critical (noise can reduce it)
        if geo.aspect_ratio > 1.5:
            aspect_factor = 1.0  # Good elongation
        elif geo.aspect_ratio > 1.0:
            aspect_factor = 0.7  # Acceptable
        else:
            aspect_factor = 0.4  # Nearly square, but still possible
        
        # Strong bonus if few/no corners (straight path)
        if geo.num_segments == 0:
            corner_factor = 1.2  # No corners = definitely line
        elif geo.num_segments == 1:
            corner_factor = 0.9  # 1 corner = mostly straight
        else:
            corner_factor = 0.6  # Multiple corners = less line-like
        
        scores.line = line_openness * aspect_factor * corner_factor * 0.9
    else:
        # Closed path: low line confidence
        scores.line = geo.closure_ratio * (geo.aspect_ratio / 5)

    # POLYGON: Closed/semi-closed path with corners (square/triangle/rectangle)
    # More forgiving: allow partially open polygons (user might not close perfectly)
    if geo.closure_ratio < 0.65 and 2 <= geo.num_segments <= 7:
        # Allow 2+ corners (2 corners might be a simplified square/rectangle)
        # Peak scoring at 4 corners (square), but don't penalize 2-3 too much
        if geo.num_segments == 2:
            count_bonus = 0.6  # Increased for 2-corner rectangles
        elif geo.num_segments >= 3:
            count_bonus = math.exp(-((geo.num_segments - 4) / 2.8) ** 2)  # Peak at 4
        else:
            count_bonus = 0.3
        
        # CRITICAL FIX: Don't penalize high aspect ratios!
        # Rectangles are valid polygons even with aspect=3.0+
        # Only penalize extreme ratios (> 4.0) to avoid line confusion
        if geo.aspect_ratio <= 4.0:
            aspect_bonus = 0.85  # Accept all polygons up to 4:1 ratio
        else:
            aspect_bonus = max(0.3, math.exp(-((geo.aspect_ratio - 4.0) / 3.0) ** 2))
        
        # More gradual closure penalty: prefer closed but don't kill partially open
        if geo.closure_ratio < 0.35:
            closure_bonus = 1.0  # Well closed
        elif geo.closure_ratio < 0.5:
            closure_bonus = 0.8  # Moderately closed
        else:
            closure_bonus = 0.6  # Partially open, but still viable with corners
        
        scores.polygon = count_bonus * aspect_bonus * closure_bonus * 1.2
    else:
        scores.polygon = 0.15

    # WAVE/SPIRAL: Open path with smooth oscillations (NOT corners!)
    # Key distinction: waves are SMOOTH, polygons have CORNERS
    open_factor = min(1.0, max(0.0, (geo.closure_ratio - 0.1) / 0.5))  # Open path
    
    # CRITICAL: Strong corner penalty - corners = polygon, not wave
    # If corners detected, this is likely a polygon, not a smooth wave
    if geo.num_segments == 0:
        corner_penalty = 1.0  # No corners: full wave score
    elif geo.num_segments == 1:
        corner_penalty = 0.7  # 1 corner: might be U-shape or gentle wave
    elif geo.num_segments == 2:
        corner_penalty = 0.3  # 2 corners: probably polygon, but keep small wave chance
    else:
        corner_penalty = 0.1  # 3+ corners: definitely polygon, not wave
    
    # Boost wave for moderately elongated shapes (aspect 1.5-3.0)
    # But not extreme elongation (>4.0 = likely line)
    if 1.5 <= geo.aspect_ratio <= 3.5:
        aspect_bonus = 1.0
    else:
        aspect_bonus = max(0.3, math.exp(-(geo.aspect_ratio-2.5)**2))
    
    scores.wave = open_factor * aspect_bonus * 0.7 * corner_penalty

    # UNKNOWN: Only increase if all scores are low or very ambiguous
    shape_scores = [scores.line, scores.circle, scores.polygon, scores.wave]
    max_score = max(shape_scores)
    if max_score < 0.2:
        # All scores are very low: truly unknown
        scores.unknown = 0.7
    elif max_score < 0.35:
        # Low confidence: moderately unknown
        scores.unknown = 0.4
    else:
        # Decent confidence in some shape: not unknown
        scores.unknown = 0.0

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

    # DEBUG LOGGING
    import sys
    best_shape, best_score = scores.best_shape()
    print(f"\n[SHAPE DEBUG] corners={geo.num_segments}, closure={geo.closure_ratio:.3f}, aspect={geo.aspect_ratio:.2f}", file=sys.stderr)
    print(f"[SHAPE DEBUG] scores → circle={scores.circle:.3f}, polygon={scores.polygon:.3f}, line={scores.line:.3f}, wave={scores.wave:.3f}", file=sys.stderr)
    print(f"[SHAPE DEBUG] BEST: {best_shape}={best_score:.3f}", file=sys.stderr)

    features.geometry = geo
    features.shape_scores = scores
    return features
