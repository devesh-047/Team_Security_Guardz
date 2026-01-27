"""
Motion Feature Extractor - Air-to-Art Sculptor (Hackathon Edition)

UPGRADED motion processing pipeline with:
- Trajectory reconstruction (double integration with smoothing)
- Path segmentation (corner detection)
- Geometric feature extraction
- Soft shape confidence scoring

Gemini now receives geometric evidence to resolve ambiguity,
not raw physics data to interpret blindly.
"""

import numpy as np
import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from scipy.signal import butter, filtfilt
from scipy.ndimage import gaussian_filter1d


@dataclass
class ShapeScores:
    """Soft confidence scores for each shape candidate (0-1, sum to ~1)."""
    line: float = 0.0
    circle: float = 0.0
    square: float = 0.0
    triangle: float = 0.0
    u_shape: float = 0.0
    wave: float = 0.0
    spiral: float = 0.0
    unknown: float = 1.0
    
    def best_shape(self) -> Tuple[str, float]:
        """Return the highest-scoring shape and its confidence."""
        scores = {
            'line': self.line, 'circle': self.circle, 'square': self.square,
            'triangle': self.triangle, 'u_shape': self.u_shape, 'wave': self.wave,
            'spiral': self.spiral, 'unknown': self.unknown
        }
        best = max(scores, key=scores.get)
        return best, scores[best]
    
    def top_candidates(self, n: int = 3) -> List[Tuple[str, float]]:
        """Return top N shape candidates with scores."""
        scores = {
            'line': self.line, 'circle': self.circle, 'square': self.square,
            'triangle': self.triangle, 'u_shape': self.u_shape, 'wave': self.wave,
            'spiral': self.spiral, 'unknown': self.unknown
        }
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_scores[:n]


@dataclass
class GeometricFeatures:
    """Geometric features extracted from reconstructed trajectory."""
    num_segments: int = 0               # Number of straight segments
    corner_angles: List[float] = field(default_factory=list)  # Angles at corners (degrees)
    mean_corner_angle: float = 0.0      # Average corner angle
    angle_variance: float = 0.0         # Variance in corner angles
    total_path_length: float = 0.0      # Total trajectory length
    closure_distance: float = 0.0       # Distance from end to start
    closure_ratio: float = 0.0          # closure_distance / total_path_length
    mean_curvature: float = 0.0         # Average curvature (0=straight, 1=curved)
    curvature_consistency: float = 0.0  # How consistent is curvature (high=circle)
    aspect_ratio: float = 1.0           # Bounding box width/height
    

@dataclass
class MotionFeatures:
    """Motion features for Gemini interpretation with geometric evidence."""
    
    # Basic metrics
    duration_seconds: float = 0.0
    sample_count: int = 0
    
    # Movement intensity
    average_speed: float = 0.0          # Normalized 0-1
    max_speed: float = 0.0              # Normalized 0-1
    energy_level: str = "low"           # low, medium, high
    
    # Pattern hints
    direction_changes: int = 0          # Number of sharp turns
    closure_ratio: float = 0.0          # 0 = very closed, 1 = very open
    smoothness: float = 0.0             # 0 = jerky, 1 = smooth
    
    # Motion character
    is_stationary: bool = False         # Barely any motion
    is_planar: bool = True              # Mostly 2D motion
    dominant_axis: str = "XY"           # Which plane has most motion
    
    # NEW: Geometric features from trajectory
    geometry: Optional[GeometricFeatures] = None
    
    # NEW: Soft shape confidence scores
    shape_scores: Optional[ShapeScores] = None
    
    # Raw sample data (downsampled for Gemini)
    sample_summary: Optional[List[Dict]] = None   # Small subset of normalized samples


# ==================== TRAJECTORY RECONSTRUCTION ====================

def _lowpass_filter(data: np.ndarray, cutoff: float = 2.0, fs: float = 20.0, order: int = 2) -> np.ndarray:
    """Apply Butterworth low-pass filter to reduce noise."""
    try:
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        if normal_cutoff >= 1.0:
            normal_cutoff = 0.99
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        return filtfilt(b, a, data, padlen=min(len(data)-1, 10))
    except:
        # Fallback to simple smoothing if filter fails
        return gaussian_filter1d(data, sigma=2)


def _remove_gravity(ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove gravity component using high-pass filter approach."""
    # Estimate gravity as low-frequency component
    gravity_x = gaussian_filter1d(ax, sigma=20)
    gravity_y = gaussian_filter1d(ay, sigma=20)
    gravity_z = gaussian_filter1d(az, sigma=20)
    
    # Subtract estimated gravity
    return ax - gravity_x, ay - gravity_y, az - gravity_z


def _reconstruct_trajectory(ax: np.ndarray, ay: np.ndarray, dt: float = 0.05) -> np.ndarray:
    """
    Reconstruct 2D trajectory from acceleration via double integration.
    
    Uses smoothing but preserves the open/closed nature of the path.
    """
    n = len(ax)
    if n < 5:
        return np.zeros((n, 2))
    
    # Apply low-pass filter to reduce noise
    ax_smooth = _lowpass_filter(ax)
    ay_smooth = _lowpass_filter(ay)
    
    # First integration: acceleration -> velocity
    # Use trapezoidal integration for better accuracy
    vx = np.zeros(n)
    vy = np.zeros(n)
    for i in range(1, n):
        vx[i] = vx[i-1] + (ax_smooth[i-1] + ax_smooth[i]) * 0.5 * dt
        vy[i] = vy[i-1] + (ay_smooth[i-1] + ay_smooth[i]) * 0.5 * dt
    
    # Apply high-pass filter to remove low-frequency drift (but keep shape)
    # Only remove very slow drift, not the actual motion trend
    vx_drift = gaussian_filter1d(vx, sigma=n//3)
    vy_drift = gaussian_filter1d(vy, sigma=n//3)
    vx_clean = vx - vx_drift * 0.5  # Partial drift removal
    vy_clean = vy - vy_drift * 0.5
    
    # Second integration: velocity -> position
    px = np.zeros(n)
    py = np.zeros(n)
    for i in range(1, n):
        px[i] = px[i-1] + (vx_clean[i-1] + vx_clean[i]) * 0.5 * dt
        py[i] = py[i-1] + (vy_clean[i-1] + vy_clean[i]) * 0.5 * dt
    
    # Normalize to unit scale (preserving aspect ratio)
    x_range = np.max(px) - np.min(px)
    y_range = np.max(py) - np.min(py)
    scale = max(x_range, y_range, 0.001)
    
    px = (px - np.min(px)) / scale
    py = (py - np.min(py)) / scale
    
    return np.column_stack([px, py])


def _compute_curvature(trajectory: np.ndarray) -> np.ndarray:
    """Compute curvature at each point using finite differences."""
    if len(trajectory) < 3:
        return np.zeros(len(trajectory))
    
    # First derivatives
    dx = np.gradient(trajectory[:, 0])
    dy = np.gradient(trajectory[:, 1])
    
    # Second derivatives
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    
    # Curvature: |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
    numerator = np.abs(dx * ddy - dy * ddx)
    denominator = (dx**2 + dy**2)**1.5 + 1e-10
    
    curvature = numerator / denominator
    return np.clip(curvature, 0, 10)  # Cap extreme values


def _detect_corners(trajectory: np.ndarray, angle_threshold: float = 30.0) -> List[int]:
    """Detect corner points where direction changes significantly."""
    if len(trajectory) < 10:
        return []
    
    corners = []
    n = len(trajectory)
    window = max(2, n // 20)  # Adaptive window size
    
    # Compute direction at each point
    directions = []
    for i in range(window, n - window):
        v = trajectory[i + window] - trajectory[i - window]
        length = np.linalg.norm(v)
        if length > 0.01:
            angle = math.atan2(v[1], v[0])
            directions.append((i, angle))
    
    if len(directions) < 3:
        return []
    
    # Find points where direction changes significantly
    for i in range(1, len(directions) - 1):
        idx_prev, angle_prev = directions[i - 1]
        idx_curr, angle_curr = directions[i]
        idx_next, angle_next = directions[i + 1]
        
        # Compute angle change
        delta1 = abs(angle_curr - angle_prev)
        delta2 = abs(angle_next - angle_curr)
        
        # Normalize to [0, pi]
        if delta1 > math.pi:
            delta1 = 2 * math.pi - delta1
        if delta2 > math.pi:
            delta2 = 2 * math.pi - delta2
        
        # Check if this is a corner (significant direction change)
        if math.degrees(delta1) > angle_threshold or math.degrees(delta2) > angle_threshold:
            # Avoid detecting corners too close together
            if not corners or (idx_curr - corners[-1]) > window * 2:
                corners.append(idx_curr)
    
    return corners


def _extract_geometric_features(trajectory: np.ndarray, corners: List[int]) -> GeometricFeatures:
    """Extract geometric features from trajectory and corners."""
    geo = GeometricFeatures()
    
    if len(trajectory) < 2:
        return geo
    
    # Number of segments = corners + 1
    geo.num_segments = len(corners) + 1
    
    # Total path length
    diffs = np.diff(trajectory, axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    geo.total_path_length = float(np.sum(segment_lengths))
    
    # Closure distance and ratio
    geo.closure_distance = float(np.linalg.norm(trajectory[-1] - trajectory[0]))
    if geo.total_path_length > 0.01:
        geo.closure_ratio = min(1.0, geo.closure_distance / geo.total_path_length)
    
    # Corner angles
    if len(corners) >= 1:
        for i, corner_idx in enumerate(corners):
            if corner_idx < 3 or corner_idx >= len(trajectory) - 3:
                continue
            
            v1 = trajectory[corner_idx] - trajectory[max(0, corner_idx - 5)]
            v2 = trajectory[min(len(trajectory)-1, corner_idx + 5)] - trajectory[corner_idx]
            
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            if len1 > 0.01 and len2 > 0.01:
                cos_angle = np.dot(v1, v2) / (len1 * len2)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = 180 - math.degrees(math.acos(cos_angle))  # Interior angle
                geo.corner_angles.append(float(angle))
        
        if geo.corner_angles:
            geo.mean_corner_angle = float(np.mean(geo.corner_angles))
            geo.angle_variance = float(np.var(geo.corner_angles)) if len(geo.corner_angles) > 1 else 0.0
    
    # Curvature
    curvature = _compute_curvature(trajectory)
    geo.mean_curvature = float(np.mean(curvature))
    if np.mean(curvature) > 0.01:
        geo.curvature_consistency = float(1.0 - min(1.0, np.std(curvature) / np.mean(curvature)))
    
    # Aspect ratio from bounding box
    if len(trajectory) > 1:
        x_range = np.max(trajectory[:, 0]) - np.min(trajectory[:, 0])
        y_range = np.max(trajectory[:, 1]) - np.min(trajectory[:, 1])
        if min(x_range, y_range) > 0.01:
            geo.aspect_ratio = float(max(x_range, y_range) / min(x_range, y_range))
    
    return geo


# ==================== SHAPE SCORING ====================

def _gaussian_score(value: float, target: float, sigma: float) -> float:
    """Gaussian scoring: 1.0 when value == target, decays with distance."""
    return math.exp(-((value - target) ** 2) / (2 * sigma ** 2))


def _analyze_acceleration_patterns(ax: np.ndarray, ay: np.ndarray) -> Dict[str, float]:
    """
    Analyze raw acceleration patterns to detect shapes.
    This is more robust than trajectory reconstruction for noisy data.
    """
    n = len(ax)
    if n < 10:
        return {}
    
    accel_scores = {}
    
    # Smooth the data
    ax_smooth = gaussian_filter1d(ax, sigma=2)
    ay_smooth = gaussian_filter1d(ay, sigma=2)
    
    # === LINE DETECTION ===
    # Lines have acceleration mostly in one direction with accelerate-decelerate pattern
    var_x = np.var(ax_smooth)
    var_y = np.var(ay_smooth)
    total_var = var_x + var_y + 0.001
    direction_ratio = max(var_x, var_y) / (min(var_x, var_y) + 0.001)
    
    # Check for accelerate-then-decelerate (sign reversal in dominant axis)
    half = n // 2
    
    # Use the dominant axis for line detection
    if var_x > var_y:
        dominant = ax_smooth
    else:
        dominant = ay_smooth
    
    first_mean = np.mean(dominant[:half])
    second_mean = np.mean(dominant[half:])
    
    # Strong line evidence: high direction ratio + sign reversal
    has_reversal = first_mean * second_mean < 0
    
    line_score = 0.0
    if direction_ratio > 2:  # Motion mostly in one direction
        base_score = min(1.0, direction_ratio / 5)
        if has_reversal:
            line_score = base_score * 0.9  # Strong line
        else:
            line_score = base_score * 0.5  # Weaker line
    
    # Also check: low variance in the minor axis
    minor_ratio = min(var_x, var_y) / total_var
    if minor_ratio < 0.1:  # Very little motion in minor axis
        line_score = max(line_score, 0.6)
    
    accel_scores['line'] = line_score
    
    # === CIRCLE DETECTION ===
    # Circles have sinusoidal acceleration in both axes, 90° out of phase
    if n > 20:
        shift = n // 4  # 90 degrees phase
        ax_shifted = np.roll(ax_smooth, shift)
        
        # Trim edges for correlation
        trim = max(5, n // 10)
        try:
            correlation = np.corrcoef(ax_smooth[trim:-trim], ay_smooth[trim:-trim])[0, 1]
            phase_corr = np.corrcoef(ax_shifted[trim:-trim], ay_smooth[trim:-trim])[0, 1]
            
            if not (np.isnan(correlation) or np.isnan(phase_corr)):
                # Circle: low direct correlation, high phase-shifted correlation
                circle_score = abs(phase_corr) * (1.0 - abs(correlation) * 0.5)
                accel_scores['circle'] = float(circle_score * 0.7)
            else:
                accel_scores['circle'] = 0.0
        except:
            accel_scores['circle'] = 0.0
    else:
        accel_scores['circle'] = 0.0
    
    # === SQUARE DETECTION ===
    # Squares have 4 segments with ~90° direction changes
    # KEY DIFFERENCE from circle: direction is CONSTANT within each segment
    quarter = n // 4
    if quarter > 5:
        segment_directions = []
        segment_consistencies = []
        
        for i in range(4):
            # Use middle portion of segment to avoid boundary effects from smoothing
            start = i * quarter + quarter // 4
            end = (i + 1) * quarter - quarter // 4
            if end <= start:
                start = i * quarter
                end = (i + 1) * quarter
                
            seg_ax = ax_smooth[start:end]
            seg_ay = ay_smooth[start:end]
            
            # Mean direction of segment
            direction = math.atan2(np.mean(seg_ay), np.mean(seg_ax))
            segment_directions.append(direction)
            
            # Check variance in acceleration magnitude ratio instead of angle
            # This avoids atan2 discontinuity issues
            if len(seg_ax) > 2:
                # For a square segment, motion should be mostly in one axis
                ax_var = np.var(seg_ax)
                ay_var = np.var(seg_ay)
                # Low variance = consistent = square-like
                total_var = ax_var + ay_var + 0.0001
                consistency = 1.0 - min(ax_var, ay_var) / total_var
                segment_consistencies.append(consistency)
        
        # Check angle differences between segments
        angle_diffs = []
        for i in range(4):
            diff = abs(segment_directions[(i+1)%4] - segment_directions[i])
            if diff > math.pi:
                diff = 2*math.pi - diff
            angle_diffs.append(diff)
        
        mean_diff = np.mean(angle_diffs)
        target_diff = math.pi / 2  # 90 degrees
        angle_score = _gaussian_score(mean_diff, target_diff, 0.5)
        
        # Consistency score: how uniform is direction within each segment
        mean_consistency = np.mean(segment_consistencies) if segment_consistencies else 0.5
        
        # Square needs BOTH good angle transitions AND consistent segments
        square_score = angle_score * 0.6 + mean_consistency * 0.4
        accel_scores['square'] = float(square_score * 0.8)
    else:
        accel_scores['square'] = 0.0
    
    # === TRIANGLE DETECTION ===
    # 3 segments with ~120° direction changes
    third = n // 3
    if third > 5:
        segment_directions = []
        segment_consistencies = []
        
        for i in range(3):
            start = i * third + third // 4
            end = (i + 1) * third - third // 4
            if end <= start:
                start = i * third
                end = (i + 1) * third
                
            seg_ax = ax_smooth[start:end]
            seg_ay = ay_smooth[start:end]
            direction = math.atan2(np.mean(seg_ay), np.mean(seg_ax))
            segment_directions.append(direction)
            
            if len(seg_ax) > 2:
                ax_var = np.var(seg_ax)
                ay_var = np.var(seg_ay)
                total_var = ax_var + ay_var + 0.0001
                consistency = 1.0 - min(ax_var, ay_var) / total_var
                segment_consistencies.append(consistency)
        
        angle_diffs = []
        for i in range(3):
            diff = abs(segment_directions[(i+1)%3] - segment_directions[i])
            if diff > math.pi:
                diff = 2*math.pi - diff
            angle_diffs.append(diff)
        
        mean_diff = np.mean(angle_diffs)
        target_diff = 2*math.pi / 3  # 120 degrees
        angle_score = _gaussian_score(mean_diff, target_diff, 0.5)
        
        mean_consistency = np.mean(segment_consistencies) if segment_consistencies else 0.5
        
        triangle_score = angle_score * 0.6 + mean_consistency * 0.4
        accel_scores['triangle'] = float(triangle_score * 0.8)
    else:
        accel_scores['triangle'] = 0.0
    
    return accel_scores


def _compute_shape_scores(geo: GeometricFeatures, accel_scores: Dict[str, float] = None) -> ShapeScores:
    """Compute soft confidence scores for each shape candidate.
    
    Uses both geometry-based and acceleration-pattern-based scoring.
    When acceleration patterns are strong, they take priority over geometry
    since trajectory reconstruction can be noisy.
    """
    scores = ShapeScores()
    
    # Get acceleration-based scores
    accel = accel_scores or {}
    
    # === LINE SCORE ===
    line_open = geo.closure_ratio
    line_curv = 1.0 - min(1.0, geo.mean_curvature * 2)
    line_aspect = min(1.0, (geo.aspect_ratio - 1) / 4) if geo.aspect_ratio > 1 else 0
    line_seg = _gaussian_score(geo.num_segments, 1, 2.0)
    
    geo_line = line_open * 0.35 + line_curv * 0.25 + line_aspect * 0.25 + line_seg * 0.15
    accel_line = accel.get('line', 0)
    
    # Acceleration pattern is more reliable for lines
    if accel_line > 0.5:
        scores.line = float(accel_line)
    else:
        scores.line = float(max(geo_line, accel_line))
    
    if geo.closure_ratio > 0.5 and geo.mean_curvature < 0.4:
        scores.line = min(1.0, scores.line + 0.15)
    
    # === CIRCLE SCORE ===
    circle_closed = 1.0 - geo.closure_ratio
    circle_curv = geo.curvature_consistency
    circle_segments = _gaussian_score(geo.num_segments, 1, 2)
    circle_aspect = _gaussian_score(geo.aspect_ratio, 1.0, 0.5)
    has_curvature = min(1.0, geo.mean_curvature * 2) if geo.mean_curvature > 0.1 else 0.0
    
    geo_circle = (circle_closed * 0.25 + circle_curv * 0.25 + 
                  circle_segments * 0.1 + circle_aspect * 0.15 + has_curvature * 0.25)
    accel_circle = accel.get('circle', 0)
    
    # Only use accel if it's strong AND square/triangle aren't stronger
    if accel_circle > 0.6 and accel_circle > accel.get('square', 0) and accel_circle > accel.get('triangle', 0):
        scores.circle = float(accel_circle)
    else:
        scores.circle = float(max(geo_circle * 0.7, accel_circle))  # Reduce geometry influence
    
    if geo.mean_curvature < 0.2:
        scores.circle *= 0.5
    
    # === SQUARE SCORE ===
    square_corners = _gaussian_score(geo.num_segments, 5, 1.5)
    square_angles = _gaussian_score(geo.mean_corner_angle, 90, 25) if geo.corner_angles else 0
    square_closed = 1.0 - geo.closure_ratio
    square_aspect = _gaussian_score(geo.aspect_ratio, 1.0, 0.5)
    
    geo_square = square_corners * 0.3 + square_angles * 0.3 + square_closed * 0.25 + square_aspect * 0.15
    accel_square = accel.get('square', 0)
    
    # Acceleration pattern is reliable for squares (4 segments with 90° turns)
    if accel_square > 0.5:
        scores.square = float(accel_square)
    else:
        scores.square = float(max(geo_square, accel_square))
    
    # === TRIANGLE SCORE ===
    triangle_corners = _gaussian_score(geo.num_segments, 4, 1.0)
    triangle_angles = _gaussian_score(geo.mean_corner_angle, 60, 25) if geo.corner_angles else 0
    triangle_closed = 1.0 - geo.closure_ratio
    
    geo_triangle = triangle_corners * 0.4 + triangle_angles * 0.35 + triangle_closed * 0.25
    accel_triangle = accel.get('triangle', 0)
    
    # Acceleration pattern is reliable for triangles (3 segments with 120° turns)
    if accel_triangle > 0.5:
        scores.triangle = float(accel_triangle)
    else:
        scores.triangle = float(max(geo_triangle, accel_triangle))
    
    # === U-SHAPE SCORE ===
    # High if: 2 corners, open path, ~180° curve
    u_corners = _gaussian_score(geo.num_segments, 3, 1.0)  # 2 corners
    u_open = geo.closure_ratio * 0.5 + 0.25  # Partially open
    u_angles = _gaussian_score(geo.mean_corner_angle, 90, 30) if geo.corner_angles else 0
    scores.u_shape = float(u_corners * 0.4 + u_open * 0.3 + u_angles * 0.3)
    
    # === WAVE SCORE ===
    # High if: multiple segments, alternating angles, open path
    wave_segments = min(1.0, geo.num_segments / 6) if geo.num_segments >= 3 else 0
    wave_open = geo.closure_ratio
    wave_variance = min(1.0, geo.angle_variance / 500) if geo.angle_variance > 50 else 0
    scores.wave = float(wave_segments * 0.4 + wave_open * 0.3 + wave_variance * 0.3)
    
    # === SPIRAL SCORE ===
    # High if: curved, partially open, consistent curvature
    spiral_curv = min(1.0, geo.mean_curvature * 3)
    spiral_partial = 1.0 - abs(geo.closure_ratio - 0.5) * 2  # Best when half-open
    spiral_consistent = geo.curvature_consistency
    scores.spiral = float(spiral_curv * 0.4 + spiral_partial * 0.3 + spiral_consistent * 0.3)
    
    # === UNKNOWN SCORE ===
    # Low if any shape has high confidence
    max_score = max(scores.line, scores.circle, scores.square, scores.triangle,
                    scores.u_shape, scores.wave, scores.spiral)
    if max_score > 0.6:
        scores.unknown = 0.05
    elif max_score > 0.45:
        scores.unknown = 0.15
    elif max_score > 0.3:
        scores.unknown = 0.3
    else:
        scores.unknown = 0.5
    
    # NO normalization - keep raw confidence scores
    # This allows Gemini to see the actual confidence levels
    
    return scores


# ==================== MAIN EXTRACTION ====================

def extract_motion_features(payload: Dict[str, Any]) -> MotionFeatures:
    """
    Extract motion features from raw IMU data.
    
    UPGRADED pipeline:
    1. Basic feature extraction (speed, energy, etc.)
    2. Trajectory reconstruction (double integration)
    3. Corner detection and path segmentation
    4. Geometric feature extraction
    5. Soft shape confidence scoring
    """
    features = MotionFeatures()
    
    samples = payload.get('samples', [])
    config = payload.get('config', {})
    
    if len(samples) < 5:
        features.is_stationary = True
        return features
    
    # Duration
    sample_rate = payload.get('sample_rate_hz', 20)
    features.duration_seconds = len(samples) / sample_rate
    features.sample_count = len(samples)
    
    # Extract accelerometer data
    accel_sensitivity = config.get('accel_sensitivity', 16384)
    
    ax = np.array([s.get('ax', 0) for s in samples]) / accel_sensitivity
    ay = np.array([s.get('ay', 0) for s in samples]) / accel_sensitivity
    az = np.array([s.get('az', 0) for s in samples]) / accel_sensitivity
    
    # Remove gravity (assume mostly vertical orientation)
    az = az - 1.0  # Subtract 1g
    
    # Calculate motion magnitude
    motion_mag = np.sqrt(ax**2 + ay**2 + az**2)
    
    # Check if stationary
    if np.mean(motion_mag) < 0.05:
        features.is_stationary = True
        return features
    
    # Speed metrics (normalized)
    features.average_speed = min(1.0, np.mean(motion_mag) * 2)
    features.max_speed = min(1.0, np.max(motion_mag))
    
    # Energy level
    if features.average_speed < 0.2:
        features.energy_level = "low"
    elif features.average_speed < 0.5:
        features.energy_level = "medium"
    else:
        features.energy_level = "high"
    
    # Direction changes (detect sign flips in acceleration)
    def count_direction_changes(arr):
        # Smooth slightly to avoid noise
        smoothed = np.convolve(arr, np.ones(3)/3, mode='valid')
        signs = np.sign(smoothed)
        changes = np.sum(np.abs(np.diff(signs)) > 0)
        return int(changes)
    
    features.direction_changes = (
        count_direction_changes(ax) + 
        count_direction_changes(ay) + 
        count_direction_changes(az)
    ) // 3
    
    # Smoothness (inverse of jerk)
    jerk = np.diff(motion_mag)
    jerk_magnitude = np.mean(np.abs(jerk))
    features.smoothness = max(0, min(1, 1 - jerk_magnitude * 5))
    
    # Closure estimate (compare start and end motion)
    # Not trajectory closure, just if motion returns to similar state
    start_vec = np.array([ax[0], ay[0], az[0]])
    end_vec = np.array([ax[-1], ay[-1], az[-1]])
    closure_dist = np.linalg.norm(end_vec - start_vec)
    features.closure_ratio = float(min(1.0, closure_dist * 2))
    
    # Planarity (which axes have the most motion)
    var_x = np.var(ax)
    var_y = np.var(ay)
    var_z = np.var(az)
    total_var = var_x + var_y + var_z + 0.001
    
    # Check if mostly 2D
    min_var = min(var_x, var_y, var_z)
    features.is_planar = bool((min_var / total_var) < 0.15)
    
    # Dominant plane
    if var_z < var_x and var_z < var_y:
        features.dominant_axis = "XY"
    elif var_y < var_x and var_y < var_z:
        features.dominant_axis = "XZ"
    else:
        features.dominant_axis = "YZ"
    
    # Create sample summary (downsample to ~10 points for Gemini)
    step = max(1, len(samples) // 10)
    features.sample_summary = []
    for i in range(0, len(samples), step):
        if len(features.sample_summary) >= 10:
            break
        features.sample_summary.append({
            "t": round(i / sample_rate, 2),
            "ax": round(ax[i], 3),
            "ay": round(ay[i], 3),
            "az": round(az[i], 3),
            "mag": round(motion_mag[i], 3)
        })
    
    # ==================== NEW: TRAJECTORY & GEOMETRY ====================
    try:
        # Remove gravity properly
        ax_clean, ay_clean, az_clean = _remove_gravity(ax, ay, az)
        
        # Choose the two axes with most variance for 2D projection
        if features.dominant_axis == "XY":
            a1, a2 = ax_clean, ay_clean
        elif features.dominant_axis == "XZ":
            a1, a2 = ax_clean, az_clean
        else:
            a1, a2 = ay_clean, az_clean
        
        # Reconstruct trajectory
        dt = 1.0 / sample_rate
        trajectory = _reconstruct_trajectory(a1, a2, dt)
        
        # Detect corners
        corners = _detect_corners(trajectory, angle_threshold=35)
        
        # Extract geometric features
        features.geometry = _extract_geometric_features(trajectory, corners)
        
        # Update closure_ratio from trajectory (more accurate than acceleration comparison)
        features.closure_ratio = features.geometry.closure_ratio
        
        # Analyze acceleration patterns (backup/complementary method)
        accel_scores = _analyze_acceleration_patterns(a1, a2)
        
        # Compute shape scores using both geometry and acceleration patterns
        features.shape_scores = _compute_shape_scores(features.geometry, accel_scores)
        
        # Debug output
        best_shape, best_score = features.shape_scores.best_shape()
        print(f"\n📐 GEOMETRY: segments={features.geometry.num_segments}, "
              f"closure={features.geometry.closure_ratio:.2f}, "
              f"curvature={features.geometry.mean_curvature:.2f}, "
              f"aspect={features.geometry.aspect_ratio:.2f}")
        print(f"📈 ACCEL PATTERNS: {accel_scores}")
        print(f"📊 SHAPE SCORES: {best_shape}={best_score:.2f}, "
              f"top3={features.shape_scores.top_candidates(3)}")
        
    except Exception as e:
        print(f"⚠️ Geometry extraction failed: {e}")
        features.geometry = GeometricFeatures()
        features.shape_scores = ShapeScores()
    
    return features


def features_to_dict(features: MotionFeatures) -> Dict[str, Any]:
    """Convert MotionFeatures to JSON-serializable dict."""
    result = {
        "duration_seconds": features.duration_seconds,
        "sample_count": features.sample_count,
        "average_speed": features.average_speed,
        "max_speed": features.max_speed,
        "energy_level": features.energy_level,
        "direction_changes": features.direction_changes,
        "closure_ratio": features.closure_ratio,
        "smoothness": features.smoothness,
        "is_stationary": features.is_stationary,
        "is_planar": features.is_planar,
        "dominant_axis": features.dominant_axis
    }
    
    # Add geometric features
    if features.geometry:
        result["geometry"] = {
            "num_segments": features.geometry.num_segments,
            "corner_angles": features.geometry.corner_angles,
            "mean_corner_angle": features.geometry.mean_corner_angle,
            "total_path_length": features.geometry.total_path_length,
            "closure_distance": features.geometry.closure_distance,
            "mean_curvature": features.geometry.mean_curvature,
            "curvature_consistency": features.geometry.curvature_consistency,
            "aspect_ratio": features.geometry.aspect_ratio
        }
    
    # Add shape scores
    if features.shape_scores:
        result["shape_scores"] = {
            "line": round(features.shape_scores.line, 3),
            "circle": round(features.shape_scores.circle, 3),
            "square": round(features.shape_scores.square, 3),
            "triangle": round(features.shape_scores.triangle, 3),
            "u_shape": round(features.shape_scores.u_shape, 3),
            "wave": round(features.shape_scores.wave, 3),
            "spiral": round(features.shape_scores.spiral, 3),
            "unknown": round(features.shape_scores.unknown, 3)
        }
        best_shape, best_score = features.shape_scores.best_shape()
        result["best_shape"] = best_shape
        result["best_shape_score"] = round(best_score, 3)
    
    return result


def features_to_gemini_context(features: MotionFeatures) -> str:
    """
    Format motion features as context for Gemini prompt.
    Now includes geometric evidence and shape candidates!
    """
    if features.is_stationary:
        return "The sensor detected minimal to no motion. The device was mostly stationary."
    
    lines = [
        f"Motion duration: {features.duration_seconds:.1f} seconds",
        f"Number of samples: {features.sample_count}",
        f"",
        f"Movement characteristics:",
        f"- Average speed: {features.average_speed:.2f} (0=still, 1=fast)",
        f"- Maximum speed: {features.max_speed:.2f}",
        f"- Energy level: {features.energy_level}",
        f"- Smoothness: {features.smoothness:.2f} (0=jerky, 1=smooth)",
        f"",
        f"Pattern indicators:",
        f"- Direction changes: {features.direction_changes}",
        f"- Closure ratio: {features.closure_ratio:.2f} (0=closed/returning, 1=open/linear)",
        f"- Motion is {'mostly 2D (planar)' if features.is_planar else '3D (volumetric)'}",
        f"- Dominant movement plane: {features.dominant_axis}",
    ]
    
    # NEW: Include geometric evidence
    if features.geometry:
        geo = features.geometry
        lines.append("")
        lines.append("GEOMETRIC ANALYSIS (from reconstructed trajectory):")
        lines.append(f"- Path segments: {geo.num_segments}")
        lines.append(f"- Total path length: {geo.total_path_length:.2f}")
        lines.append(f"- Closure distance: {geo.closure_distance:.3f} (end-to-start)")
        lines.append(f"- Closure ratio: {geo.closure_ratio:.2f} (0=closed loop, 1=open path)")
        lines.append(f"- Mean curvature: {geo.mean_curvature:.3f} (0=straight, higher=curved)")
        lines.append(f"- Curvature consistency: {geo.curvature_consistency:.2f} (high=uniform curve like circle)")
        lines.append(f"- Bounding box aspect ratio: {geo.aspect_ratio:.2f}")
        
        if geo.corner_angles:
            lines.append(f"- Corner angles detected: {[round(a, 1) for a in geo.corner_angles[:6]]} degrees")
            lines.append(f"- Mean corner angle: {geo.mean_corner_angle:.1f}°")
    
    # NEW: Include shape candidates
    if features.shape_scores:
        lines.append("")
        lines.append("SHAPE CANDIDATES (confidence scores):")
        for shape, score in features.shape_scores.top_candidates(5):
            bar = "█" * int(score * 20)
            lines.append(f"  {shape:10}: {score:.2f} {bar}")
        
        best_shape, best_score = features.shape_scores.best_shape()
        lines.append("")
        if best_score >= 0.4:
            lines.append(f"RECOMMENDATION: The geometric evidence suggests '{best_shape}' (confidence: {best_score:.0%})")
        else:
            lines.append(f"RECOMMENDATION: Ambiguous pattern. Best guess is '{best_shape}' but confidence is low ({best_score:.0%})")
    
    return "\n".join(lines)
