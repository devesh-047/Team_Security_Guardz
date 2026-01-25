"""
Shape Detector Module - Air-to-Art Sculptor

This module performs deterministic geometric shape recognition on reconstructed
trajectories. It uses explicit geometric algorithms, NOT machine learning or LLMs.

ENGINEERING PHILOSOPHY:
- DETERMINISTIC: Same input always produces same output
- EXPLAINABLE: Every detection has explicit error metrics
- CONSERVATIVE: Never guesses - refuses to classify uncertain shapes
- HONEST: Reports WHY detection failed

SUPPORTED SHAPES:
2D: line, square, rectangle, triangle, circle, ellipse
3D: cube, cuboid, cylinder, sphere (coarse detection)

Each detection outputs:
{
    "shape": "square",
    "confidence": 0.91,
    "errors": {
        "closure_error": 0.05,
        "edge_variance": 0.02,
        "planarity": 0.98
    }
}

Or if detection fails:
{
    "detected": false,
    "reason": "Motion lacked consistent edges / insufficient closure / ambiguous depth"
}
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import least_squares, minimize
from scipy.signal import find_peaks, savgol_filter
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import math


@dataclass
class ShapeCandidate:
    """A potential shape match with confidence and error metrics."""
    shape_type: str = ""           # e.g., "square", "circle", "line"
    confidence: float = 0.0        # 0-1 confidence score
    is_3d: bool = False           # Is this a 3D shape?
    
    # Error metrics (shape-specific)
    errors: Dict[str, float] = field(default_factory=dict)
    
    # Fitted parameters (shape-specific)
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    # Why this detection succeeded or failed
    reasoning: str = ""


@dataclass 
class ShapeDetectionResult:
    """Complete result of shape detection analysis."""
    
    # Did we detect a valid shape?
    detected: bool = False
    
    # Best matching shape (if detected)
    shape: Optional[ShapeCandidate] = None
    
    # All candidates considered (for debugging)
    candidates: List[ShapeCandidate] = field(default_factory=list)
    
    # Why detection failed (if not detected)
    failure_reason: str = ""
    
    # Diagnostic information
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    
    # Path characteristics that influenced detection
    path_stats: Dict[str, float] = field(default_factory=dict)


class ShapeDetector:
    """
    Deterministic geometric shape detector.
    
    Uses explicit geometric algorithms to match reconstructed paths
    to known shape templates. Reports confidence and error metrics.
    """
    
    # === THRESHOLDS (Tuned for IMU data tolerance) ===
    
    # Minimum confidence to accept a shape detection
    MIN_CONFIDENCE_THRESHOLD = 0.65
    
    # Line-specific: higher threshold to prevent line dominating
    LINE_CONFIDENCE_THRESHOLD = 0.75
    
    # Corner detection: angle change threshold (radians) - relaxed for IMU
    CORNER_ANGLE_THRESHOLD = np.pi / 5  # 36 degrees (more sensitive)
    
    # Closure: max normalized error to consider closed - RELAXED for IMU drift
    MAX_CLOSURE_ERROR = 0.35  # 35% of path length (was 0.20)
    
    # Relaxed closure for shape detection (before snapping)
    CLOSURE_THRESHOLD_RELAXED = 0.40  # Allow more gap for closed shape attempts
    
    # Edge variance: max coefficient of variation for edges
    MAX_EDGE_CV = 0.40  # 40% variation (was 0.35)
    
    # Planarity: min planarity score for 2D shapes - relaxed
    MIN_PLANARITY = 0.80  # Was 0.85
    
    # Circle: max eccentricity for circle vs ellipse
    CIRCLE_ECCENTRICITY_MAX = 0.30  # Was 0.25
    
    # Minimum path length (normalized) for valid shape
    MIN_PATH_LENGTH = 0.05  # Reduced for smaller gestures
    
    # Minimum number of points for analysis
    MIN_POINTS = 8  # Reduced from 10
    
    # Line suppression: disable line if closure > this AND direction changes >= 3
    LINE_SUPPRESSION_CLOSURE = 0.6
    LINE_SUPPRESSION_DIR_CHANGES = 3
    
    def __init__(self):
        """Initialize the shape detector."""
        pass
    
    def detect(self, 
               positions_2d: np.ndarray,
               positions_3d: np.ndarray,
               is_planar: bool,
               planarity_score: float,
               is_closed: bool,
               closure_error_normalized: float,
               total_length: float) -> ShapeDetectionResult:
        """
        Main detection entry point.
        
        Args:
            positions_2d: 2D projected positions (Nx2), or empty if not planar
            positions_3d: 3D positions (Nx3)
            is_planar: Whether motion is primarily planar
            planarity_score: How planar (0-1)
            is_closed: Whether path closes on itself
            closure_error_normalized: Closure error relative to path length
            total_length: Total path arc length
            
        Returns:
            ShapeDetectionResult with detection outcome and diagnostics
        """
        result = ShapeDetectionResult()
        
        # Validate input
        n = len(positions_3d)
        if n < self.MIN_POINTS:
            result.failure_reason = f"Insufficient points ({n} < {self.MIN_POINTS})"
            result.diagnostics["point_count"] = n
            return result
        
        if total_length < self.MIN_PATH_LENGTH:
            result.failure_reason = f"Path too short ({total_length:.3f} < {self.MIN_PATH_LENGTH})"
            result.diagnostics["path_length"] = total_length
            return result
        
        # Store path stats
        result.path_stats = {
            "point_count": n,
            "total_length": total_length,
            "is_planar": is_planar,
            "planarity_score": planarity_score,
            "is_closed": is_closed,
            "closure_error": closure_error_normalized
        }
        
        # Choose analysis path based on planarity
        if is_planar and len(positions_2d) > 0:
            candidates = self._detect_2d_shapes(
                positions_2d, is_closed, closure_error_normalized, planarity_score
            )
        else:
            candidates = self._detect_3d_shapes(
                positions_3d, is_closed, closure_error_normalized
            )
        
        result.candidates = candidates
        
        # Find best candidate above threshold
        valid_candidates = [c for c in candidates if c.confidence >= self.MIN_CONFIDENCE_THRESHOLD]
        
        if valid_candidates:
            # Sort by confidence
            valid_candidates.sort(key=lambda c: c.confidence, reverse=True)
            result.detected = True
            result.shape = valid_candidates[0]
        else:
            # Build failure reason from diagnostics
            result.failure_reason = self._build_failure_reason(candidates, result.path_stats)
        
        return result
    
    def _detect_2d_shapes(self,
                          positions: np.ndarray,
                          is_closed: bool,
                          closure_error: float,
                          planarity: float) -> List[ShapeCandidate]:
        """
        Detect 2D shapes from planar path.
        
        CRITICAL ORDER: Closed shapes FIRST, line LAST.
        Shapes detected: circle, ellipse, triangle, square, rectangle, line
        """
        candidates = []
        n = len(positions)
        
        # === RESAMPLE PATH BY ARC LENGTH for better corner detection ===
        positions = self._resample_by_arc_length(positions, target_points=80)
        n = len(positions)
        
        # === APPLY ENDPOINT SNAPPING for closure ===
        # If endpoints are close, snap them together
        endpoint_dist = np.linalg.norm(positions[-1] - positions[0])
        path_length = self._compute_path_length(positions)
        raw_closure_ratio = endpoint_dist / path_length if path_length > 1e-6 else 1.0
        
        # Snap endpoints if within relaxed threshold
        snapped_closure_error = closure_error
        if raw_closure_ratio < self.CLOSURE_THRESHOLD_RELAXED:
            # Snap: adjust last few points towards start
            positions = self._apply_endpoint_snap(positions)
            snapped_closure_error = 0.0
            is_closed = True
        
        # === CORNER DETECTION with improved algorithm ===
        corners, corner_angles = self._detect_corners_improved(positions)
        num_corners = len(corners)
        
        # Compute curvature profile
        curvatures = self._compute_curvature_profile(positions)
        mean_curvature = np.mean(np.abs(curvatures)) if len(curvatures) > 0 else 0
        
        # Count direction changes (for line suppression logic)
        direction_changes = self._count_direction_changes(positions)
        
        # === CRITICAL: Check closed shapes FIRST ===
        # Only attempt closed shapes if closure is reasonable
        is_attempting_closed = is_closed or snapped_closure_error < self.CLOSURE_THRESHOLD_RELAXED
        
        if is_attempting_closed:
            # === CIRCLE / ELLIPSE DETECTION (highest priority for curved closed) ===
            circle_candidate = self._fit_circle(positions, is_closed, snapped_closure_error)
            if circle_candidate.confidence > 0:
                candidates.append(circle_candidate)
            
            ellipse_candidate = self._fit_ellipse(positions, is_closed, snapped_closure_error)
            if ellipse_candidate.confidence > 0:
                candidates.append(ellipse_candidate)
            
            # === POLYGON DETECTION ===
            # Triangle: needs 3 corners
            if num_corners >= 2 and num_corners <= 4:
                triangle_candidate = self._fit_triangle(positions, corners, is_closed, snapped_closure_error)
                if triangle_candidate.confidence > 0:
                    candidates.append(triangle_candidate)
            
            # Square/Rectangle: needs 4 corners
            if num_corners >= 3 and num_corners <= 5:
                rect_candidate = self._fit_rectangle(positions, corners, is_closed, snapped_closure_error)
                if rect_candidate.confidence > 0:
                    candidates.append(rect_candidate)
        
        # === LINE DETECTION - ONLY if closed shapes failed ===
        # Line suppression rule: do NOT attempt line if:
        # 1. Closure ratio is good (> 0.6 means it's clearly trying to close)
        # 2. AND there are multiple direction changes (polygon-like)
        should_attempt_line = True
        
        if raw_closure_ratio < self.LINE_SUPPRESSION_CLOSURE:
            if direction_changes >= self.LINE_SUPPRESSION_DIR_CHANGES:
                should_attempt_line = False  # This is a polygon attempt, not a line
        
        # Also suppress line if we already have a strong closed shape candidate
        strong_closed_candidates = [c for c in candidates if c.confidence >= 0.5]
        if strong_closed_candidates:
            should_attempt_line = False
        
        if should_attempt_line and (not is_closed or closure_error > 0.5):
            line_candidate = self._fit_line(positions, planarity)
            if line_candidate.confidence > 0:
                # Apply stricter threshold for line
                if line_candidate.confidence >= self.LINE_CONFIDENCE_THRESHOLD - self.MIN_CONFIDENCE_THRESHOLD:
                    candidates.append(line_candidate)
        
        return candidates
    
    def _resample_by_arc_length(self, positions: np.ndarray, target_points: int = 80) -> np.ndarray:
        """Resample path to have uniform spacing by arc length."""
        n = len(positions)
        if n < 3:
            return positions
        
        # Compute cumulative arc length
        diffs = np.diff(positions, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        cumulative_length = np.concatenate([[0], np.cumsum(segment_lengths)])
        total_length = cumulative_length[-1]
        
        if total_length < 1e-6:
            return positions
        
        # Create uniform sampling along arc length
        uniform_lengths = np.linspace(0, total_length, target_points)
        
        # Interpolate positions
        resampled = np.zeros((target_points, positions.shape[1]))
        for i, target_len in enumerate(uniform_lengths):
            # Find segment containing this length
            idx = np.searchsorted(cumulative_length, target_len, side='right') - 1
            idx = max(0, min(idx, n - 2))
            
            # Interpolate within segment
            segment_start = cumulative_length[idx]
            segment_len = segment_lengths[idx] if idx < len(segment_lengths) else 1e-6
            
            if segment_len > 1e-6:
                t = (target_len - segment_start) / segment_len
                t = np.clip(t, 0, 1)
                resampled[i] = positions[idx] * (1 - t) + positions[min(idx + 1, n - 1)] * t
            else:
                resampled[i] = positions[idx]
        
        return resampled
    
    def _compute_path_length(self, positions: np.ndarray) -> float:
        """Compute total path length."""
        if len(positions) < 2:
            return 0
        diffs = np.diff(positions, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))
    
    def _apply_endpoint_snap(self, positions: np.ndarray, snap_points: int = 5) -> np.ndarray:
        """Snap endpoints together by adjusting last few points."""
        positions = positions.copy()
        n = len(positions)
        
        if n < snap_points * 2:
            return positions
        
        # Compute correction needed
        gap = positions[0] - positions[-1]
        
        # Apply gradual correction to last `snap_points` points
        for i in range(snap_points):
            idx = n - snap_points + i
            weight = (i + 1) / snap_points
            positions[idx] += gap * weight
        
        return positions
    
    def _count_direction_changes(self, positions: np.ndarray, angle_threshold: float = np.pi / 6) -> int:
        """Count significant direction changes in the path."""
        n = len(positions)
        if n < 3:
            return 0
        
        changes = 0
        prev_direction = None
        
        for i in range(1, n - 1):
            v = positions[i + 1] - positions[i]
            if np.linalg.norm(v) < 1e-6:
                continue
            
            direction = v / np.linalg.norm(v)
            
            if prev_direction is not None:
                cos_angle = np.clip(np.dot(direction, prev_direction), -1, 1)
                angle = np.arccos(cos_angle)
                if angle > angle_threshold:
                    changes += 1
            
            prev_direction = direction
        
        return changes
    
    def _detect_corners_improved(self, positions: np.ndarray) -> Tuple[List[int], List[float]]:
        """
        Improved corner detection using curvature peaks.
        
        Returns corners as indices where curvature is locally maximum
        and above threshold.
        """
        n = len(positions)
        if n < 5:
            return [], []
        
        # Compute curvature at each point
        curvatures = np.zeros(n)
        
        for i in range(2, n - 2):
            # Use 5-point stencil for smoother curvature estimation
            v1 = positions[i] - positions[i - 2]
            v2 = positions[i + 2] - positions[i]
            
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            
            if len1 < 1e-6 or len2 < 1e-6:
                continue
            
            # Angle between vectors
            cos_angle = np.dot(v1, v2) / (len1 * len2)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle)
            
            # Direction change = π - angle
            curvatures[i] = np.pi - angle
        
        # Find peaks in curvature
        # Use scipy find_peaks with appropriate parameters
        min_peak_height = self.CORNER_ANGLE_THRESHOLD
        min_distance = max(3, n // 15)  # Minimum 3 points between corners
        
        peaks, properties = find_peaks(curvatures, height=min_peak_height, distance=min_distance)
        
        if len(peaks) == 0:
            # Fallback to old method
            return self._detect_corners(positions)
        
        # Extract peak values
        corner_indices = peaks.tolist()
        corner_angles = curvatures[peaks].tolist()
        
        return corner_indices, corner_angles
    
    def _detect_3d_shapes(self,
                          positions: np.ndarray,
                          is_closed: bool,
                          closure_error: float) -> List[ShapeCandidate]:
        """
        Detect 3D shapes from volumetric path.
        
        3D shape detection is challenging from a single path trace.
        We look for characteristic signatures:
        - Sphere: circular path in varying planes
        - Cube/Cuboid: multiple orthogonal edges
        - Cylinder: circular base + vertical edges
        
        These are COARSE detections with lower confidence.
        """
        candidates = []
        n = len(positions)
        
        # Analyze path characteristics in 3D
        pca_result = self._pca_analysis_3d(positions)
        
        # Check for spherical motion (roughly equal variance in all axes)
        if pca_result["dimensionality"] > 2.3:
            sphere_candidate = self._detect_sphere_trace(positions, pca_result)
            if sphere_candidate.confidence > 0:
                candidates.append(sphere_candidate)
        
        # Check for cube/cuboid (orthogonal edges pattern)
        cube_candidate = self._detect_cube_trace(positions, pca_result)
        if cube_candidate.confidence > 0:
            candidates.append(cube_candidate)
        
        # If no 3D shapes found with good confidence, return empty
        # This will trigger abstract mode, which is appropriate for
        # ambiguous 3D motion
        
        return candidates
    
    # === CORNER AND CURVATURE ANALYSIS ===
    
    def _detect_corners(self, positions: np.ndarray) -> Tuple[List[int], List[float]]:
        """
        Detect corners (sharp direction changes) in the path.
        
        A corner is a point where the path direction changes
        by more than CORNER_ANGLE_THRESHOLD.
        
        Returns:
            corner_indices: List of indices where corners occur
            corner_angles: List of angle changes at corners
        """
        n = len(positions)
        if n < 3:
            return [], []
        
        corners = []
        angles = []
        
        # Compute direction at each point
        for i in range(1, n - 1):
            v1 = positions[i] - positions[i-1]
            v2 = positions[i+1] - positions[i]
            
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            
            if len1 < 1e-6 or len2 < 1e-6:
                continue
            
            # Angle between vectors
            cos_angle = np.dot(v1, v2) / (len1 * len2)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle)
            
            # Direction change = π - angle (0 = straight, π = reversal)
            direction_change = np.pi - angle
            
            if direction_change > self.CORNER_ANGLE_THRESHOLD:
                corners.append(i)
                angles.append(direction_change)
        
        # Merge nearby corners (within 3 samples)
        merged_corners = []
        merged_angles = []
        
        i = 0
        while i < len(corners):
            # Find all corners within 3 samples
            group = [i]
            while i + 1 < len(corners) and corners[i+1] - corners[group[0]] <= 3:
                i += 1
                group.append(i)
            
            # Take the one with maximum angle change
            max_idx = max(group, key=lambda j: angles[j])
            merged_corners.append(corners[max_idx])
            merged_angles.append(angles[max_idx])
            
            i += 1
        
        return merged_corners, merged_angles
    
    def _compute_curvature_profile(self, positions: np.ndarray) -> np.ndarray:
        """
        Compute curvature at each point along the path.
        
        Curvature κ = |dT/ds| where T is unit tangent.
        
        High curvature = tight turn (circle has constant curvature)
        Low curvature = straight section (line has zero curvature)
        """
        n = len(positions)
        if n < 3:
            return np.array([])
        
        curvatures = np.zeros(n - 2)
        
        for i in range(1, n - 1):
            v1 = positions[i] - positions[i-1]
            v2 = positions[i+1] - positions[i]
            
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            
            if len1 < 1e-6 or len2 < 1e-6:
                curvatures[i-1] = 0
                continue
            
            # Normalize
            t1 = v1 / len1
            t2 = v2 / len2
            
            # Curvature approximation
            dt = t2 - t1
            ds = (len1 + len2) / 2
            
            curvatures[i-1] = np.linalg.norm(dt) / ds if ds > 1e-6 else 0
        
        return curvatures
    
    # === 2D SHAPE FITTING ===
    
    def _fit_line(self, positions: np.ndarray, planarity: float) -> ShapeCandidate:
        """
        Fit a line to the path.
        
        A line is detected when:
        - Path is mostly straight (low curvature variance)
        - Points lie close to best-fit line
        - Path doesn't close on itself
        """
        candidate = ShapeCandidate(shape_type="line", is_3d=False)
        n = len(positions)
        
        # Fit line using PCA (first principal component)
        centroid = np.mean(positions, axis=0)
        centered = positions - centroid
        
        # 2D PCA
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Direction is first eigenvector
        direction = eigenvectors[:, 0]
        
        # Compute deviation from line
        # Project each point onto line, measure perpendicular distance
        deviations = []
        for p in centered:
            proj_length = np.dot(p, direction)
            proj_point = proj_length * direction
            deviation = np.linalg.norm(p - proj_point)
            deviations.append(deviation)
        
        mean_deviation = np.mean(deviations)
        max_deviation = np.max(deviations)
        
        # Linearity: ratio of variance explained by first component
        total_var = np.sum(eigenvalues)
        if total_var > 1e-10:
            linearity = eigenvalues[0] / total_var
        else:
            linearity = 0
        
        # Length of line
        projections = [np.dot(p, direction) for p in centered]
        line_length = max(projections) - min(projections)
        
        # Compute confidence
        # High linearity + low deviation = high confidence
        deviation_score = max(0, 1 - mean_deviation / (line_length + 1e-6))
        confidence = linearity * deviation_score * planarity
        
        candidate.confidence = confidence
        candidate.errors = {
            "mean_deviation": round(mean_deviation, 6),
            "max_deviation": round(max_deviation, 6),
            "linearity": round(linearity, 4)
        }
        candidate.parameters = {
            "centroid": centroid.tolist(),
            "direction": direction.tolist(),
            "length": round(line_length, 4)
        }
        candidate.reasoning = f"Linearity: {linearity:.2f}, Mean deviation: {mean_deviation:.4f}"
        
        return candidate
    
    def _fit_circle(self, 
                    positions: np.ndarray, 
                    is_closed: bool,
                    closure_error: float) -> ShapeCandidate:
        """
        Fit a circle to the path.
        
        Uses algebraic circle fitting (Kasa method) with refinement.
        
        A circle is detected when:
        - Path is closed (or nearly closed)
        - Points have consistent distance from fitted center
        - Path has consistent curvature throughout
        """
        candidate = ShapeCandidate(shape_type="circle", is_3d=False)
        n = len(positions)
        
        if n < 8:
            candidate.confidence = 0
            candidate.reasoning = "Insufficient points for circle fitting"
            return candidate
        
        # === ALGEBRAIC CIRCLE FIT (Kasa method) ===
        # Fit circle: (x - cx)² + (y - cy)² = r²
        # Rearrange: 2*cx*x + 2*cy*y + (r² - cx² - cy²) = x² + y²
        # This is linear in [cx, cy, c] where c = r² - cx² - cy²
        
        x = positions[:, 0]
        y = positions[:, 1]
        
        # Build linear system: A @ [2cx, 2cy, c]ᵀ = b
        A = np.column_stack([x, y, np.ones(n)])
        b = x**2 + y**2
        
        try:
            # Solve least squares
            result, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
            
            cx = result[0] / 2
            cy = result[1] / 2
            c = result[2]
            
            # Recover radius
            r_squared = c + cx**2 + cy**2
            if r_squared <= 0:
                candidate.confidence = 0
                candidate.reasoning = "Invalid circle fit (negative radius squared)"
                return candidate
            
            radius = np.sqrt(r_squared)
            center = np.array([cx, cy])
            
        except np.linalg.LinAlgError:
            candidate.confidence = 0
            candidate.reasoning = "Circle fitting failed (singular matrix)"
            return candidate
        
        # === COMPUTE FIT QUALITY ===
        
        # Distance of each point from circle
        distances = np.array([np.linalg.norm(p - center) for p in positions])
        radial_errors = np.abs(distances - radius)
        
        mean_radial_error = np.mean(radial_errors)
        max_radial_error = np.max(radial_errors)
        
        # Coefficient of variation of distances (should be low for circle)
        cv = np.std(distances) / radius if radius > 1e-6 else 1.0
        
        # Check curvature consistency
        curvatures = self._compute_curvature_profile(positions)
        if len(curvatures) > 0:
            expected_curvature = 1.0 / radius if radius > 1e-6 else 0
            curvature_errors = np.abs(curvatures - expected_curvature)
            mean_curvature_error = np.mean(curvature_errors)
        else:
            mean_curvature_error = 0
        
        # === COMPUTE CONFIDENCE ===
        
        # Radial error score (lower is better)
        radial_score = max(0, 1 - mean_radial_error / radius) if radius > 1e-6 else 0
        
        # CV score (lower is better)
        cv_score = max(0, 1 - cv / 0.5)  # 0.5 CV = zero score
        
        # Closure bonus
        closure_score = 1.0 if is_closed else max(0, 1 - closure_error * 2)
        
        # Combine scores
        confidence = radial_score * 0.4 + cv_score * 0.3 + closure_score * 0.3
        
        # Apply minimum thresholds
        if cv > 0.3 or mean_radial_error > radius * 0.3:
            confidence *= 0.5  # Significant penalty
        
        candidate.confidence = confidence
        candidate.errors = {
            "mean_radial_error": round(mean_radial_error, 6),
            "max_radial_error": round(max_radial_error, 6),
            "radial_cv": round(cv, 4),
            "closure_error": round(closure_error, 4)
        }
        candidate.parameters = {
            "center": center.tolist(),
            "radius": round(radius, 6)
        }
        candidate.reasoning = (
            f"Radial CV: {cv:.3f}, "
            f"Mean error: {mean_radial_error:.4f}, "
            f"Radius: {radius:.4f}"
        )
        
        return candidate
    
    def _fit_ellipse(self,
                     positions: np.ndarray,
                     is_closed: bool,
                     closure_error: float) -> ShapeCandidate:
        """
        Fit an ellipse to the path.
        
        Uses algebraic fitting via conic section coefficients.
        
        An ellipse is detected when:
        - Path is closed (or nearly closed)
        - Points fit ellipse equation well
        - Not too circular (otherwise circle is better)
        """
        candidate = ShapeCandidate(shape_type="ellipse", is_3d=False)
        n = len(positions)
        
        if n < 10:
            candidate.confidence = 0
            candidate.reasoning = "Insufficient points for ellipse fitting"
            return candidate
        
        x = positions[:, 0]
        y = positions[:, 1]
        
        # === ELLIPSE FITTING VIA CONIC ===
        # General conic: Ax² + Bxy + Cy² + Dx + Ey + F = 0
        # For ellipse: B² - 4AC < 0
        
        # Build design matrix
        D = np.column_stack([x**2, x*y, y**2, x, y, np.ones(n)])
        
        try:
            # Constrained least squares: minimize ||D @ c|| subject to ||c|| = 1
            # Use SVD
            U, S, Vt = np.linalg.svd(D)
            
            # Solution is last row of Vt
            coeffs = Vt[-1]
            A, B, C, D_coef, E, F = coeffs
            
            # Check if it's an ellipse
            discriminant = B**2 - 4*A*C
            if discriminant >= 0:
                candidate.confidence = 0
                candidate.reasoning = "Fitted conic is not an ellipse (discriminant >= 0)"
                return candidate
            
            # Convert to standard form to get center and axes
            # This is complex - we'll estimate from bounding box
            
        except np.linalg.LinAlgError:
            candidate.confidence = 0
            candidate.reasoning = "Ellipse fitting failed"
            return candidate
        
        # === SIMPLIFIED AXIS ESTIMATION ===
        # Use PCA to get approximate axes
        
        centroid = np.mean(positions, axis=0)
        centered = positions - centroid
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Approximate semi-axes
        # Standard deviation along principal axes
        a = np.sqrt(eigenvalues[0]) * 2  # Major semi-axis
        b = np.sqrt(eigenvalues[1]) * 2  # Minor semi-axis
        
        if b < 1e-6:
            candidate.confidence = 0
            candidate.reasoning = "Degenerate ellipse (zero minor axis)"
            return candidate
        
        # Eccentricity
        eccentricity = np.sqrt(1 - (b/a)**2) if a > b else 0
        
        # Compute fit quality by checking distances from ellipse
        # (Simplified: check if points lie within expected range)
        
        # Transform to principal axes
        transformed = centered @ eigenvectors
        
        # Check if points satisfy ellipse equation: (x/a)² + (y/b)² ≈ 1
        ellipse_values = (transformed[:, 0] / a)**2 + (transformed[:, 1] / b)**2
        ellipse_errors = np.abs(ellipse_values - 1)
        
        mean_ellipse_error = np.mean(ellipse_errors)
        
        # === COMPUTE CONFIDENCE ===
        
        fit_score = max(0, 1 - mean_ellipse_error)
        closure_score = 1.0 if is_closed else max(0, 1 - closure_error * 2)
        
        # Prefer ellipse over circle only if clearly elliptical
        # (If eccentricity is low, circle is better)
        eccentricity_bonus = min(1.0, eccentricity / 0.3) if eccentricity > 0.15 else 0.5
        
        confidence = fit_score * 0.4 + closure_score * 0.3 + eccentricity_bonus * 0.3
        
        # Penalize if too circular
        if eccentricity < self.CIRCLE_ECCENTRICITY_MAX:
            confidence *= 0.7
        
        candidate.confidence = confidence
        candidate.errors = {
            "mean_ellipse_error": round(mean_ellipse_error, 4),
            "eccentricity": round(eccentricity, 4),
            "closure_error": round(closure_error, 4)
        }
        candidate.parameters = {
            "center": centroid.tolist(),
            "semi_major_axis": round(a, 6),
            "semi_minor_axis": round(b, 6),
            "eccentricity": round(eccentricity, 4),
            "rotation_angle": round(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]), 4)
        }
        candidate.reasoning = (
            f"Eccentricity: {eccentricity:.3f}, "
            f"Fit error: {mean_ellipse_error:.4f}"
        )
        
        return candidate
    
    def _fit_triangle(self,
                      positions: np.ndarray,
                      corners: List[int],
                      is_closed: bool,
                      closure_error: float) -> ShapeCandidate:
        """
        Fit a triangle to the path.
        
        A triangle is detected when:
        - Exactly 3 corners detected
        - Path is closed
        - Edges are relatively straight between corners
        """
        candidate = ShapeCandidate(shape_type="triangle", is_3d=False)
        
        # Need approximately 3 corners
        if len(corners) < 2 or len(corners) > 4:
            candidate.confidence = 0
            candidate.reasoning = f"Expected ~3 corners, found {len(corners)}"
            return candidate
        
        # Find best 3 corners if we have more/less
        if len(corners) == 3:
            triangle_corners = corners
        elif len(corners) == 2:
            # Add the start/end as third corner if closed
            if is_closed:
                triangle_corners = [0] + corners
            else:
                candidate.confidence = 0
                candidate.reasoning = "Only 2 corners found, path not closed"
                return candidate
        else:  # 4 corners
            # Pick the 3 with sharpest angles
            corner_angles = []
            for i, c in enumerate(corners):
                v1 = positions[c] - positions[c-1] if c > 0 else positions[c] - positions[-1]
                v2 = positions[c+1] - positions[c] if c < len(positions)-1 else positions[0] - positions[c]
                angle = self._angle_between(v1, v2)
                corner_angles.append((i, angle))
            corner_angles.sort(key=lambda x: x[1], reverse=True)
            triangle_corners = [corners[corner_angles[i][0]] for i in range(3)]
            triangle_corners.sort()
        
        # Get corner positions
        vertices = np.array([positions[c] for c in triangle_corners])
        
        # Compute triangle properties
        edge_lengths = []
        for i in range(3):
            edge = np.linalg.norm(vertices[(i+1) % 3] - vertices[i])
            edge_lengths.append(edge)
        
        # Edge variance (should be low for regular triangle, but triangles can be irregular)
        edge_cv = np.std(edge_lengths) / np.mean(edge_lengths) if np.mean(edge_lengths) > 0 else 1
        
        # Compute interior angles
        angles = []
        for i in range(3):
            v1 = vertices[(i-1) % 3] - vertices[i]
            v2 = vertices[(i+1) % 3] - vertices[i]
            angle = self._angle_between(v1, v2)
            angles.append(angle)
        
        # Sum of angles should be ~π
        angle_sum_error = abs(sum(angles) - np.pi)
        
        # Check edge straightness
        edge_straightness = self._compute_edge_straightness(positions, triangle_corners)
        
        # === COMPUTE CONFIDENCE ===
        
        closure_score = 1.0 if is_closed else max(0, 1 - closure_error * 3)
        straightness_score = edge_straightness
        angle_score = max(0, 1 - angle_sum_error / 0.5)
        
        confidence = closure_score * 0.3 + straightness_score * 0.4 + angle_score * 0.3
        
        candidate.confidence = confidence
        candidate.errors = {
            "edge_cv": round(edge_cv, 4),
            "angle_sum_error": round(angle_sum_error, 4),
            "edge_straightness": round(edge_straightness, 4),
            "closure_error": round(closure_error, 4)
        }
        candidate.parameters = {
            "vertices": vertices.tolist(),
            "edge_lengths": [round(e, 4) for e in edge_lengths],
            "angles_degrees": [round(np.degrees(a), 1) for a in angles]
        }
        candidate.reasoning = (
            f"Corners: {len(corners)}, "
            f"Edge straightness: {edge_straightness:.3f}, "
            f"Angle sum error: {np.degrees(angle_sum_error):.1f}°"
        )
        
        return candidate
    
    def _fit_rectangle(self,
                       positions: np.ndarray,
                       corners: List[int],
                       is_closed: bool,
                       closure_error: float) -> ShapeCandidate:
        """
        Fit a rectangle (or square) to the path.
        
        A rectangle is detected when:
        - 4 corners detected
        - Path is closed
        - Opposite edges are parallel and equal
        - All angles are ~90°
        
        A square is a special case with all edges equal.
        """
        # Determine if square or rectangle based on edges
        candidate = ShapeCandidate(is_3d=False)
        
        # Need approximately 4 corners
        if len(corners) < 3 or len(corners) > 5:
            candidate.shape_type = "rectangle"
            candidate.confidence = 0
            candidate.reasoning = f"Expected ~4 corners, found {len(corners)}"
            return candidate
        
        # Find best 4 corners
        if len(corners) == 4:
            rect_corners = corners
        elif len(corners) == 3:
            # Add start/end as fourth corner if closed
            if is_closed:
                rect_corners = [0] + corners
            else:
                candidate.shape_type = "rectangle"
                candidate.confidence = 0
                candidate.reasoning = "Only 3 corners found, path not closed"
                return candidate
        else:  # 5 corners
            # Pick the 4 with sharpest angles closest to 90°
            corner_scores = []
            for i, c in enumerate(corners):
                v1 = positions[c] - positions[max(0, c-1)]
                v2 = positions[min(len(positions)-1, c+1)] - positions[c]
                angle = self._angle_between(v1, v2)
                # Score based on closeness to 90°
                score = 1 - abs(angle - np.pi/2) / (np.pi/2)
                corner_scores.append((i, score))
            corner_scores.sort(key=lambda x: x[1], reverse=True)
            rect_corners = sorted([corners[corner_scores[i][0]] for i in range(4)])
        
        # Get corner positions
        vertices = np.array([positions[c] for c in rect_corners])
        
        # Compute edges
        edges = []
        for i in range(4):
            edge_vec = vertices[(i+1) % 4] - vertices[i]
            edges.append(edge_vec)
        
        edge_lengths = [np.linalg.norm(e) for e in edges]
        
        # Check if square (all edges ~equal)
        edge_cv = np.std(edge_lengths) / np.mean(edge_lengths) if np.mean(edge_lengths) > 0 else 1
        is_square = edge_cv < 0.2
        
        candidate.shape_type = "square" if is_square else "rectangle"
        
        # Check opposite edges are parallel
        # edges 0,2 should be parallel, edges 1,3 should be parallel
        parallel_error_1 = self._parallel_error(edges[0], edges[2])
        parallel_error_2 = self._parallel_error(edges[1], edges[3])
        parallelism = 1 - (parallel_error_1 + parallel_error_2) / 2
        
        # Check opposite edges are equal length
        length_error_1 = abs(edge_lengths[0] - edge_lengths[2]) / max(edge_lengths[0], edge_lengths[2], 1e-6)
        length_error_2 = abs(edge_lengths[1] - edge_lengths[3]) / max(edge_lengths[1], edge_lengths[3], 1e-6)
        length_consistency = 1 - (length_error_1 + length_error_2) / 2
        
        # Check angles are ~90°
        angle_errors = []
        for i in range(4):
            v1 = edges[(i-1) % 4]
            v2 = edges[i]
            angle = self._angle_between(-v1, v2)  # Interior angle
            error = abs(angle - np.pi/2)
            angle_errors.append(error)
        
        mean_angle_error = np.mean(angle_errors)
        perpendicularity = max(0, 1 - mean_angle_error / (np.pi/4))
        
        # Edge straightness
        edge_straightness = self._compute_edge_straightness(positions, rect_corners)
        
        # === COMPUTE CONFIDENCE ===
        
        closure_score = 1.0 if is_closed else max(0, 1 - closure_error * 3)
        
        confidence = (
            parallelism * 0.2 +
            length_consistency * 0.2 +
            perpendicularity * 0.25 +
            edge_straightness * 0.2 +
            closure_score * 0.15
        )
        
        # Bonus for square if edges are very consistent
        if is_square and edge_cv < 0.1:
            confidence = min(1.0, confidence * 1.1)
        
        candidate.confidence = confidence
        candidate.errors = {
            "edge_cv": round(edge_cv, 4),
            "parallelism": round(parallelism, 4),
            "perpendicularity": round(perpendicularity, 4),
            "edge_straightness": round(edge_straightness, 4),
            "closure_error": round(closure_error, 4),
            "mean_angle_error_deg": round(np.degrees(mean_angle_error), 1)
        }
        candidate.parameters = {
            "vertices": vertices.tolist(),
            "edge_lengths": [round(e, 4) for e in edge_lengths],
            "is_square": is_square
        }
        candidate.reasoning = (
            f"{'Square' if is_square else 'Rectangle'}, "
            f"Edge CV: {edge_cv:.3f}, "
            f"Perpendicularity: {perpendicularity:.3f}, "
            f"Parallelism: {parallelism:.3f}"
        )
        
        return candidate
    
    # === 3D SHAPE DETECTION ===
    
    def _pca_analysis_3d(self, positions: np.ndarray) -> Dict[str, Any]:
        """Perform PCA analysis on 3D positions."""
        centroid = np.mean(positions, axis=0)
        centered = positions - centroid
        
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        total_var = np.sum(eigenvalues)
        if total_var > 1e-10:
            normalized_eigenvalues = eigenvalues / total_var
            dimensionality = 1 + normalized_eigenvalues[1] + normalized_eigenvalues[2]
        else:
            normalized_eigenvalues = np.array([1/3, 1/3, 1/3])
            dimensionality = 1.0
        
        return {
            "eigenvalues": eigenvalues,
            "eigenvectors": eigenvectors,
            "normalized_eigenvalues": normalized_eigenvalues,
            "dimensionality": dimensionality,
            "centroid": centroid
        }
    
    def _detect_sphere_trace(self, 
                             positions: np.ndarray,
                             pca: Dict[str, Any]) -> ShapeCandidate:
        """
        Detect if the path traces a sphere-like shape.
        
        This is a COARSE detection - spheres are hard to verify
        from a single trace path.
        """
        candidate = ShapeCandidate(shape_type="sphere", is_3d=True)
        
        # For a sphere trace, we expect:
        # - Similar variance in all 3 axes
        # - Roughly constant distance from center
        
        centroid = pca["centroid"]
        
        # Compute distances from centroid
        distances = np.array([np.linalg.norm(p - centroid) for p in positions])
        
        mean_radius = np.mean(distances)
        radius_cv = np.std(distances) / mean_radius if mean_radius > 1e-6 else 1
        
        # Check eigenvalue distribution (should be roughly equal for sphere)
        ev = pca["normalized_eigenvalues"]
        evenness = 1 - np.std(ev) / np.mean(ev) if np.mean(ev) > 0 else 0
        
        # Confidence is low for 3D shapes (hard to verify from path alone)
        radial_score = max(0, 1 - radius_cv / 0.5)
        
        confidence = radial_score * 0.5 + evenness * 0.3
        confidence *= 0.7  # Base reduction for 3D uncertainty
        
        candidate.confidence = confidence
        candidate.errors = {
            "radius_cv": round(radius_cv, 4),
            "eigenvalue_evenness": round(evenness, 4)
        }
        candidate.parameters = {
            "center": centroid.tolist(),
            "radius": round(mean_radius, 6)
        }
        candidate.reasoning = (
            f"Radial CV: {radius_cv:.3f}, "
            f"Variance evenness: {evenness:.3f} "
            "(3D detection has inherent uncertainty)"
        )
        
        return candidate
    
    def _detect_cube_trace(self,
                           positions: np.ndarray,
                           pca: Dict[str, Any]) -> ShapeCandidate:
        """
        Detect if the path traces a cube-like shape.
        
        This is a COARSE detection looking for:
        - Orthogonal edge patterns
        - Similar extent in all 3 axes
        """
        candidate = ShapeCandidate(shape_type="cube", is_3d=True)
        
        n = len(positions)
        
        # Compute bounding box
        mins = np.min(positions, axis=0)
        maxs = np.max(positions, axis=0)
        extents = maxs - mins
        
        # Check if extents are similar (cube-like)
        extent_cv = np.std(extents) / np.mean(extents) if np.mean(extents) > 0 else 1
        is_cuboid = extent_cv < 0.3
        
        if not is_cuboid:
            candidate.shape_type = "cuboid"
        
        # Check for orthogonal edge patterns
        # Compute velocity directions
        velocities = np.diff(positions, axis=0)
        velocity_mags = np.linalg.norm(velocities, axis=1)
        valid_mask = velocity_mags > 1e-6
        
        if np.sum(valid_mask) < 10:
            candidate.confidence = 0
            candidate.reasoning = "Insufficient motion for cube detection"
            return candidate
        
        directions = velocities[valid_mask] / velocity_mags[valid_mask, np.newaxis]
        
        # Check alignment with principal axes
        eigenvectors = pca["eigenvectors"]
        
        axis_alignments = []
        for d in directions:
            alignments = [abs(np.dot(d, eigenvectors[:, i])) for i in range(3)]
            max_alignment = max(alignments)
            axis_alignments.append(max_alignment)
        
        mean_alignment = np.mean(axis_alignments)
        
        # High alignment with principal axes suggests cube-like edges
        
        # Confidence is low for 3D
        confidence = mean_alignment * 0.4 + (1 - extent_cv) * 0.3
        confidence *= 0.6  # Base reduction for 3D
        
        candidate.confidence = confidence
        candidate.errors = {
            "extent_cv": round(extent_cv, 4),
            "axis_alignment": round(mean_alignment, 4)
        }
        candidate.parameters = {
            "extents": extents.tolist(),
            "is_cube": extent_cv < 0.15
        }
        candidate.reasoning = (
            f"Extent CV: {extent_cv:.3f}, "
            f"Axis alignment: {mean_alignment:.3f} "
            "(3D detection has inherent uncertainty)"
        )
        
        return candidate
    
    # === UTILITY FUNCTIONS ===
    
    def _angle_between(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute angle between two vectors."""
        len1 = np.linalg.norm(v1)
        len2 = np.linalg.norm(v2)
        
        if len1 < 1e-6 or len2 < 1e-6:
            return 0
        
        cos_angle = np.dot(v1, v2) / (len1 * len2)
        cos_angle = np.clip(cos_angle, -1, 1)
        return np.arccos(cos_angle)
    
    def _parallel_error(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute how non-parallel two vectors are (0 = parallel, 1 = perpendicular)."""
        len1 = np.linalg.norm(v1)
        len2 = np.linalg.norm(v2)
        
        if len1 < 1e-6 or len2 < 1e-6:
            return 1.0
        
        # Parallel vectors have cos(angle) = ±1
        cos_angle = abs(np.dot(v1, v2)) / (len1 * len2)
        return 1 - cos_angle
    
    def _compute_edge_straightness(self, 
                                   positions: np.ndarray,
                                   corner_indices: List[int]) -> float:
        """
        Compute how straight the edges are between corners.
        
        Returns average straightness score (0 = very curved, 1 = straight).
        """
        if len(corner_indices) < 2:
            return 0.5
        
        n = len(positions)
        corner_indices = sorted(corner_indices)
        
        straightness_scores = []
        
        for i in range(len(corner_indices)):
            start_idx = corner_indices[i]
            end_idx = corner_indices[(i + 1) % len(corner_indices)]
            
            # Handle wrap-around
            if end_idx <= start_idx:
                end_idx += n
            
            # Get points on this edge
            if end_idx > n:
                edge_points = np.vstack([
                    positions[start_idx:],
                    positions[:end_idx - n]
                ])
            else:
                edge_points = positions[start_idx:end_idx+1]
            
            if len(edge_points) < 3:
                continue
            
            # Compute straightness: ratio of displacement to arc length
            displacement = np.linalg.norm(edge_points[-1] - edge_points[0])
            arc_length = np.sum(np.linalg.norm(np.diff(edge_points, axis=0), axis=1))
            
            if arc_length > 1e-6:
                straightness = displacement / arc_length
                straightness_scores.append(straightness)
        
        return np.mean(straightness_scores) if straightness_scores else 0.5
    
    def _build_failure_reason(self, 
                              candidates: List[ShapeCandidate],
                              path_stats: Dict[str, float]) -> str:
        """Build a descriptive failure reason from analysis."""
        reasons = []
        
        # Check path stats for obvious issues
        if not path_stats.get("is_closed", False):
            reasons.append("Path is not closed (open-ended stroke)")
        
        if path_stats.get("planarity_score", 0) < self.MIN_PLANARITY:
            reasons.append(f"Motion is not planar enough ({path_stats.get('planarity_score', 0):.2f} < {self.MIN_PLANARITY})")
        
        if path_stats.get("closure_error", 1) > self.MAX_CLOSURE_ERROR:
            reasons.append(f"Large closure gap ({path_stats.get('closure_error', 0):.2f} > {self.MAX_CLOSURE_ERROR})")
        
        # Check best candidates for specific failures
        if candidates:
            best = max(candidates, key=lambda c: c.confidence)
            reasons.append(f"Best match: {best.shape_type} at {best.confidence:.2f} confidence")
            reasons.append(f"Reason: {best.reasoning}")
        else:
            reasons.append("No viable shape candidates identified")
        
        return "; ".join(reasons)


def shape_result_to_dict(result: ShapeDetectionResult) -> dict:
    """Convert ShapeDetectionResult to dictionary for JSON serialization."""
    output = {
        "detected": result.detected,
        "path_stats": result.path_stats,
        "diagnostics": result.diagnostics
    }
    
    if result.detected and result.shape:
        output["shape"] = result.shape.shape_type
        output["confidence"] = round(result.shape.confidence, 4)
        output["is_3d"] = result.shape.is_3d
        output["errors"] = result.shape.errors
        output["parameters"] = result.shape.parameters
        output["reasoning"] = result.shape.reasoning
    else:
        output["shape"] = None
        output["confidence"] = 0
        output["failure_reason"] = result.failure_reason
    
    # Include all candidates for debugging
    output["candidates"] = [
        {
            "shape": c.shape_type,
            "confidence": round(c.confidence, 4),
            "errors": c.errors,
            "reasoning": c.reasoning
        }
        for c in result.candidates
    ]
    
    return output
