"""
Motion Processor - Air-to-Art Sculptor

This module handles the complete motion processing pipeline:
1. Raw IMU data → Physical units conversion
2. Noise filtering (gravity removal, temporal smoothing, drift control)
3. Physics-based motion reconstruction (acceleration → velocity → position)
4. Motion feature extraction (continuous descriptors, not discrete labels)

UPDATED: Now also integrates trajectory reconstruction for intent-aware
drawing reconstruction and shape detection.

ENGINEERING PHILOSOPHY:
- Motion → geometry → descriptors → language → art
- This is NOT gesture recognition (but we CAN detect shapes now)
- Same motion may produce different interpretations
- Ambiguity is embraced, never hidden
- Shape detection is DETERMINISTIC and EXPLAINABLE

DUAL PIPELINE:
1. Motion Semantics (ORIGINAL): curvature, smoothness, energy, etc.
2. Intent-Aware Drawing (NEW): trajectory reconstruction + shape detection
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import math

from . import motion_features as geometry_features

# Import new trajectory and shape detection modules
# from .trajectory import TrajectoryReconstructor, TrajectoryResult, trajectory_to_dict
# from .shape_detector import ShapeDetector, ShapeDetectionResult, shape_result_to_dict
# from .arbitration import Arbitrator, ArbitrationResult, OutputMode, arbitration_to_dict


# ==================== GEOMETRY SHAPE PIPELINE ====================

def rdp(points, epsilon):
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    line = end - start
    line_norm = np.linalg.norm(line)
    dmax, index = 0, 0

    for i in range(1, len(points) - 1):
        d = np.linalg.norm(np.cross(line, points[i] - start)) / (line_norm + 1e-6)
        if d > dmax:
            index, dmax = i, d

    if dmax > epsilon:
        res1 = rdp(points[:index+1], epsilon)
        res2 = rdp(points[index:], epsilon)
        return np.vstack((res1[:-1], res2))
    return np.vstack((start, end))


def fit_circle_least_squares(points):
    x, y = points[:, 0], points[:, 1]
    A = np.column_stack([2*x, 2*y, np.ones(len(points))])
    b = x**2 + y**2
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c0 = c
    radius = np.sqrt(c0 + cx**2 + cy**2)
    dists = np.sqrt((x - cx)**2 + (y - cy)**2)
    residual = np.mean(np.abs(dists - radius))
    return radius, residual


def detect_shape_from_path(path2d):
    simplified = rdp(path2d, epsilon=0.02)
    n = len(simplified)
    bbox = np.ptp(simplified, axis=0)
    if np.max(bbox) < 0.05:
        return "unknown", 0.1
    # --- Closure test ---
    start_end_dist = np.linalg.norm(path2d[0] - path2d[-1])
    bbox_size = np.max(np.ptp(path2d, axis=0)) + 1e-6
    closure_ratio = start_end_dist / bbox_size

    is_closed = closure_ratio < 0.2

    radius, residual = fit_circle_least_squares(path2d)
    circularity = residual / (radius + 1e-6)

    if is_closed and circularity < 0.15:
        return "circle", 1 - circularity

    if is_closed and 3 <= n <= 7:
        return "polygon", 0.85

    return "unknown", 0.3
def resample_path_uniform(path, n_points=120):
    """Resample polyline to uniform arc-length spacing."""
    deltas = np.diff(path, axis=0)
    dists = np.linalg.norm(deltas, axis=1)
    cumulative = np.insert(np.cumsum(dists), 0, 0)
    total_length = cumulative[-1]

    if total_length < 1e-6:
        return path

    uniform_dists = np.linspace(0, total_length, n_points)
    resampled = []

    j = 0
    for d in uniform_dists:
        while j < len(cumulative) - 2 and cumulative[j+1] < d:
            j += 1
        t = (d - cumulative[j]) / (cumulative[j+1] - cumulative[j] + 1e-6)
        p = path[j] * (1 - t) + path[j+1] * t
        resampled.append(p)

    return np.array(resampled)
def smooth_path(path, window=7):
    """Simple moving average smoothing for geometry path."""
    if len(path) < window:
        return path
    kernel = np.ones(window) / window
    x = np.convolve(path[:, 0], kernel, mode='same')
    y = np.convolve(path[:, 1], kernel, mode='same')
    return np.column_stack((x, y))



@dataclass
class MotionDescriptors:
    """
    Continuous motion descriptors extracted from reconstructed path.
    
    These are NOT discrete labels or gesture classifications.
    They are continuous measurements that inform semantic interpretation.
    """
    # Path geometry
    total_path_length: float = 0.0          # Total distance traveled
    displacement: float = 0.0                # Start to end distance
    path_efficiency: float = 0.0             # displacement / path_length (0-1)
    bounding_box: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # x, y, z extents
    
    # Curvature analysis
    mean_curvature: float = 0.0              # Average curvature along path
    max_curvature: float = 0.0               # Peak curvature
    curvature_variance: float = 0.0          # How variable is the curvature
    
    # Closure analysis
    closure_ratio: float = 0.0               # How close end is to start (0=closed, 1=open)
    
    # Direction changes
    num_direction_changes: int = 0           # Sharp direction reversals
    direction_change_intensity: float = 0.0  # How sharp are the turns
    
    # Symmetry (approximate)
    symmetry_score: float = 0.0              # 0=asymmetric, 1=symmetric
    
    # Speed profile
    mean_speed: float = 0.0
    max_speed: float = 0.0
    speed_variance: float = 0.0
    acceleration_intensity: float = 0.0       # How much speed changes
    
    # Energy metrics
    kinetic_energy_total: float = 0.0        # Integral of v²
    energy_bursts: int = 0                   # Number of high-energy moments
    
    # Smoothness
    smoothness_score: float = 0.0            # 0=angular, 1=smooth
    jerk_magnitude: float = 0.0              # Rate of acceleration change
    
    # Dimensionality
    dimensionality: float = 0.0              # 1=linear, 2=planar, 3=volumetric
    planarity_score: float = 0.0             # How planar is the motion
    primary_plane: str = "XY"                # Dominant plane of motion
    
    # Temporal characteristics
    rhythm_regularity: float = 0.0           # How regular/periodic is the motion
    motion_duration_effective: float = 0.0   # Time with significant motion
    
    # Confidence
    signal_quality: float = 0.0              # 0=noisy/weak, 1=clear/strong
    motion_confidence: float = 0.0           # Overall confidence in reconstruction


class MotionProcessor:
    """
    Complete motion processing pipeline.
    
    Converts raw IMU data into meaningful motion descriptors through:
    1. Physical unit conversion
    2. Multi-stage noise filtering
    3. Physics-based integration
    4. Feature extraction
    
    UPDATED: Now also runs the intent-aware drawing pipeline:
    5. Advanced trajectory reconstruction
    6. Geometric shape detection
    7. Output mode arbitration
    """
    
    def __init__(self):
        # Default sensor configuration (overridden by payload)
        self.accel_sensitivity = 16384.0  # LSB/g for ±2g range
        self.gyro_sensitivity = 131.0     # LSB/(°/s) for ±250°/s range
        
        # Noise filtering parameters (tuned for hand motion @ 20Hz)
        # --------------------------------------------------------
        
        # Gravity estimation low-pass filter constant
        # α = dt / (τ + dt) where τ is time constant
        # For hand motion, we want τ ≈ 0.5s (gravity changes slowly)
        # At 20Hz (dt=0.05s): α ≈ 0.05 / (0.5 + 0.05) ≈ 0.09
        self.gravity_alpha = 0.1
        
        # Temporal smoothing window (samples)
        # At 20Hz, window of 3 = 150ms smoothing
        # This removes high-frequency noise while preserving gesture dynamics
        self.smoothing_window = 3
        
        # Velocity damping factor (applied each step)
        # Counteracts integration drift by gently pulling velocity toward zero
        # 0.98 means 2% velocity reduction per sample
        self.velocity_damping = 0.98
        
        # Zero-velocity threshold (m/s²)
        # If acceleration magnitude is below this, assume stationary
        # Typical hand tremor is ~0.05-0.1g = 0.5-1.0 m/s²
        self.zero_velocity_threshold = 0.3
        
        # Direction change threshold (radians)
        # Angle change > this is considered a "sharp turn"
        # Lowered to 30 degrees to match hand-drawn shapes
        self.direction_change_threshold = np.pi / 6  # 30 degrees (was 45)
        
        # Energy burst threshold (relative to mean)
        self.energy_burst_ratio = 2.5
        
        # === NEW: Intent-aware drawing components ===
        # self.trajectory_reconstructor = TrajectoryReconstructor()
        # self.shape_detector = ShapeDetector()
        # self.arbitrator = Arbitrator()
        
    def process(self, payload: dict) -> Tuple[MotionDescriptors, np.ndarray]:
        """
        Main processing entry point.
        
        Args:
            payload: Raw IMU data from ESP8266
            
        Returns:
            Tuple of (MotionDescriptors, reconstructed_path)
            
        NOTE: This preserves the original API. For extended results including
        shape detection, use process_with_shape_detection() instead.
        """
        # Extract configuration from payload
        config = payload.get('config', {})
        self.accel_sensitivity = config.get('accel_sensitivity', 16384.0)
        self.gyro_sensitivity = config.get('gyro_sensitivity', 131.0)
        
        sample_rate = payload.get('sample_rate_hz', 20)
        dt = 1.0 / sample_rate
        
        samples = payload.get('samples', [])
        if len(samples) < 10:
            # Insufficient data - return empty descriptors
            return self._create_low_confidence_descriptors(), np.zeros((1, 3))
        
        # Step 1: Convert to physical units
        accel, gyro = self._convert_to_physical_units(samples)
        
        # Step 2: Filter noise
        accel_filtered = self._filter_noise(accel, dt)
        
        # Step 3: Reconstruct motion path
        positions = self._reconstruct_path(accel_filtered, dt)
        
        # Step 4: Extract motion descriptors
        descriptors = self._extract_descriptors(positions, accel_filtered, dt)
        
        return descriptors, positions
    
    # def process_with_shape_detection(self, payload: dict) -> dict:
    #     """
    #     Extended processing entry point with shape detection.
        
    #     This runs BOTH pipelines:
    #     1. Original motion semantics (preserved completely)
    #     2. Intent-aware drawing reconstruction (NEW)
        
    #     Args:
    #         payload: Raw IMU data from ESP8266
            
    #     Returns:
    #         Dictionary containing:
    #         - descriptors: MotionDescriptors (original)
    #         - positions: Basic reconstructed path (original)
    #         - trajectory: TrajectoryResult (NEW)
    #         - shape_detection: ShapeDetectionResult (NEW)
    #         - arbitration: ArbitrationResult (NEW)
    #     """
    #     # === ORIGINAL PIPELINE (PRESERVED) ===
    #     descriptors, positions = self.process(payload)
        
    #     # === NEW: INTENT-AWARE DRAWING PIPELINE ===
        
    #     # Extract filtered acceleration for trajectory reconstruction
    #     config = payload.get('config', {})
    #     self.accel_sensitivity = config.get('accel_sensitivity', 16384.0)
    #     self.gyro_sensitivity = config.get('gyro_sensitivity', 131.0)
        
    #     sample_rate = payload.get('sample_rate_hz', 20)
    #     dt = 1.0 / sample_rate
        
    #     samples = payload.get('samples', [])
        
    #     if len(samples) < 10:
    #         # Insufficient data
    #         trajectory = TrajectoryResult()
    #         shape_result = ShapeDetectionResult()
    #         shape_result.failure_reason = "Insufficient samples for analysis"
    #         arbitration = ArbitrationResult()
    #         arbitration.mode = OutputMode.NO_MOTION
    #         arbitration.decision_reasoning = "Insufficient motion data"
    #     else:
    #         # Get filtered acceleration
    #         accel, _ = self._convert_to_physical_units(samples)
    #         accel_filtered = self._filter_noise(accel, dt)
            
    #         # Step 1: Advanced trajectory reconstruction
    #         trajectory = self.trajectory_reconstructor.reconstruct(
    #             accel_filtered, dt,
    #             apply_zupt=True,
    #             apply_closure_correction=True,
    #             apply_planar_fitting=True
    #         )
            
    #         # Step 2: Shape detection on reconstructed trajectory
    #         # Geometry-preserving shape path
    #         shape_path2d = self._build_shape_trajectory(accel_filtered)
    #         shape_path2d = resample_path_uniform(shape_path2d)
    #         shape_path2d = smooth_path(shape_path2d)
    #         shape_name, confidence = detect_shape_from_path(shape_path2d)

    #         shape_result = ShapeDetectionResult()
    #         shape_result.detected_shape = shape_name
    #         shape_result.confidence = confidence

            
    #         # Step 3: Arbitrate output mode
    #         arbitration = self.arbitrator.arbitrate(
    #             shape_result=shape_result,
    #             motion_confidence=descriptors.motion_confidence,
    #             path_length=trajectory.total_length,
    #             positions_2d=trajectory.positions_2d if trajectory.is_planar else None,
    #             positions_3d=trajectory.positions_3d,
    #             is_planar=trajectory.is_planar
    #         )
        
    #     return {
    #         'descriptors': descriptors,
    #         'positions': positions,
    #         'trajectory': trajectory,
    #         'shape_detection': shape_result,
    #         'arbitration': arbitration
    #     }
    
    def _convert_to_physical_units(self, samples: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert raw ADC values to physical units.
        
        Accelerometer: raw → g → m/s²
        Gyroscope: raw → °/s → rad/s
        
        ENGINEERING DECISION: Convert to SI units for physics calculations.
        g = 9.81 m/s² for intuitive interpretation.
        """
        n = len(samples)
        accel = np.zeros((n, 3))
        gyro = np.zeros((n, 3))
        
        for i, s in enumerate(samples):
            # Convert accelerometer: raw → g → m/s²
            accel[i, 0] = (s['ax'] / self.accel_sensitivity) * 9.81
            accel[i, 1] = (s['ay'] / self.accel_sensitivity) * 9.81
            accel[i, 2] = (s['az'] / self.accel_sensitivity) * 9.81
            
            # Convert gyroscope: raw → °/s → rad/s
            gyro[i, 0] = np.radians(s['gx'] / self.gyro_sensitivity)
            gyro[i, 1] = np.radians(s['gy'] / self.gyro_sensitivity)
            gyro[i, 2] = np.radians(s['gz'] / self.gyro_sensitivity)
        
        return accel, gyro
    
    def _filter_noise(self, accel: np.ndarray, dt: float) -> np.ndarray:
        """
        Multi-stage noise filtering pipeline.
        
        A. Gravity Removal
           - Low-pass filter estimates gravity vector
           - Subtract gravity from accelerometer readings
           
        B. Temporal Smoothing
           - Moving average removes high-frequency noise
           
        C. Threshold Filtering
           - Small accelerations are zeroed (likely noise)
        
        ENGINEERING DECISIONS EXPLAINED:
        
        GRAVITY REMOVAL:
        The MPU6050 accelerometer measures all forces, including gravity.
        When held still, it reads ~1g in the "down" direction.
        We use an exponential low-pass filter to estimate gravity:
            gravity_estimate = α * current_accel + (1-α) * previous_gravity
        
        With α=0.1, the filter adapts slowly to orientation changes
        but ignores quick hand movements. This works because:
        - Gravity is constant in magnitude (~9.81 m/s²)
        - Hand orientation changes slowly compared to motion
        - Hand accelerations are brief, gravity is continuous
        
        TEMPORAL SMOOTHING:
        Raw accelerometer data has high-frequency noise from:
        - ADC quantization
        - Sensor internal noise
        - Vibrations transmitted through hand
        
        A 3-sample moving average at 20Hz:
        - Smoothing window = 150ms
        - Human reaction time ~150-300ms
        - This preserves intentional motion while filtering noise
        
        THRESHOLD FILTERING:
        Human hands have natural tremor (~8-12Hz, 0.05-0.1g).
        Accelerations below 0.3 m/s² (~0.03g) are ambiguous.
        We zero these to prevent drift accumulation.
        """
        n = len(accel)
        
        # A. GRAVITY REMOVAL via exponential low-pass filter
        # --------------------------------------------------
        # Initialize gravity estimate with first sample
        # (assumes device starts relatively still)
        gravity = np.copy(accel[0])
        
        # Normalize to 1g magnitude if reasonable
        g_mag = np.linalg.norm(gravity)
        if g_mag > 5.0:  # At least 0.5g detected
            gravity = gravity / g_mag * 9.81
        else:
            gravity = np.array([0, 0, 9.81])  # Default: Z-up
        
        accel_no_gravity = np.zeros_like(accel)
        
        for i in range(n):
            # Update gravity estimate with low-pass filter
            # Low alpha = slow adaptation = good gravity tracking
            gravity = self.gravity_alpha * accel[i] + (1 - self.gravity_alpha) * gravity
            
            # Renormalize gravity to ~9.81 m/s² (gravity doesn't change magnitude)
            g_mag = np.linalg.norm(gravity)
            if g_mag > 1.0:
                gravity = gravity / g_mag * 9.81
            
            # Subtract gravity from acceleration
            accel_no_gravity[i] = accel[i] - gravity
        
        # B. TEMPORAL SMOOTHING via moving average
        # ----------------------------------------
        # uniform_filter1d applies moving average along each axis
        # mode='nearest' pads edges with nearest value (no ringing)
        accel_smoothed = np.zeros_like(accel_no_gravity)
        for axis in range(3):
            accel_smoothed[:, axis] = uniform_filter1d(
                accel_no_gravity[:, axis], 
                size=self.smoothing_window,
                mode='nearest'
            )
        
        # C. THRESHOLD FILTERING
        # ----------------------
        # Zero out accelerations below noise floor
        magnitudes = np.linalg.norm(accel_smoothed, axis=1)
        noise_mask = magnitudes < self.zero_velocity_threshold
        accel_smoothed[noise_mask] = 0
        
        return accel_smoothed
    def _build_shape_trajectory(self, accel_filtered: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(accel_filtered, axis=1, keepdims=True) + 1e-6
        direction = accel_filtered / norms

        var = np.var(direction, axis=0)
        drop_axis = np.argmin(var)

        if drop_axis == 0:
            path2d = direction[:, 1:3]
        elif drop_axis == 1:
            path2d = direction[:, [0, 2]]
        else:
            path2d = direction[:, 0:2]

        path2d = np.cumsum(path2d, axis=0)
        path2d -= np.mean(path2d, axis=0)
        return path2d

    
    def _reconstruct_path(self, accel: np.ndarray, dt: float) -> np.ndarray:
        """
        Reconstruct 3D path from acceleration using numerical integration.
        
        Physics pipeline:
        1. acceleration → velocity (trapezoidal integration)
        2. velocity → position (trapezoidal integration)
        3. Center at origin
        4. Normalize scale
        
        DRIFT CONTROL:
        IMU integration is inherently drift-prone because:
        - Small acceleration bias accumulates in velocity
        - Velocity bias accumulates in position
        
        We combat this with:
        1. Velocity damping: multiply velocity by 0.98 each step
           This creates a gentle "friction" that prevents runaway drift
        2. Zero-velocity updates: when acceleration is near zero, reduce velocity
           This assumes periods of rest between movements
        
        ENGINEERING DECISION: Velocity damping of 0.98
        - At 20Hz, this means velocity halves in ~35 samples (1.7 seconds)
        - This matches natural gesture duration (most < 2 seconds of continuous motion)
        - Faster damping (0.9) would truncate gestures
        - Slower damping (0.99) allows too much drift
        """
        n = len(accel)
        velocity = np.zeros((n, 3))
        position = np.zeros((n, 3))
        
        for i in range(1, n):
            # Trapezoidal integration: v = v_prev + (a_prev + a_curr) * dt / 2
            velocity[i] = velocity[i-1] + (accel[i-1] + accel[i]) * dt / 2
            
            # Apply velocity damping to fight drift
            velocity[i] *= self.velocity_damping
            
            # Zero-velocity update when stationary
            # If acceleration is very small, we're probably not moving
            if np.linalg.norm(accel[i]) < self.zero_velocity_threshold * 0.5:
                velocity[i] *= 0.8  # Additional damping when "stationary"
            
            # Trapezoidal integration: p = p_prev + (v_prev + v_curr) * dt / 2
            position[i] = position[i-1] + (velocity[i-1] + velocity[i]) * dt / 2
        
        # Center path at origin
        centroid = np.mean(position, axis=0)
        position -= centroid
        
        # Normalize scale (map to unit cube for consistent feature extraction)
        max_extent = np.max(np.abs(position))
        if max_extent > 0.001:  # Avoid division by near-zero
            position /= max_extent
        
        return position
    
    def _extract_descriptors(self, positions: np.ndarray, accel: np.ndarray, 
                            dt: float) -> MotionDescriptors:
        """
        Extract continuous motion descriptors from reconstructed path.
        
        These descriptors inform semantic interpretation without
        being discrete gesture labels.
        """
        n = len(positions)
        desc = MotionDescriptors()
        
        if n < 3:
            desc.motion_confidence = 0.0
            return desc
        
        # ==================== PATH GEOMETRY ====================
        
        # Calculate segment lengths and velocities
        segments = np.diff(positions, axis=0)
        segment_lengths = np.linalg.norm(segments, axis=1)
        
        # Total path length
        desc.total_path_length = np.sum(segment_lengths)
        
        # Displacement (start to end)
        desc.displacement = np.linalg.norm(positions[-1] - positions[0])
        
        # Path efficiency (1 = straight line, 0 = returns to start)
        if desc.total_path_length > 0.001:
            desc.path_efficiency = desc.displacement / desc.total_path_length
        
        # Bounding box
        mins = np.min(positions, axis=0)
        maxs = np.max(positions, axis=0)
        desc.bounding_box = tuple(maxs - mins)
        
        # ==================== CLOSURE ANALYSIS ====================
        
        # How close does the path come to closing on itself?
        # 0 = perfectly closed, 1 = maximally open (relative to path length)
        if desc.total_path_length > 0.001:
            desc.closure_ratio = desc.displacement / desc.total_path_length
        else:
            desc.closure_ratio = 0.0
        
        # ==================== CURVATURE ANALYSIS ====================
        
        # Curvature = rate of direction change
        # κ = |dT/ds| where T is unit tangent
        curvatures = []
        for i in range(1, n-1):
            v1 = positions[i] - positions[i-1]
            v2 = positions[i+1] - positions[i]
            
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            
            if len1 > 0.001 and len2 > 0.001:
                # Normalized direction vectors
                t1 = v1 / len1
                t2 = v2 / len2
                
                # Curvature approximation: angle change / arc length
                dot = np.clip(np.dot(t1, t2), -1, 1)
                angle = np.arccos(dot)
                arc_length = (len1 + len2) / 2
                
                if arc_length > 0.001:
                    curvatures.append(angle / arc_length)
        
        if curvatures:
            desc.mean_curvature = np.mean(curvatures)
            desc.max_curvature = np.max(curvatures)
            desc.curvature_variance = np.var(curvatures)
        
        # ==================== DIRECTION CHANGES ====================
        
        # Count sharp direction changes (>60 degrees)
        direction_changes = []
        for i in range(1, n-1):
            v1 = positions[i] - positions[i-1]
            v2 = positions[i+1] - positions[i]
            
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            
            if len1 > 0.01 and len2 > 0.01:
                dot = np.clip(np.dot(v1/len1, v2/len2), -1, 1)
                angle = np.arccos(dot)
                
                if angle > self.direction_change_threshold:
                    direction_changes.append(angle)
        
        desc.num_direction_changes = len(direction_changes)
        if direction_changes:
            desc.direction_change_intensity = np.mean(direction_changes)
        
        # DEBUG: Log direction change detection
        import sys
        angles_found = []
        for i in range(1, min(n-1, 50)):
            v1 = positions[i] - positions[i-1]
            v2 = positions[i+1] - positions[i]
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            if len1 > 0.01 and len2 > 0.01:
                angle = np.arccos(np.clip(np.dot(v1/len1, v2/len2), -1, 1))
                angles_found.append(np.degrees(angle))
        if angles_found:
            print(f"[DIRECTION DEBUG] angles (deg): min={min(angles_found):.1f}, max={max(angles_found):.1f}, mean={np.mean(angles_found):.1f}, threshold={np.degrees(self.direction_change_threshold):.1f}°, found={len(direction_changes)}", file=sys.stderr)
        
        # ==================== SPEED PROFILE ====================
        
        speeds = segment_lengths / dt
        
        desc.mean_speed = np.mean(speeds) if len(speeds) > 0 else 0
        desc.max_speed = np.max(speeds) if len(speeds) > 0 else 0
        desc.speed_variance = np.var(speeds) if len(speeds) > 0 else 0
        
        # Acceleration intensity (how much does speed change)
        if len(speeds) > 1:
            speed_changes = np.abs(np.diff(speeds))
            desc.acceleration_intensity = np.mean(speed_changes)
        
        # ==================== ENERGY METRICS ====================
        
        # Kinetic energy ∝ v²
        kinetic_energy = speeds ** 2
        desc.kinetic_energy_total = np.sum(kinetic_energy) * dt
        
        # Count energy bursts (moments significantly above mean)
        mean_energy = np.mean(kinetic_energy)
        if mean_energy > 0.001:
            bursts = kinetic_energy > (mean_energy * self.energy_burst_ratio)
            desc.energy_bursts = np.sum(bursts)
        
        # ==================== SMOOTHNESS ====================
        
        # Jerk = rate of acceleration change (lower = smoother)
        if len(accel) > 1:
            jerk = np.diff(accel, axis=0) / dt
            jerk_magnitudes = np.linalg.norm(jerk, axis=1)
            desc.jerk_magnitude = np.mean(jerk_magnitudes)
            
            # Normalize jerk to smoothness score (0=jerky, 1=smooth)
            # Empirical scaling: IMU hand motion typically has jerk 5-100
            # Cap jerk to reasonable range for hand motion
            jerk_clamped = min(desc.jerk_magnitude, 100)
            desc.smoothness_score = max(0, 1 - jerk_clamped / 50)
        
        # ==================== SYMMETRY ====================
        
        # Approximate symmetry by comparing first and second half of path
        mid = n // 2
        if mid > 5:
            first_half = positions[:mid]
            second_half = positions[mid:]
            
            # Reverse second half for comparison
            second_reversed = second_half[::-1]
            
            # Resample to same length
            min_len = min(len(first_half), len(second_reversed))
            first_half = first_half[:min_len]
            second_reversed = second_reversed[:min_len]
            
            # Compute shape similarity
            diff = np.linalg.norm(first_half - second_reversed, axis=1)
            mean_diff = np.mean(diff)
            
            # Normalize (lower diff = higher symmetry)
            # Scale based on bounding box size
            scale = max(desc.bounding_box)
            if scale > 0.01:
                desc.symmetry_score = max(0, 1 - mean_diff / scale)
        
        # ==================== DIMENSIONALITY (PCA) ====================
        
        # Use PCA to determine if motion is linear, planar, or volumetric
        if n > 10:
            centered = positions - np.mean(positions, axis=0)
            cov = np.cov(centered.T)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            eigenvalues = np.sort(eigenvalues)[::-1]  # Descending
            
            # Normalize eigenvalues
            total_var = np.sum(eigenvalues)
            if total_var > 1e-10:
                eigenvalues = eigenvalues / total_var
                
                # Dimensionality: weighted sum based on variance distribution
                # If one component dominates → linear (dim≈1)
                # If two components dominate → planar (dim≈2)
                # If all three similar → volumetric (dim≈3)
                desc.dimensionality = 1 + eigenvalues[1] + eigenvalues[2]
                
                # Planarity: how much variance in first two components
                desc.planarity_score = eigenvalues[0] + eigenvalues[1]
                
                # Determine primary plane
                primary_idx = np.argmin(eigenvalues)  # Smallest = normal direction
                plane_names = ["YZ", "XZ", "XY"]
                desc.primary_plane = plane_names[primary_idx]
        
        # ==================== RHYTHM / PERIODICITY ====================
        
        # Analyze speed profile for periodic patterns
        if len(speeds) > 10:
            # Simple autocorrelation to detect rhythm
            speed_centered = speeds - np.mean(speeds)
            autocorr = np.correlate(speed_centered, speed_centered, mode='full')
            autocorr = autocorr[len(autocorr)//2:]  # Second half
            
            # Normalize
            if autocorr[0] > 0:
                autocorr = autocorr / autocorr[0]
                
                # Find peaks in autocorrelation (indicates periodicity)
                # Simple peak detection: local maxima above 0.3
                peaks = 0
                for i in range(2, len(autocorr)-2):
                    if (autocorr[i] > autocorr[i-1] and 
                        autocorr[i] > autocorr[i+1] and
                        autocorr[i] > 0.3):
                        peaks += 1
                
                desc.rhythm_regularity = min(1.0, peaks / 3)  # Normalize to 0-1
        
        # ==================== EFFECTIVE MOTION DURATION ====================
        
        # How much of the capture time had significant motion?
        moving_samples = np.sum(segment_lengths > 0.01)
        desc.motion_duration_effective = moving_samples * dt
        
        # ==================== SIGNAL QUALITY ====================
        
        # Estimate signal quality based on:
        # - Path length (too short = low quality)
        # - Variance (no variance = no motion)
        
        accel_magnitude = np.linalg.norm(accel, axis=1)
        accel_variance = np.var(accel_magnitude)
        
        # Quality factors
        length_factor = min(1.0, desc.total_path_length / 0.5)  # Expect >0.5 units
        variance_factor = min(1.0, accel_variance / 1.0)  # Expect variance
        
        desc.signal_quality = (length_factor + variance_factor) / 2
        
        # ==================== MOTION CONFIDENCE ====================
        
        # Overall confidence in the motion interpretation
        confidence_factors = [
            desc.signal_quality,
            min(1.0, desc.total_path_length / 0.3),
            min(1.0, desc.motion_duration_effective / 1.0),
            1.0 if desc.mean_speed > 0.01 else 0.5
        ]
        
        desc.motion_confidence = np.mean(confidence_factors)
        
        return desc
    
    def _create_low_confidence_descriptors(self) -> MotionDescriptors:
        """Create descriptors for insufficient/invalid data."""
        desc = MotionDescriptors()
        desc.motion_confidence = 0.1
        desc.signal_quality = 0.1
        desc.smoothness_score = 0.5  # Neutral
        return desc


# ==================== UTILITY FUNCTIONS ====================

def format_descriptors_for_debug(desc: MotionDescriptors) -> dict:
    """Convert descriptors to dictionary for JSON serialization."""
    return {
        'path_geometry': {
            'total_path_length': round(desc.total_path_length, 4),
            'displacement': round(desc.displacement, 4),
            'path_efficiency': round(desc.path_efficiency, 4),
            'bounding_box': [round(x, 4) for x in desc.bounding_box],
        },
        'curvature': {
            'mean': round(desc.mean_curvature, 4),
            'max': round(desc.max_curvature, 4),
            'variance': round(desc.curvature_variance, 4),
        },
        'closure': {
            'closure_ratio': round(desc.closure_ratio, 4),
        },
        'direction_changes': {
            'count': desc.num_direction_changes,
            'intensity': round(desc.direction_change_intensity, 4),
        },
        'speed_profile': {
            'mean': round(desc.mean_speed, 4),
            'max': round(desc.max_speed, 4),
            'variance': round(desc.speed_variance, 4),
            'acceleration_intensity': round(desc.acceleration_intensity, 4),
        },
        'energy': {
            'total': round(desc.kinetic_energy_total, 4),
            'bursts': desc.energy_bursts,
        },
        'smoothness': {
            'score': round(desc.smoothness_score, 4),
            'jerk_magnitude': round(desc.jerk_magnitude, 4),
        },
        'symmetry': {
            'score': round(desc.symmetry_score, 4),
        },
        'dimensionality': {
            'value': round(desc.dimensionality, 4),
            'planarity': round(desc.planarity_score, 4),
            'primary_plane': desc.primary_plane,
        },
        'rhythm': {
            'regularity': round(desc.rhythm_regularity, 4),
        },
        'temporal': {
            'effective_duration': round(desc.motion_duration_effective, 4),
        },
        'confidence': {
            'signal_quality': round(desc.signal_quality, 4),
            'motion_confidence': round(desc.motion_confidence, 4),
        }
    }


def format_extended_results(results: dict) -> dict:
    """
    Format extended processing results for JSON serialization.
    
    Handles the output from process_with_shape_detection().
    """
    output = {
        'motion_descriptors': format_descriptors_for_debug(results['descriptors']),
        'positions': results['positions'].tolist() if hasattr(results['positions'], 'tolist') else results['positions'],
    }
    
    # Add trajectory reconstruction results
    if 'trajectory' in results:
        output['trajectory'] = trajectory_to_dict(results['trajectory'])
    
    # Add shape detection results
    if 'shape_detection' in results:
        output['shape_detection'] = shape_result_to_dict(results['shape_detection'])
    
    # Add arbitration results
    if 'arbitration' in results:
        output['arbitration'] = arbitration_to_dict(results['arbitration'])
    
    return output
# ==================== HACKATHON ADAPTER LAYER ====================

@dataclass
class MotionFeatures:
    energy_level: str = "medium"
    smoothness: float = 0.5
    direction_changes: int = 0
    is_stationary: bool = False
    is_planar: bool = True
    shape_candidates: List[Dict[str, Any]] = field(default_factory=list)
    shape_scores: Dict[str, float] = field(default_factory=dict)


def extract_motion_features(payload: dict) -> MotionFeatures:
    """
    Lightweight wrapper so backend can stay simple.
    Internally uses full MotionProcessor.
    """
    processor = MotionProcessor()
    descriptors, positions = processor.process(payload)

    f = MotionFeatures()

    # Energy mapping
    if descriptors.mean_speed > 0.7:
        f.energy_level = "high"
    elif descriptors.mean_speed < 0.2:
        f.energy_level = "low"
    else:
        f.energy_level = "medium"

    f.smoothness = descriptors.smoothness_score
    f.direction_changes = descriptors.num_direction_changes
    f.is_stationary = descriptors.total_path_length < 0.1
    f.is_planar = descriptors.planarity_score > 0.8

    # DEBUG: Log motion processor output
    import sys
    print(f"[MOTION DEBUG] path_length={descriptors.total_path_length:.3f}, mean_speed={descriptors.mean_speed:.3f}, smoothness={descriptors.smoothness_score:.3f}, direction_changes={descriptors.num_direction_changes}", file=sys.stderr)

    # Add deterministic geometry-based shape candidates for Gemini context
    try:
        geo_features = geometry_features.extract_motion_features(payload)
        if geo_features and geo_features.shape_scores:
            # Get original scores
            scores = geo_features.shape_scores
            best_shape, best_score = scores.best_shape()
            
            # Only apply biases if geometric detection is uncertain (best score < 0.5)
            # If geometry is confident, trust it!
            if best_score < 0.5 and best_shape != 'unknown':
                # Geometry is uncertain, apply motion-based biases
                smoothness = descriptors.smoothness_score
                closure = geo_features.geometry.closure_ratio if geo_features.geometry else 0.5
                is_planar = descriptors.planarity_score > 0.8
                
                # Define thresholds - MORE NUANCED closure categories
                high_smoothness = smoothness > 0.5
                low_smoothness = smoothness <= 0.5
                
                # Closure categories (more granular)
                very_closed = closure < 0.2   # Definitely closed shape
                moderately_closed = 0.2 <= closure < 0.4  # Somewhat closed
                ambiguous = 0.4 <= closure < 0.6  # Could be either
                moderately_open = 0.6 <= closure < 0.8  # Somewhat open
                very_open = closure >= 0.8  # Definitely open (line)
                
                # Apply biases based on smoothness + closure logic
                if high_smoothness and very_open:
                    # High smoothness + Very open = wave (2D) or line (1D)
                    if is_planar:
                        scores.wave *= 1.5
                        scores.line *= 1.3
                    else:
                        scores.line *= 1.5
                    scores.circle *= 0.5
                    scores.polygon *= 0.7
                    
                elif low_smoothness and very_open:
                    # Low smoothness + Very open = line (jagged)
                    scores.line *= 1.8
                    scores.wave *= 0.6
                    scores.circle *= 0.4
                    scores.polygon *= 0.6
                    
                elif low_smoothness and very_closed:
                    # Low smoothness + Very closed = polygon
                    scores.polygon *= 1.5
                    scores.circle *= 0.5
                    scores.line *= 0.4
                    scores.wave *= 0.4
                    
                elif high_smoothness and very_closed:
                    # High smoothness + Very closed = circle
                    scores.circle *= 2.0
                    scores.polygon *= 0.6
                    scores.line *= 0.3
                    scores.wave *= 0.5
                
                # For ambiguous/moderate cases, apply minimal bias
                elif ambiguous or moderately_closed or moderately_open:
                    # Don't aggressively bias - geometry is already uncertain
                    # Just slightly boost based on corner count
                    if geo_features.geometry.num_segments >= 2:
                        scores.polygon *= 1.1  # Slight polygon boost if corners present
                
                print(f"[BIAS DEBUG] Applied biases (geometry was uncertain: {best_score:.3f})", file=sys.stderr)
            else:
                print(f"[BIAS DEBUG] Skipped biases (geometry confident: {best_shape}={best_score:.3f})", file=sys.stderr)
            
            # Get top candidates AFTER bias application (or without if skipped)
            candidates_list = scores.top_candidates(5)
            
            # Filter out 'unknown' from candidates if other shapes have decent scores
            filtered_candidates = [
                (name, score) for name, score in candidates_list 
                if name != 'unknown' or score > 0.5
            ]
            
            # If we filtered everything out, keep at least top 3
            if not filtered_candidates:
                filtered_candidates = candidates_list[:3]
            
            # Store biased scores and candidates
            f.shape_scores = {k: float(v) for k, v in scores.__dict__.items()}
            f.shape_candidates = [
                {"shape": name, "score": float(score)}
                for name, score in filtered_candidates[:3]
            ]
            
            # DEBUG: Log final candidates
            print(f"[SHAPE CANDIDATES DEBUG] {f.shape_candidates}", file=sys.stderr)
    except Exception as e:
        # Geometry extraction is best-effort; keep pipeline robust
        import traceback
        print(f"[GEOMETRY ERROR] {e}", file=sys.stderr)
        traceback.print_exc(file=__import__('sys').stderr)

    return f


def features_to_dict(f: MotionFeatures) -> dict:
    return {
        "energy_level": f.energy_level,
        "smoothness": f.smoothness,
        "direction_changes": f.direction_changes,
        "is_stationary": f.is_stationary,
        "is_planar": f.is_planar,
        "shape_candidates": f.shape_candidates,
        "shape_scores": f.shape_scores
    }
