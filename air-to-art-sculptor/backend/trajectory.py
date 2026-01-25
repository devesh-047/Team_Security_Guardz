"""
Trajectory Reconstruction Module - Air-to-Art Sculptor

This module reconstructs the actual 3D trajectory from IMU data with advanced
drift correction and path analysis for intent-aware drawing reconstruction.

ENGINEERING PHILOSOPHY:
- This is RECONSTRUCTION, not recognition
- We attempt to recover what was actually drawn in the air
- Drift is the enemy - multiple techniques to combat it
- Output is a geometric path, not a classification

DRIFT CORRECTION TECHNIQUES:
1. Zero-Velocity Update (ZUPT) - Reset velocity when stationary
2. Path Closure Heuristic - Adjust for closed shapes
3. Planar Fitting - Constrain to best-fit plane for 2D drawings
4. Adaptive Damping - Stronger damping at motion boundaries
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import math


@dataclass
class TrajectoryResult:
    """
    Complete trajectory reconstruction result.
    
    Contains the reconstructed path along with confidence metrics
    and diagnostic information for shape detection.
    """
    # Reconstructed path points (Nx3 for 3D, or Nx2 if planar)
    positions_3d: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    positions_2d: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    
    # Is the motion primarily planar?
    is_planar: bool = False
    planarity_score: float = 0.0  # 0-1, higher = more planar
    
    # Best-fit plane parameters (normal vector, d)
    plane_normal: np.ndarray = field(default_factory=lambda: np.array([0, 0, 1]))
    plane_d: float = 0.0
    
    # Which plane is dominant (XY, XZ, YZ, or custom)
    dominant_plane: str = "XY"
    
    # Path closure metrics
    closure_error: float = 0.0  # Distance from end to start
    closure_error_normalized: float = 0.0  # Relative to path length
    is_closed: bool = False  # Is this a closed shape?
    
    # Drift estimation
    estimated_drift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    drift_corrected: bool = False
    
    # Path statistics
    total_length: float = 0.0
    bounding_box: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    centroid: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    # Temporal data
    velocities: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    accelerations: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    timestamps: np.ndarray = field(default_factory=lambda: np.zeros(0))
    
    # Quality metrics
    reconstruction_confidence: float = 0.0
    signal_to_noise: float = 0.0
    stationary_periods: List[Tuple[int, int]] = field(default_factory=list)
    
    # Smoothed/filtered path for shape detection
    smoothed_positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


class TrajectoryReconstructor:
    """
    Advanced trajectory reconstruction from IMU acceleration data.
    
    Uses multiple drift correction techniques to produce a clean path
    suitable for geometric shape detection.
    """
    
    # Planarity threshold: if >90% variance in 2 axes, consider planar
    PLANARITY_THRESHOLD = 0.90
    
    # Closure threshold: if end is within 35% of path length to start, consider closed
    # RELAXED from 0.15 to 0.35 for IMU data tolerance
    CLOSURE_THRESHOLD = 0.35
    
    # Zero-velocity threshold (m/s²) - below this, assume stationary
    ZUPT_ACCEL_THRESHOLD = 0.4
    
    # Minimum stationary period for ZUPT (samples)
    ZUPT_MIN_SAMPLES = 3
    
    # Velocity damping factor
    VELOCITY_DAMPING = 0.97
    
    # Adaptive damping at boundaries
    BOUNDARY_DAMPING = 0.85
    
    def __init__(self):
        """Initialize the trajectory reconstructor."""
        pass
    
    def reconstruct(self, 
                    accel: np.ndarray, 
                    dt: float,
                    apply_zupt: bool = True,
                    apply_closure_correction: bool = True,
                    apply_planar_fitting: bool = True) -> TrajectoryResult:
        """
        Main reconstruction entry point.
        
        Args:
            accel: Gravity-removed acceleration data (Nx3), in m/s²
            dt: Time step between samples (seconds)
            apply_zupt: Apply Zero-Velocity Updates
            apply_closure_correction: Correct for path closure
            apply_planar_fitting: Fit to plane if planar
            
        Returns:
            TrajectoryResult with reconstructed path and metrics
        """
        result = TrajectoryResult()
        n = len(accel)
        
        if n < 5:
            result.reconstruction_confidence = 0.0
            return result
        
        # Store timestamps
        result.timestamps = np.arange(n) * dt
        result.accelerations = accel.copy()
        
        # Step 1: Detect stationary periods for ZUPT
        stationary = self._detect_stationary_periods(accel)
        result.stationary_periods = stationary
        
        # Step 2: Integrate acceleration to velocity with ZUPT
        velocity = self._integrate_to_velocity(accel, dt, stationary if apply_zupt else [])
        result.velocities = velocity.copy()
        
        # Step 3: Integrate velocity to position
        position = self._integrate_to_position(velocity, dt)
        
        # Step 4: Center at origin
        result.centroid = np.mean(position, axis=0)
        position = position - result.centroid
        
        # Step 5: Compute path statistics
        result.total_length = self._compute_path_length(position)
        result.bounding_box = self._compute_bounding_box(position)
        
        # Step 6: Compute closure metrics
        if n > 1:
            result.closure_error = np.linalg.norm(position[-1] - position[0])
            if result.total_length > 0.001:
                result.closure_error_normalized = result.closure_error / result.total_length
            result.is_closed = result.closure_error_normalized < self.CLOSURE_THRESHOLD
        
        # Step 7: Apply closure correction if appropriate
        if apply_closure_correction and result.is_closed:
            position = self._apply_closure_correction(position)
            result.drift_corrected = True
        
        # Step 8: Analyze planarity
        planarity, plane_normal, plane_d, dominant_plane = self._analyze_planarity(position)
        result.planarity_score = planarity
        result.plane_normal = plane_normal
        result.plane_d = plane_d
        result.dominant_plane = dominant_plane
        result.is_planar = planarity > self.PLANARITY_THRESHOLD
        
        # Step 9: Project to 2D if planar
        if apply_planar_fitting and result.is_planar:
            result.positions_2d = self._project_to_plane(position, plane_normal)
            # Also store re-projected 3D positions
            position = self._reproject_to_plane(position, plane_normal, plane_d)
        
        result.positions_3d = position
        
        # Step 10: Smooth path for shape detection
        result.smoothed_positions = self._smooth_path(position)
        
        # Step 11: Compute quality metrics
        result.signal_to_noise = self._estimate_snr(accel)
        result.reconstruction_confidence = self._compute_confidence(result)
        
        return result
    
    def _detect_stationary_periods(self, accel: np.ndarray) -> List[Tuple[int, int]]:
        """
        Detect periods of near-zero acceleration indicating no motion.
        
        These periods are used for Zero-Velocity Updates (ZUPT).
        
        ENGINEERING RATIONALE:
        During stationary periods, we know velocity should be zero.
        By resetting velocity at these points, we prevent drift accumulation.
        """
        n = len(accel)
        magnitudes = np.linalg.norm(accel, axis=1)
        
        # Find samples below threshold
        is_stationary = magnitudes < self.ZUPT_ACCEL_THRESHOLD
        
        # Find contiguous stationary periods
        periods = []
        start = None
        
        for i in range(n):
            if is_stationary[i]:
                if start is None:
                    start = i
            else:
                if start is not None:
                    if i - start >= self.ZUPT_MIN_SAMPLES:
                        periods.append((start, i - 1))
                    start = None
        
        # Handle period at end
        if start is not None and n - start >= self.ZUPT_MIN_SAMPLES:
            periods.append((start, n - 1))
        
        return periods
    
    def _integrate_to_velocity(self, 
                               accel: np.ndarray, 
                               dt: float,
                               stationary_periods: List[Tuple[int, int]]) -> np.ndarray:
        """
        Integrate acceleration to velocity with ZUPT and damping.
        
        Uses trapezoidal integration with:
        - Velocity damping to combat drift
        - Zero-Velocity Updates at stationary periods
        - Adaptive damping at motion boundaries
        """
        n = len(accel)
        velocity = np.zeros((n, 3))
        
        # Create set of stationary sample indices for fast lookup
        stationary_samples = set()
        for start, end in stationary_periods:
            for i in range(start, end + 1):
                stationary_samples.add(i)
        
        # Detect motion boundaries (transition between moving and stationary)
        boundaries = set()
        for start, end in stationary_periods:
            if start > 0:
                boundaries.add(start - 1)
            if end < n - 1:
                boundaries.add(end + 1)
        
        for i in range(1, n):
            # Trapezoidal integration
            velocity[i] = velocity[i-1] + (accel[i-1] + accel[i]) * dt / 2
            
            # Apply velocity damping
            damping = self.VELOCITY_DAMPING
            
            # Stronger damping at boundaries
            if i in boundaries:
                damping = self.BOUNDARY_DAMPING
            
            velocity[i] *= damping
            
            # Zero-Velocity Update: reset velocity during stationary periods
            if i in stationary_samples:
                # Gradual reduction instead of hard reset
                velocity[i] *= 0.5
        
        return velocity
    
    def _integrate_to_position(self, velocity: np.ndarray, dt: float) -> np.ndarray:
        """
        Integrate velocity to position using trapezoidal integration.
        """
        n = len(velocity)
        position = np.zeros((n, 3))
        
        for i in range(1, n):
            position[i] = position[i-1] + (velocity[i-1] + velocity[i]) * dt / 2
        
        return position
    
    def _compute_path_length(self, position: np.ndarray) -> float:
        """Compute total arc length of path."""
        if len(position) < 2:
            return 0.0
        
        segments = np.diff(position, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        return np.sum(lengths)
    
    def _compute_bounding_box(self, position: np.ndarray) -> Tuple[float, float, float]:
        """Compute bounding box extents."""
        if len(position) < 1:
            return (0.0, 0.0, 0.0)
        
        mins = np.min(position, axis=0)
        maxs = np.max(position, axis=0)
        return tuple(maxs - mins)
    
    def _apply_closure_correction(self, position: np.ndarray) -> np.ndarray:
        """
        Apply drift correction assuming the path should close.
        
        For closed shapes (circle, square, etc.), the end should meet
        the start. We distribute the closure error linearly along the path.
        
        MATH:
        If end point is at P_n and start is at P_0, closure error is:
            drift = P_n - P_0
        
        We subtract (i/n) * drift from each point P_i:
            P_i_corrected = P_i - (i/n) * drift
        
        This gradually corrects drift while maintaining shape integrity.
        """
        n = len(position)
        if n < 2:
            return position
        
        drift = position[-1] - position[0]
        
        # Linear distribution of correction
        correction = np.outer(np.linspace(0, 1, n), drift)
        
        return position - correction
    
    def _analyze_planarity(self, position: np.ndarray) -> Tuple[float, np.ndarray, float, str]:
        """
        Analyze if the motion is primarily planar using PCA.
        
        Returns:
            planarity: 0-1, how planar the motion is
            plane_normal: Normal vector to best-fit plane
            plane_d: Distance parameter of plane equation
            dominant_plane: Which axis plane is closest (XY, XZ, YZ)
        """
        n = len(position)
        if n < 4:
            return 0.0, np.array([0, 0, 1]), 0.0, "XY"
        
        # Center data
        centroid = np.mean(position, axis=0)
        centered = position - centroid
        
        # PCA via covariance matrix
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Sort by eigenvalue (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Planarity: ratio of variance in first 2 components
        total_var = np.sum(eigenvalues)
        if total_var < 1e-10:
            return 0.0, np.array([0, 0, 1]), 0.0, "XY"
        
        planarity = (eigenvalues[0] + eigenvalues[1]) / total_var
        
        # Normal is the eigenvector with smallest eigenvalue
        plane_normal = eigenvectors[:, 2]
        
        # Plane equation: n · (P - centroid) = 0
        # Or: n · P = n · centroid = d
        plane_d = np.dot(plane_normal, centroid)
        
        # Determine which axis plane is closest
        axis_normals = {
            "XY": np.array([0, 0, 1]),
            "XZ": np.array([0, 1, 0]),
            "YZ": np.array([1, 0, 0])
        }
        
        best_plane = "XY"
        best_alignment = 0.0
        for name, axis_normal in axis_normals.items():
            alignment = abs(np.dot(plane_normal, axis_normal))
            if alignment > best_alignment:
                best_alignment = alignment
                best_plane = name
        
        return planarity, plane_normal, plane_d, best_plane
    
    def _project_to_plane(self, position: np.ndarray, plane_normal: np.ndarray) -> np.ndarray:
        """
        Project 3D positions to 2D on the best-fit plane.
        
        Creates a local 2D coordinate system on the plane.
        """
        n = len(position)
        if n < 1:
            return np.zeros((0, 2))
        
        # Create orthonormal basis on the plane
        # u = arbitrary vector perpendicular to normal
        # v = normal × u
        
        # Find a vector not parallel to normal
        if abs(plane_normal[0]) < 0.9:
            ref = np.array([1, 0, 0])
        else:
            ref = np.array([0, 1, 0])
        
        u = np.cross(plane_normal, ref)
        u = u / np.linalg.norm(u)
        
        v = np.cross(plane_normal, u)
        v = v / np.linalg.norm(v)
        
        # Project each point onto local 2D coordinates
        centroid = np.mean(position, axis=0)
        centered = position - centroid
        
        positions_2d = np.zeros((n, 2))
        positions_2d[:, 0] = np.dot(centered, u)
        positions_2d[:, 1] = np.dot(centered, v)
        
        return positions_2d
    
    def _reproject_to_plane(self, 
                            position: np.ndarray, 
                            plane_normal: np.ndarray,
                            plane_d: float) -> np.ndarray:
        """
        Project all 3D points onto the best-fit plane.
        
        This removes out-of-plane drift for planar drawings.
        """
        n = len(position)
        if n < 1:
            return position
        
        # For each point, compute distance to plane and subtract
        # Distance = (n · P - d) / |n|
        # Since n is unit vector: distance = n · P - d
        
        projected = position.copy()
        for i in range(n):
            distance = np.dot(plane_normal, position[i]) - plane_d
            projected[i] = position[i] - distance * plane_normal
        
        return projected
    
    def _smooth_path(self, position: np.ndarray, window: int = 5) -> np.ndarray:
        """
        Apply smoothing to reduce noise for shape detection.
        
        Uses moving average to preserve overall shape while
        reducing small-scale noise.
        """
        n = len(position)
        if n < window:
            return position.copy()
        
        smoothed = np.zeros_like(position)
        for axis in range(3):
            smoothed[:, axis] = uniform_filter1d(position[:, axis], 
                                                  size=window, 
                                                  mode='nearest')
        
        return smoothed
    
    def _estimate_snr(self, accel: np.ndarray) -> float:
        """
        Estimate signal-to-noise ratio of acceleration data.
        
        Uses high-frequency content as noise estimate.
        """
        if len(accel) < 10:
            return 0.0
        
        # Compute magnitude
        magnitude = np.linalg.norm(accel, axis=1)
        
        # Signal power: variance of magnitude
        signal_power = np.var(magnitude)
        
        # Noise estimate: variance of high-pass filtered signal
        # (difference between consecutive samples)
        noise = np.diff(magnitude)
        noise_power = np.var(noise) / 2  # Divide by 2 for differencing gain
        
        if noise_power < 1e-10:
            return 10.0  # Very clean signal
        
        snr = signal_power / noise_power
        return min(10.0, snr)  # Cap at 10
    
    def _compute_confidence(self, result: TrajectoryResult) -> float:
        """
        Compute overall reconstruction confidence.
        
        Based on:
        - Signal-to-noise ratio
        - Path length (longer = more samples = better)
        - Planarity (clear 2D = more likely intentional)
        """
        factors = []
        
        # SNR factor (0-1)
        snr_factor = min(1.0, result.signal_to_noise / 5.0)
        factors.append(snr_factor)
        
        # Path length factor
        # Expect at least 0.1 units of path length for valid gesture
        length_factor = min(1.0, result.total_length / 0.2)
        factors.append(length_factor)
        
        # Bounding box factor (motion should span some space)
        max_extent = max(result.bounding_box)
        extent_factor = min(1.0, max_extent / 0.3)
        factors.append(extent_factor)
        
        # Planarity bonus (clearer intent if planar)
        if result.is_planar:
            factors.append(0.9)
        else:
            factors.append(0.6)
        
        return np.mean(factors)


def trajectory_to_dict(result: TrajectoryResult) -> dict:
    """Convert TrajectoryResult to dictionary for JSON serialization."""
    return {
        "positions_3d": result.positions_3d.tolist() if len(result.positions_3d) > 0 else [],
        "positions_2d": result.positions_2d.tolist() if len(result.positions_2d) > 0 else [],
        "is_planar": result.is_planar,
        "planarity_score": round(result.planarity_score, 4),
        "dominant_plane": result.dominant_plane,
        "closure_error": round(result.closure_error, 6),
        "closure_error_normalized": round(result.closure_error_normalized, 4),
        "is_closed": result.is_closed,
        "drift_corrected": result.drift_corrected,
        "total_length": round(result.total_length, 4),
        "bounding_box": [round(x, 4) for x in result.bounding_box],
        "reconstruction_confidence": round(result.reconstruction_confidence, 4),
        "signal_to_noise": round(result.signal_to_noise, 4),
        "stationary_periods": result.stationary_periods
    }
