"""
Motion Feature Extractor - Air-to-Art Sculptor (Hackathon Edition)

SIMPLIFIED motion processing that extracts only high-level features:
- Duration
- Approximate speed
- Direction changes
- Rough closure estimate
- Smoothness

NO trajectory reconstruction, NO complex math, NO geometry detection.
Let Gemini do the interpretation!
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class MotionFeatures:
    """Simple, high-level motion features for Gemini interpretation."""
    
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
    
    # Raw sample data (downsampled for Gemini)
    sample_summary: Optional[List[Dict]] = None   # Small subset of normalized samples


def extract_motion_features(payload: Dict[str, Any]) -> MotionFeatures:
    """
    Extract simple motion features from raw IMU data.
    
    This is LIGHT preprocessing only - no physics simulation,
    no trajectory reconstruction, no geometry.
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
    
    return features


def features_to_dict(features: MotionFeatures) -> Dict[str, Any]:
    """Convert MotionFeatures to JSON-serializable dict."""
    return {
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


def features_to_gemini_context(features: MotionFeatures) -> str:
    """
    Format motion features as context for Gemini prompt.
    Human-readable summary that Gemini can interpret.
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
    
    if features.sample_summary:
        lines.append("")
        lines.append("Sample acceleration data (normalized, gravity-removed):")
        for s in features.sample_summary[:5]:
            lines.append(f"  t={s['t']}s: ax={s['ax']}, ay={s['ay']}, az={s['az']}, magnitude={s['mag']}")
    
    return "\n".join(lines)
