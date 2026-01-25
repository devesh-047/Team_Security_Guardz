"""
Arbitration Module - Air-to-Art Sculptor

This module implements the intelligent decision layer that chooses between:
1. Reconstructed shape output (clear shape detected with high confidence)
2. Partial shape description (partial match, ask LLM to describe attempt)
3. Abstract art pipeline (no recognizable shape, use existing semantic system)
4. Minimal output (no motion detected)

ENGINEERING PHILOSOPHY:
- NEVER GUESS: If uncertain, use abstract mode
- TRANSPARENT: Every decision is logged and explainable
- PRESERVE EXISTING: Abstract art pipeline is never weakened
- LLM RULES: LLMs describe emotions/intent, NEVER classify shapes

DECISION MATRIX:
┌─────────────────────────────────────┬─────────────────────────────────────┐
│ Condition                           │ Output Mode                         │
├─────────────────────────────────────┼─────────────────────────────────────┤
│ Clear shape + high confidence       │ Draw reconstructed shape            │
│ Partial shape (0.4 < conf < 0.65)   │ Ask LLM to describe attempted shape │
│ No recognizable shape               │ Use existing abstract art pipeline  │
│ No motion                           │ Minimal / blank canvas              │
└─────────────────────────────────────┴─────────────────────────────────────┘
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from enum import Enum

from shape_detector import ShapeDetectionResult, ShapeCandidate


class OutputMode(Enum):
    """The determined output mode from arbitration."""
    SHAPE_DETECTED = "shape_detected"       # Clear shape, high confidence
    PARTIAL_SHAPE = "partial_shape"         # Attempted shape, partial match
    ABSTRACT_ART = "abstract_art"           # No shape, use semantic pipeline
    NO_MOTION = "no_motion"                 # Insufficient motion detected


@dataclass
class ArbitrationResult:
    """
    Complete result of the arbitration decision.
    
    Contains:
    - The chosen output mode
    - Shape data (if detected)
    - Guidance for LLM (what it should/shouldn't do)
    - Explanation of the decision
    """
    # Primary decision
    mode: OutputMode = OutputMode.ABSTRACT_ART
    
    # Shape information (populated if mode is SHAPE_DETECTED or PARTIAL_SHAPE)
    detected_shape: Optional[str] = None
    shape_confidence: float = 0.0
    shape_parameters: Dict[str, Any] = field(default_factory=dict)
    shape_errors: Dict[str, float] = field(default_factory=dict)
    
    # For PARTIAL_SHAPE mode: what shape was attempted?
    attempted_shape: Optional[str] = None
    partial_match_info: str = ""
    
    # Guidance for downstream components
    llm_guidance: str = ""              # What LLM should do
    llm_restrictions: str = ""          # What LLM must NOT do
    
    # Decision explanation (for debugging and UI)
    decision_reasoning: str = ""
    confidence_factors: Dict[str, float] = field(default_factory=dict)
    
    # Path data for rendering
    reconstructed_path_2d: Optional[np.ndarray] = None
    reconstructed_path_3d: Optional[np.ndarray] = None
    is_planar: bool = False
    
    # Original motion descriptors reference
    motion_confidence: float = 0.0
    
    # Should we render the reconstructed path?
    render_path: bool = False


class Arbitrator:
    """
    Intelligent decision layer for output mode selection.
    
    Analyzes shape detection results and motion descriptors to
    determine the appropriate output mode.
    """
    
    # === THRESHOLDS ===
    
    # High confidence: clear shape detected, render it
    HIGH_CONFIDENCE_THRESHOLD = 0.65
    
    # Line-specific: requires HIGHER confidence to prevent line dominating
    LINE_CONFIDENCE_THRESHOLD = 0.75
    
    # Partial confidence: shape attempted but unclear
    PARTIAL_CONFIDENCE_THRESHOLD = 0.40
    
    # Below this motion confidence = no motion
    NO_MOTION_THRESHOLD = 0.15
    
    # Minimum path length for valid motion
    MIN_PATH_LENGTH = 0.05
    
    def __init__(self):
        """Initialize the arbitrator."""
        pass
    
    def arbitrate(self,
                  shape_result: ShapeDetectionResult,
                  motion_confidence: float,
                  path_length: float,
                  positions_2d: Optional[np.ndarray] = None,
                  positions_3d: Optional[np.ndarray] = None,
                  is_planar: bool = False) -> ArbitrationResult:
        """
        Main arbitration entry point.
        
        Args:
            shape_result: Result from ShapeDetector
            motion_confidence: Overall motion confidence from MotionProcessor
            path_length: Total path arc length
            positions_2d: 2D projected path (if planar)
            positions_3d: 3D path
            is_planar: Whether motion is primarily planar
            
        Returns:
            ArbitrationResult with decision and guidance
        """
        result = ArbitrationResult()
        result.motion_confidence = motion_confidence
        result.is_planar = is_planar
        
        # Store paths
        if positions_2d is not None and len(positions_2d) > 0:
            result.reconstructed_path_2d = positions_2d
        if positions_3d is not None and len(positions_3d) > 0:
            result.reconstructed_path_3d = positions_3d
        
        # Build confidence factors for transparency
        result.confidence_factors = {
            "motion_confidence": motion_confidence,
            "path_length": path_length,
            "shape_detected": shape_result.detected,
            "shape_confidence": shape_result.shape.confidence if shape_result.shape else 0,
            "is_planar": is_planar
        }
        
        # === DECISION TREE ===
        
        # Case 1: No motion detected - HIGHEST PRIORITY, overrides everything
        if motion_confidence < self.NO_MOTION_THRESHOLD or path_length < self.MIN_PATH_LENGTH:
            result.mode = OutputMode.NO_MOTION
            result.render_path = False  # CRITICAL: Never render for no motion
            result.decision_reasoning = self._build_no_motion_reasoning(
                motion_confidence, path_length
            )
            result.llm_guidance = (
                "The user made minimal or no motion. Generate a calm, minimal artistic "
                "response that acknowledges the stillness. This could be meditative, "
                "contemplative, or represent potential energy."
            )
            result.llm_restrictions = (
                "DO NOT describe shapes or gestures. "
                "DO NOT suggest the user drew something specific. "
                "Focus on the quality of stillness or minimal presence."
            )
            return result
        
        # Case 2: Clear shape detected
        if shape_result.detected and shape_result.shape:
            shape_conf = shape_result.shape.confidence
            shape_type = shape_result.shape.shape_type
            
            # Apply STRICTER threshold for line detection
            required_threshold = self.HIGH_CONFIDENCE_THRESHOLD
            if shape_type == "line":
                required_threshold = self.LINE_CONFIDENCE_THRESHOLD
            
            if shape_conf >= required_threshold:
                result.mode = OutputMode.SHAPE_DETECTED
                result.detected_shape = shape_type
                result.shape_confidence = shape_conf
                result.shape_parameters = shape_result.shape.parameters
                result.shape_errors = shape_result.shape.errors
                result.render_path = True
                
                result.decision_reasoning = self._build_shape_detected_reasoning(
                    shape_result.shape
                )
                result.llm_guidance = (
                    f"A clear {shape_type} was detected in the motion "
                    f"with {shape_conf:.0%} confidence. "
                    f"You may describe the emotional quality or artistic interpretation "
                    f"of drawing this shape, but DO NOT classify or name the shape yourself. "
                    f"The shape detection is handled by geometric algorithms."
                )
                result.llm_restrictions = (
                    "DO NOT classify or name the shape - this is already detected. "
                    "DO NOT guess at what shape was drawn. "
                    "You MAY describe emotions, artistic intent, or stylistic qualities. "
                    "You MAY suggest artistic embellishments for the detected shape."
                )
                return result
            
            # Line didn't meet higher threshold - check if another shape qualifies
            if shape_type == "line" and shape_conf < self.LINE_CONFIDENCE_THRESHOLD:
                # Check for other candidates that might qualify
                other_candidates = [c for c in shape_result.candidates 
                                    if c.shape_type != "line" and c.confidence >= self.HIGH_CONFIDENCE_THRESHOLD]
                if other_candidates:
                    best_other = max(other_candidates, key=lambda c: c.confidence)
                    result.mode = OutputMode.SHAPE_DETECTED
                    result.detected_shape = best_other.shape_type
                    result.shape_confidence = best_other.confidence
                    result.shape_parameters = best_other.parameters
                    result.shape_errors = best_other.errors
                    result.render_path = True
                    result.decision_reasoning = self._build_shape_detected_reasoning(best_other)
                    result.llm_guidance = (
                        f"A clear {best_other.shape_type} was detected with "
                        f"{best_other.confidence:.0%} confidence."
                    )
                    result.llm_restrictions = "DO NOT classify or name the shape."
                    return result
        
        # Case 3: Partial shape match
        if shape_result.candidates:
            best_candidate = max(shape_result.candidates, key=lambda c: c.confidence)
            if best_candidate.confidence >= self.PARTIAL_CONFIDENCE_THRESHOLD:
                result.mode = OutputMode.PARTIAL_SHAPE
                result.attempted_shape = best_candidate.shape_type
                result.shape_confidence = best_candidate.confidence
                result.shape_errors = best_candidate.errors
                result.partial_match_info = best_candidate.reasoning
                result.render_path = True  # Still show what was drawn
                
                result.decision_reasoning = self._build_partial_shape_reasoning(
                    best_candidate, shape_result
                )
                result.llm_guidance = (
                    f"The motion may have been an attempt at a {best_candidate.shape_type}, "
                    f"but the match was uncertain ({best_candidate.confidence:.0%} confidence). "
                    f"Issues: {best_candidate.reasoning}. "
                    f"You may describe what the user might have been trying to draw, "
                    f"and why it wasn't recognized as a clear shape. "
                    f"Be encouraging and suggest the artistic value of the imperfect gesture."
                )
                result.llm_restrictions = (
                    "DO NOT definitively state what shape was drawn. "
                    "Use tentative language like 'appears to be attempting' or 'suggests'. "
                    "DO NOT make up shapes that weren't in the candidates. "
                    "You MAY explain why the shape detection was uncertain."
                )
                return result
        
        # Case 4: Abstract art mode (default)
        result.mode = OutputMode.ABSTRACT_ART
        result.decision_reasoning = self._build_abstract_reasoning(
            shape_result, motion_confidence
        )
        result.llm_guidance = (
            "No recognizable geometric shape was detected. This is the ABSTRACT ART mode. "
            "Generate a rich, evocative interpretation of the motion based on its "
            "semantic qualities: smoothness, energy, rhythm, directionality, etc. "
            "Embrace the ambiguity and create something beautiful from it."
        )
        result.llm_restrictions = (
            "DO NOT guess at or suggest shapes. "
            "DO NOT say 'this looks like a circle' or similar. "
            "Focus on motion qualities: flow, energy, emotion, rhythm. "
            "This is abstract interpretation, not shape recognition."
        )
        result.render_path = is_planar  # Optionally show abstract path
        
        return result
    
    def _build_no_motion_reasoning(self, 
                                   motion_confidence: float,
                                   path_length: float) -> str:
        """Build reasoning for no-motion decision."""
        parts = []
        
        if motion_confidence < self.NO_MOTION_THRESHOLD:
            parts.append(f"Motion confidence ({motion_confidence:.2f}) below threshold ({self.NO_MOTION_THRESHOLD})")
        
        if path_length < self.MIN_PATH_LENGTH:
            parts.append(f"Path length ({path_length:.3f}) below minimum ({self.MIN_PATH_LENGTH})")
        
        parts.append("Decision: NO_MOTION mode - generate minimal/contemplative output")
        
        return " | ".join(parts)
    
    def _build_shape_detected_reasoning(self, shape: ShapeCandidate) -> str:
        """Build reasoning for shape-detected decision."""
        parts = [
            f"Shape: {shape.shape_type}",
            f"Confidence: {shape.confidence:.2%}",
            f"Above threshold: {self.HIGH_CONFIDENCE_THRESHOLD:.0%}"
        ]
        
        # Add key error metrics
        if shape.errors:
            error_summary = ", ".join([f"{k}: {v:.3f}" for k, v in list(shape.errors.items())[:3]])
            parts.append(f"Errors: {error_summary}")
        
        parts.append("Decision: SHAPE_DETECTED mode - render reconstructed shape")
        
        return " | ".join(parts)
    
    def _build_partial_shape_reasoning(self,
                                        candidate: ShapeCandidate,
                                        result: ShapeDetectionResult) -> str:
        """Build reasoning for partial-shape decision."""
        parts = [
            f"Best candidate: {candidate.shape_type} at {candidate.confidence:.2%}",
            f"Below high threshold ({self.HIGH_CONFIDENCE_THRESHOLD:.0%})",
            f"Above partial threshold ({self.PARTIAL_CONFIDENCE_THRESHOLD:.0%})"
        ]
        
        # Why wasn't it a clear match?
        if result.failure_reason:
            parts.append(f"Issues: {result.failure_reason[:100]}")
        
        parts.append("Decision: PARTIAL_SHAPE mode - describe attempted shape")
        
        return " | ".join(parts)
    
    def _build_abstract_reasoning(self,
                                  result: ShapeDetectionResult,
                                  motion_confidence: float) -> str:
        """Build reasoning for abstract-art decision."""
        parts = [
            f"Motion confidence: {motion_confidence:.2%}"
        ]
        
        if result.candidates:
            best = max(result.candidates, key=lambda c: c.confidence)
            parts.append(f"Best shape candidate: {best.shape_type} at {best.confidence:.2%}")
            parts.append(f"Below partial threshold ({self.PARTIAL_CONFIDENCE_THRESHOLD:.0%})")
        else:
            parts.append("No viable shape candidates identified")
        
        if result.failure_reason:
            parts.append(f"Reason: {result.failure_reason[:80]}")
        
        parts.append("Decision: ABSTRACT_ART mode - use semantic motion interpretation")
        
        return " | ".join(parts)
    
    def format_shape_for_display(self, result: ArbitrationResult) -> Dict[str, Any]:
        """
        Format shape data for frontend display.
        
        Returns a clean dictionary suitable for rendering.
        """
        output = {
            "mode": result.mode.value,
            "motion_confidence": round(result.motion_confidence, 3),
            "decision_reasoning": result.decision_reasoning
        }
        
        if result.mode == OutputMode.SHAPE_DETECTED:
            output["shape"] = {
                "type": result.detected_shape,
                "confidence": round(result.shape_confidence, 3),
                "parameters": result.shape_parameters,
                "errors": result.shape_errors
            }
            output["render_path"] = True
            
        elif result.mode == OutputMode.PARTIAL_SHAPE:
            output["attempted_shape"] = {
                "type": result.attempted_shape,
                "confidence": round(result.shape_confidence, 3),
                "issues": result.partial_match_info
            }
            output["render_path"] = True
            
        elif result.mode == OutputMode.ABSTRACT_ART:
            output["render_path"] = result.is_planar
            
        else:  # NO_MOTION
            output["render_path"] = False
        
        # Include path data if available
        if result.render_path:
            if result.reconstructed_path_2d is not None:
                output["path_2d"] = result.reconstructed_path_2d.tolist()
            if result.reconstructed_path_3d is not None:
                output["path_3d"] = result.reconstructed_path_3d.tolist()
        
        return output


def arbitration_to_dict(result: ArbitrationResult) -> dict:
    """Convert ArbitrationResult to dictionary for JSON serialization."""
    output = {
        "mode": result.mode.value,
        "motion_confidence": round(result.motion_confidence, 4),
        "is_planar": result.is_planar,
        "render_path": result.render_path,
        "decision_reasoning": result.decision_reasoning,
        "confidence_factors": {
            k: round(v, 4) if isinstance(v, float) else v 
            for k, v in result.confidence_factors.items()
        },
        "llm_guidance": result.llm_guidance,
        "llm_restrictions": result.llm_restrictions
    }
    
    if result.detected_shape:
        output["detected_shape"] = result.detected_shape
        output["shape_confidence"] = round(result.shape_confidence, 4)
        output["shape_parameters"] = result.shape_parameters
        output["shape_errors"] = result.shape_errors
    
    if result.attempted_shape:
        output["attempted_shape"] = result.attempted_shape
        output["partial_match_info"] = result.partial_match_info
    
    # Don't include large path arrays in this dict
    # They're handled separately
    
    return output
