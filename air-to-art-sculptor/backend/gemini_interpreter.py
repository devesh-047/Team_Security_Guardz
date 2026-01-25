"""
Gemini Motion Interpreter - Air-to-Art Sculptor (Hackathon Edition)

Uses Google Gemini API to interpret motion data and generate art prompts.

This is the CORE of the hackathon demo:
- Gemini receives motion features
- Gemini interprets intent and guesses shape (if confident)
- Gemini provides reasoning
- Output is structured JSON for downstream processing

NO deterministic shape detection - Gemini does ALL interpretation!
"""

import os
import json
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional

# Google Generative AI SDK
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None

from motion_features import MotionFeatures, features_to_gemini_context

logger = logging.getLogger(__name__)


@dataclass
class GeminiInterpretation:
    """Structured output from Gemini interpretation."""
    
    # Shape detection
    interpreted_shape: str = "unknown"      # square, circle, line, triangle, unknown
    shape_confidence: float = 0.0           # 0.0 - 1.0
    
    # Motion style
    speed: str = "medium"                   # slow, medium, fast
    energy: str = "medium"                  # low, medium, high
    emotion: str = "neutral"                # calm, assertive, chaotic, playful, etc.
    
    # Reasoning
    reasoning: str = ""                     # Why Gemini interpreted this way
    
    # Art generation
    art_prompt: str = ""                    # Prompt for image generation
    
    # Meta
    is_confident: bool = False              # Did Gemini confidently detect a shape?
    is_abstract: bool = True                # Should we render as abstract art?
    raw_response: str = ""                  # Raw JSON from Gemini


# Gemini system prompt for motion interpretation
GEMINI_SYSTEM_PROMPT = """You are an AI motion interpreter for an art installation.

You receive sensor data from an MPU6050 accelerometer attached to a user's hand.
The user draws shapes or gestures in the air, and you must interpret their intent.

YOUR TASK:
1. Analyze the motion features provided
2. Determine if the user drew a recognizable shape (circle, square, triangle, line, etc.)
3. Assess the motion style (speed, energy, emotion)
4. Generate an art prompt that captures the essence of the motion

CRITICAL RULES:
- DO NOT guess shapes if uncertain. Say "unknown" instead.
- Confidence must be honest (0.0 to 1.0)
- If confidence < 0.6, set interpreted_shape to "unknown"
- Provide clear reasoning for your interpretation
- Art prompts should be evocative and suitable for image generation

SHAPE DETECTION HINTS:
- Circle: smooth motion, high closure (ratio near 0), consistent direction changes
- Square: 4 clear direction changes, planar motion, moderate closure
- Triangle: 3 clear direction changes, planar motion
- Line: very open closure (ratio near 1), minimal direction changes, linear path
- Unknown: unclear patterns, noisy data, or low confidence

OUTPUT FORMAT (strict JSON):
{
    "interpreted_shape": "square" | "circle" | "triangle" | "line" | "spiral" | "wave" | "unknown",
    "shape_confidence": 0.0 to 1.0,
    "motion_style": {
        "speed": "slow" | "medium" | "fast",
        "energy": "low" | "medium" | "high",
        "emotion": "calm" | "focused" | "assertive" | "playful" | "chaotic" | "hesitant"
    },
    "reasoning": "Explain your interpretation in 1-2 sentences",
    "art_prompt": "A detailed, evocative prompt for generating artwork that captures this motion"
}

IMPORTANT: Output ONLY valid JSON, no markdown, no extra text."""


GEMINI_USER_PROMPT_TEMPLATE = """Analyze this motion data from a hand-held IMU sensor:

{motion_context}

Based on this data, interpret what shape or gesture the user was attempting to draw.
Remember: Only claim a shape if you're confident (>0.6). Otherwise, say "unknown".

Output your interpretation as JSON."""


class GeminiInterpreter:
    """
    Interprets motion using Google Gemini API.
    
    This replaces ALL deterministic shape detection.
    Gemini is the single source of truth for interpretation.
    """
    
    # Confidence threshold for "confident" detection
    CONFIDENCE_THRESHOLD = 0.6
    
    def __init__(self):
        self.api_key = os.environ.get('GEMINI_API_KEY', '')
        self.model = None
        self._initialized = False
        
        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel('gemini-3-flash-preview')
                self._initialized = True
                logger.info("✓ Gemini API initialized successfully")
            except Exception as e:
                logger.error(f"✗ Failed to initialize Gemini: {e}")
        elif not GEMINI_AVAILABLE:
            logger.warning("⚠ google-generativeai package not installed")
        else:
            logger.warning("⚠ GEMINI_API_KEY not set in environment")
    
    @property
    def is_available(self) -> bool:
        """Check if Gemini API is available."""
        return self._initialized and self.model is not None
    
    def interpret(self, features: MotionFeatures) -> GeminiInterpretation:
        """
        Interpret motion features using Gemini.
        
        Returns structured interpretation with shape, style, and art prompt.
        Falls back to abstract interpretation if Gemini unavailable.
        """
        result = GeminiInterpretation()
        
        # Handle stationary motion
        if features.is_stationary:
            result.interpreted_shape = "unknown"
            result.shape_confidence = 0.0
            result.reasoning = "Minimal motion detected. The device was mostly stationary."
            result.emotion = "calm"
            result.energy = "low"
            result.is_abstract = True
            result.art_prompt = self._generate_abstract_prompt(features, "stillness")
            return result
        
        # If Gemini not available, use fallback
        if not self.is_available:
            return self._fallback_interpretation(features)
        
        try:
            # Build prompt with motion context
            motion_context = features_to_gemini_context(features)
            user_prompt = GEMINI_USER_PROMPT_TEMPLATE.format(motion_context=motion_context)
            
            # Call Gemini
            response = self.model.generate_content(
                [GEMINI_SYSTEM_PROMPT, user_prompt],
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,  # Lower temperature for more consistent output
                    max_output_tokens=500,
                )
            )
            
            # Parse response
            raw_text = response.text.strip()
            result.raw_response = raw_text
            
            # Clean up response (remove markdown if present)
            if raw_text.startswith('```'):
                raw_text = raw_text.split('```')[1]
                if raw_text.startswith('json'):
                    raw_text = raw_text[4:]
            raw_text = raw_text.strip()
            
            # Parse JSON
            parsed = json.loads(raw_text)
            
            # Extract fields
            result.interpreted_shape = parsed.get('interpreted_shape', 'unknown').lower()
            result.shape_confidence = float(parsed.get('shape_confidence', 0.0))
            
            motion_style = parsed.get('motion_style', {})
            result.speed = motion_style.get('speed', 'medium')
            result.energy = motion_style.get('energy', 'medium')
            result.emotion = motion_style.get('emotion', 'neutral')
            
            result.reasoning = parsed.get('reasoning', '')
            result.art_prompt = parsed.get('art_prompt', '')
            
            # Determine confidence
            result.is_confident = (
                result.shape_confidence >= self.CONFIDENCE_THRESHOLD and
                result.interpreted_shape != 'unknown'
            )
            result.is_abstract = not result.is_confident
            
            # If low confidence but has art prompt, ensure it's abstract-styled
            if result.is_abstract and result.art_prompt:
                if 'abstract' not in result.art_prompt.lower():
                    result.art_prompt = f"Abstract art: {result.art_prompt}"
            
            logger.info(f"Gemini interpretation: {result.interpreted_shape} "
                       f"(confidence: {result.shape_confidence:.2f}, "
                       f"emotion: {result.emotion})")
            
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Gemini JSON: {e}")
            logger.debug(f"Raw response: {result.raw_response}")
            return self._fallback_interpretation(features)
            
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return self._fallback_interpretation(features)
    
    def _fallback_interpretation(self, features: MotionFeatures) -> GeminiInterpretation:
        """
        Fallback interpretation when Gemini is unavailable.
        Produces abstract art based on motion characteristics.
        """
        result = GeminiInterpretation()
        result.interpreted_shape = "unknown"
        result.shape_confidence = 0.0
        result.is_confident = False
        result.is_abstract = True
        
        # Derive style from features
        result.speed = features.energy_level
        result.energy = features.energy_level
        
        if features.smoothness > 0.7:
            result.emotion = "calm"
        elif features.direction_changes > 10:
            result.emotion = "chaotic"
        else:
            result.emotion = "focused"
        
        result.reasoning = (
            f"Gemini API unavailable. Fallback interpretation based on "
            f"motion features: {features.energy_level} energy, "
            f"{features.direction_changes} direction changes, "
            f"{features.smoothness:.1f} smoothness."
        )
        
        result.art_prompt = self._generate_abstract_prompt(features, result.emotion)
        
        return result
    
    def _generate_abstract_prompt(self, features: MotionFeatures, mood: str) -> str:
        """Generate an abstract art prompt from motion features."""
        
        # Base style
        styles = {
            "calm": "serene, flowing, ethereal",
            "focused": "precise, geometric, balanced",
            "assertive": "bold, dynamic, powerful",
            "playful": "whimsical, colorful, spontaneous",
            "chaotic": "explosive, fragmented, intense",
            "hesitant": "delicate, uncertain, emerging",
            "stillness": "minimal, meditative, quiet",
            "neutral": "abstract, expressive, artistic"
        }
        
        style_words = styles.get(mood, styles["neutral"])
        
        # Energy influences
        energy_styles = {
            "low": "subtle gradients, soft edges, muted tones",
            "medium": "balanced composition, flowing forms, harmonious colors",
            "high": "vibrant colors, dynamic motion blur, high contrast"
        }
        energy_style = energy_styles.get(features.energy_level, energy_styles["medium"])
        
        # Build prompt
        prompt_parts = [
            f"Abstract digital art, {style_words}",
            energy_style,
            "artistic interpretation of human movement",
            "no text, no watermarks, gallery quality"
        ]
        
        if features.is_planar:
            prompt_parts.append("flowing 2D forms")
        else:
            prompt_parts.append("dynamic 3D depth")
        
        if features.smoothness > 0.7:
            prompt_parts.append("smooth curved lines")
        elif features.smoothness < 0.3:
            prompt_parts.append("angular geometric fragments")
        
        return ", ".join(prompt_parts)


def interpretation_to_dict(interp: GeminiInterpretation) -> Dict[str, Any]:
    """Convert GeminiInterpretation to JSON-serializable dict."""
    return {
        "interpreted_shape": interp.interpreted_shape,
        "shape_confidence": interp.shape_confidence,
        "motion_style": {
            "speed": interp.speed,
            "energy": interp.energy,
            "emotion": interp.emotion
        },
        "reasoning": interp.reasoning,
        "art_prompt": interp.art_prompt,
        "is_confident": interp.is_confident,
        "is_abstract": interp.is_abstract
    }
