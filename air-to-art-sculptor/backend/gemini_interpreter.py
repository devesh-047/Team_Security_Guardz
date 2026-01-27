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
import re
import logging
import time
from datetime import datetime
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


def extract_json(text: str) -> dict:
    """Safely extract JSON from text using regex. Handles Gemini's inconsistent output."""
    match = re.search(r'\{[\s\S]*\}', text)
    if not match:
        raise json.JSONDecodeError("No JSON object found", text, 0)
    return json.loads(match.group())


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
GEMINI_SYSTEM_PROMPT = """DO NOT use markdown.
DO NOT wrap output in ``` fences.
Return raw JSON only.
You are an AI motion interpreter for an art installation.

You receive ANALYZED motion data from an MPU6050 accelerometer, including:
- Reconstructed trajectory geometry
- Pre-computed shape confidence scores
- Corner angles and curvature analysis

YOUR TASK:
1. Review the geometric evidence and shape candidates provided
2. Use the shape scores as a starting point, but apply your reasoning
3. Resolve ambiguous cases using the full context
4. Assess the motion style (speed, energy, emotion)
5. Generate an evocative art prompt

CRITICAL RULES:
- TRUST the geometric analysis - it comes from trajectory reconstruction
- If a shape candidate has score > 0.4, it's likely correct
- If all scores are low (< 0.3), say "unknown"
- Your confidence should align with the best shape score
- Provide clear reasoning that references the geometric evidence
- Art prompts should capture both shape AND emotion

SHAPE INTERPRETATION GUIDE:
- Line: High closure ratio (open path), 1 segment, low curvature
- Circle: Low closure ratio (closed), high curvature consistency
- Square: ~4 corners with ~90° angles, closed path
- Triangle: ~3 corners with ~60° angles, closed path
- U-shape: 2 corners, partially open path
- Wave: Multiple segments, open path, alternating angles
- Spiral: Curved path, partially open, consistent curvature

OUTPUT FORMAT (strict JSON):
{
    "interpreted_shape": "square" | "circle" | "triangle" | "line" | "spiral" | "wave" | "u_shape" | "unknown",
    "shape_confidence": 0.0 to 1.0,
    "motion_style": {
        "speed": "slow" | "medium" | "fast",
        "energy": "low" | "medium" | "high",
        "emotion": "calm" | "focused" | "assertive" | "playful" | "chaotic" | "hesitant"
    },
    "reasoning": "Explain your interpretation referencing the geometric evidence",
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
                self.model = genai.GenerativeModel('gemini-2.5-flash')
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
    
    def generate_with_backoff(self, prompts, retries=3):
        last_text = ""

        for attempt in range(retries):
            chunks = []

            try:
                stream = self.model.generate_content(
                    prompts,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.2,
                        max_output_tokens=8000,
                    ),
                    stream=True,  # 🚨 THIS IS THE FIX
                )

                for chunk in stream:
                    if chunk.text:
                        chunks.append(chunk.text)

                text = "".join(chunks).strip()
                last_text = text

                if "{" in text and "}" in text:
                    return text

                sleep_time = 0.8 * (2 ** attempt)
                logger.warning(
                    f"Incomplete Gemini stream (attempt {attempt+1}/{retries}), "
                    f"sleeping {sleep_time:.1f}s"
                )
                time.sleep(sleep_time)

            except Exception as e:
                sleep_time = 0.8 * (2 ** attempt)
                logger.warning(f"Gemini stream error (attempt {attempt+1}): {e}")
                time.sleep(sleep_time)

        return last_text

    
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
            
            # Call Gemini WITH BACKOFF RETRY
            raw_text = self.generate_with_backoff([GEMINI_SYSTEM_PROMPT, user_prompt])
            result.raw_response = raw_text
            
            # DEBUG: Print raw Gemini output
            print("\n" + "="*60)
            print("DEBUG: RAW GEMINI RESPONSE")
            print("="*60)
            print(f"Length: {len(raw_text)} chars")
            print(f"Content: {repr(raw_text[:500] if len(raw_text) > 500 else raw_text)}")
            print("="*60 + "\n")
            
            # Guard against empty responses (quota throttling)
            if not raw_text or len(raw_text) < 10:
                raise json.JSONDecodeError("Empty Gemini response", raw_text, 0)
            
            # Extract JSON safely using regex (handles malformed output)
            parsed = extract_json(raw_text)
            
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
            
            # Print JSON interpretation to terminal
            print("\n" + "="*60)
            print("✅ GEMINI INTERPRETATION RESULT")
            print("="*60)
            output_json = {
                "interpreted_shape": result.interpreted_shape,
                "shape_confidence": result.shape_confidence,
                "motion_style": {
                    "speed": result.speed,
                    "energy": result.energy,
                    "emotion": result.emotion
                },
                "reasoning": result.reasoning,
                "art_prompt": result.art_prompt,
                "is_confident": result.is_confident,
                "is_abstract": result.is_abstract
            }
            print(json.dumps(output_json, indent=2))
            print("="*60 + "\n")
            
            return result
            
        except json.JSONDecodeError as e:
            logger.error("Failed to parse Gemini JSON")
            logger.error(f"Error: {e}")
            logger.error("---- RAW GEMINI OUTPUT START ----")
            logger.error(result.raw_response)
            logger.error("---- RAW GEMINI OUTPUT END ----")
            return self._fallback_interpretation(features)
            
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return self._fallback_interpretation(features)
    
    def _fallback_interpretation(self, features: MotionFeatures) -> GeminiInterpretation:
        """
        Fallback interpretation when Gemini is unavailable.
        Produces abstract art based on motion characteristics.
        """
        print("\n⚠️ FALLBACK MODE ACTIVATED (Gemini unavailable or malformed JSON)\n")
        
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
    
    def _save_to_json(self, interp: GeminiInterpretation, output_dir: str = "output") -> str:
        """
        Save the Gemini interpretation to a JSON file.
        
        Args:
            interp: The GeminiInterpretation to save
            output_dir: Directory to save JSON files (default: 'output')
            
        Returns:
            Path to the saved JSON file
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"interpretation_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)
        
        # Convert interpretation to dict
        output_data = {
            "timestamp": datetime.now().isoformat(),
            "interpretation": {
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
            },
            "raw_response": interp.raw_response
        }
        
        # Write to JSON file
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Interpretation saved to: {filepath}")
        return filepath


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