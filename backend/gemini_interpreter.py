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

from motion_processor import MotionFeatures, features_to_dict as features_to_gemini_context


logger = logging.getLogger(__name__)


def _to_serializable(val):
    """Convert numpy/bool types to native Python types for JSON serialization."""
    try:
        import numpy as np
    except Exception:
        np = None

    if np is not None:
        if isinstance(val, np.integer):
            return int(val)
        if isinstance(val, np.floating):
            return float(val)
        if isinstance(val, np.ndarray):
            return val.tolist()
        if isinstance(val, np.bool_):
            return bool(val)
    if isinstance(val, dict):
        return {k: _to_serializable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_serializable(v) for v in val]
    return val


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
    interpreted_shape: str = "unknown"      # polygon, circle, line, wave, unknown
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
GEMINI_SYSTEM_PROMPT = """Return raw JSON only. No markdown.

You are an AI art director for an interactive motion-to-art installation.

You receive:
- Motion descriptors (energy, smoothness, direction changes, planarity)
- Shape candidates with confidence scores (from deterministic geometric analysis)

YOUR TASK:

1. **INTERPRET THE MOTION FREELY:**
   - If shape_candidates are provided AND the top score is >= 0.5, you SHOULD use that shape
   - However, if no candidates have score >= 0.5, feel free to interpret the motion on your own
   - Use motion descriptors (smoothness, energy, direction changes) to infer what the user intended
   - "polygon" means square/rectangle

2. **Shape decision guidelines:**
   - Top candidate score >= 0.7 → Strong geometric detection, use that shape with confidence >= 0.8
   - Top candidate score >= 0.5 → Moderate geometric detection, use that shape with confidence >= 0.6
   - Top candidate score < 0.5 → Low geometric confidence, interpret freely based on motion style
   - No candidates or all "unknown" → Fully creative interpretation based on motion characteristics

3. Create vivid artistic metaphors and image generation prompts matching your interpretation.

OUTPUT JSON FORMAT:

{
    "interpreted_shape": "circle|polygon|line|wave|spiral|unknown",
    "shape_confidence": 0.0,
    "concepts": [
        {
            "title": "short metaphor name",
            "rationale": "why this metaphor matches the motion AND the detected shape",
            "image_prompt": "full prompt for image model including style, colors, textures, composition"
        }
    ],
    "motion_style": {
        "speed": "slow|medium|fast",
        "energy": "low|medium|high",
        "emotion": "..."
    }
}
"""



GEMINI_USER_PROMPT_TEMPLATE = """Analyze this motion data from a hand-held IMU sensor:

{motion_context}

{shape_hint}

Based on this data, interpret what shape or gesture the user was attempting to draw.
- If shape_candidates show a confident detection (score >= 0.5), strongly consider using that shape
- If no candidates are confident, interpret freely based on motion characteristics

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
            result.reasoning = "Minimal motion detected - creating abstract interpretation."
            result.art_prompt = "abstract minimalist art, subtle textures, muted colors, contemplative"

            result.energy = "low"
            result.emotion = "calm"
            result.speed = "slow"

            # We no longer rely on Gemini for shape classification
            result.interpreted_shape = "abstract"
            result.shape_confidence = 0.0
            result.is_confident = False
            result.is_abstract = True
            return result
        
        # If Gemini not available, use fallback
        if not self.is_available:
            return self._fallback_interpretation(features)
        
        try:
            # Build prompt with motion context
            motion_context = features_to_gemini_context(features)
            motion_context_text = (
                json.dumps(_to_serializable(motion_context), indent=2)
                if isinstance(motion_context, dict)
                else str(motion_context)
            )
            
            # DEBUG: Check shape_candidates early
            print(f"\n[DEBUG EARLY] motion_context type: {type(motion_context)}", file=__import__('sys').stderr)
            if isinstance(motion_context, dict):
                print(f"[DEBUG EARLY] motion_context keys: {motion_context.keys()}", file=__import__('sys').stderr)
                if 'shape_candidates' in motion_context:
                    cands = motion_context['shape_candidates']
                    print(f"[DEBUG EARLY] shape_candidates: {cands}", file=__import__('sys').stderr)
                else:
                    print(f"[DEBUG EARLY] NO shape_candidates key!", file=__import__('sys').stderr)
            
            # Add explicit shape hint if candidates exist
            shape_hint = ""
            if isinstance(motion_context, dict) and motion_context.get('shape_candidates'):
                candidates = motion_context['shape_candidates']
                if candidates and len(candidates) > 0:
                    top_shape = candidates[0]['shape']
                    top_score = candidates[0]['score']
                    # Map polygon to square for Gemini
                    display_shape = 'square' if top_shape == 'polygon' else top_shape
                    shape_hint = f"\n**GEOMETRIC ANALYSIS DETECTED: {display_shape.upper()} with score {top_score:.3f}**\nYou MUST use '{display_shape}' as interpreted_shape if this score >= 0.5."
            
            user_prompt = GEMINI_USER_PROMPT_TEMPLATE.format(
                motion_context=motion_context_text,
                shape_hint=shape_hint
            )
            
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
            
            # Extract fields from Gemini
            gemini_shape = parsed.get('interpreted_shape', 'unknown').lower()
            gemini_confidence = float(parsed.get('shape_confidence', 0.0))
            
            # Map polygon → square (Gemini may say "square" when we passed "polygon")
            if gemini_shape == 'polygon':
                gemini_shape = 'polygon'
            
            # Set initial result from Gemini
            result.interpreted_shape = gemini_shape
            result.shape_confidence = gemini_confidence
            
            # DEBUG: Show what Gemini returned
            print(f"\n[DEBUG OVERRIDE] Gemini returned: shape='{gemini_shape}', confidence={gemini_confidence:.2f}", file=__import__('sys').stderr)
            
            # CRITICAL OVERRIDE LOGIC:
            # If geometric detection found a high-confidence shape (>= 0.5),
            # ALWAYS use it, regardless of what Gemini said
            override_applied = False
            if isinstance(motion_context, dict) and motion_context.get('shape_candidates'):
                candidates = motion_context['shape_candidates']
                print(f"[DEBUG OVERRIDE] Found {len(candidates)} shape candidates", file=__import__('sys').stderr)
                
                if candidates and len(candidates) > 0:
                    top_shape = candidates[0]['shape']
                    top_score = candidates[0]['score']
                    print(f"[DEBUG OVERRIDE] Top geometric match: {top_shape} (score={top_score:.3f})", file=__import__('sys').stderr)
                    
                    # If geometric confidence is >= 0.5, it's DEFINITIVE
                    if top_score >= 0.5:
                        result.interpreted_shape = top_shape
                        result.shape_confidence = max(gemini_confidence, 0.75)  # Boost confidence
                        override_applied = True
                        print(f"[OVERRIDE] Using geometric detection: {top_shape} with confidence {result.shape_confidence:.2f}", file=__import__('sys').stderr)
            
            if not override_applied:
                print(f"[DEBUG OVERRIDE] No override needed. Using Gemini: {gemini_shape}", file=__import__('sys').stderr)
            else:
                print(f"[OVERRIDE COMPLETE] Final shape: {result.interpreted_shape}, confidence: {result.shape_confidence:.2f}", file=__import__('sys').stderr)
            
            motion_style = parsed.get('motion_style', {})
            result.speed = motion_style.get('speed', 'medium')
            result.energy = motion_style.get('energy', 'medium')
            result.emotion = motion_style.get('emotion', 'neutral')
            
            result.reasoning = parsed.get('reasoning', '')
            # Prefer image_prompt from first concept if available
            concepts = parsed.get('concepts', [])
            if concepts and isinstance(concepts, list) and isinstance(concepts[0], dict):
                result.art_prompt = concepts[0].get('image_prompt', '')
            else:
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
        Respects shape_candidates from demo mode for deterministic output.
        """
        print("\n⚠️ FALLBACK MODE ACTIVATED (Gemini unavailable or malformed JSON)\n")
        
        result = GeminiInterpretation()
        
        # Check if demo mode has provided a shape candidate with high confidence
        if features.shape_candidates and len(features.shape_candidates) > 0:
            top_candidate = features.shape_candidates[0]
            if top_candidate.get('score', 0) >= 0.9:  # Demo mode sends 1.0
                result.interpreted_shape = top_candidate.get('shape', 'unknown')
                result.shape_confidence = top_candidate.get('score', 0.0)
                result.is_confident = True
                result.is_abstract = False
            else:
                result.interpreted_shape = "unknown"
                result.shape_confidence = 0.0
                result.is_confident = False
                result.is_abstract = True
        else:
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
        
        # Generate appropriate reasoning
        if result.is_confident:
            result.reasoning = (
                f"Demo mode: Generating {result.interpreted_shape} artwork with "
                f"{features.energy_level} energy, {features.smoothness:.1f} smoothness."
            )
        else:
            result.reasoning = (
                f"Gemini API unavailable. Fallback interpretation based on "
                f"motion features: {features.energy_level} energy, "
                f"{features.direction_changes} direction changes, "
                f"{features.smoothness:.1f} smoothness."
            )
        
        result.art_prompt = self._generate_fallback_prompt(features, result)
        
        return result
    
    def _generate_fallback_prompt(self, features: MotionFeatures, result: GeminiInterpretation) -> str:
        """Generate art prompt for fallback mode, supporting both shapes and abstract."""
        
        # Shape-specific prompts for demo mode
        if result.is_confident and result.interpreted_shape != 'unknown':
            shape = result.interpreted_shape
            mood = result.emotion
            energy = features.energy_level
            
            shape_prompts = {
                'circle': f"A perfect circle rendered as art, {mood} mood, {energy} energy, smooth flowing curves, harmonious composition, sacred geometry, vibrant colors, digital art, high quality",
                'polygon': f"A geometric polygon as abstract art, {mood} mood, {energy} energy, sharp angular edges, crystal structure, modern geometric design, bold colors, digital art, high quality",
                'line': f"Dynamic linear forms as art, {mood} mood, {energy} energy, flowing directional energy, minimalist linear composition, movement through space, digital art, high quality",
                'wave': f"Undulating wave patterns as art, {mood} mood, {energy} energy, rhythmic flowing motion, ocean-like fluidity, organic curves, dynamic colors, digital art, high quality"
            }
            
            return shape_prompts.get(shape, self._generate_abstract_prompt(features, mood))
        
        return self._generate_abstract_prompt(features, result.emotion)
    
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