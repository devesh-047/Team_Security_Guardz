"""
AI Interpreter - Air-to-Art Sculptor

This module converts motion descriptors into:
1. Natural language interpretation (Gemini-style)
2. Art generation prompts (Nano Banana-style)

ENGINEERING PHILOSOPHY:
- Motion intent interpretation, NOT gesture recognition
- Descriptors → Language → Art
- Same motion may produce different outputs (randomness embraced)
- Ambiguity generates abstract art, never failure
- AI reasoning must be transparent and explainable
"""

import random
from dataclasses import dataclass
from typing import Optional, Tuple
from motion_processor import MotionDescriptors


@dataclass
class AIInterpretation:
    """Complete AI interpretation of motion."""
    
    # Natural language interpretation (what the motion "means")
    interpretation: str = ""
    
    # Art generation prompt (for image models)
    art_prompt: str = ""
    
    # Confidence level affects interpretation style
    confidence: float = 0.0
    
    # Whether this is an abstract fallback
    is_abstract: bool = False
    
    # Explanation of reasoning (for UI transparency)
    reasoning_chain: str = ""


class AIInterpreter:
    """
    Converts motion descriptors into semantic interpretation and art prompts.
    
    This is NOT gesture recognition. This is motion INTENT interpretation.
    The same motion may produce different interpretations because:
    - Interpretation is metaphorical, not literal
    - Creativity takes precedence over accuracy
    - Ambiguity is a feature, not a bug
    """
    
    # System prompt for the AI reasoning process
    SYSTEM_PROMPT = """You are a Kinetic Motion Interpreter - an artistic AI that perceives 
human movement as emotional and creative expression.

CORE PRINCIPLES:
1. Interpretation is METAPHORICAL, not literal
2. Motion reveals INTENT, not commands  
3. Ambiguity is BEAUTIFUL, not problematic
4. Creativity trumps accuracy ALWAYS
5. Every motion has meaning, even chaotic ones

You do NOT recognize gestures.
You do NOT classify shapes.
You INTERPRET the soul of movement.

A circular motion isn't "a circle" - it's continuity, cycles, meditation, or obsession.
A sharp zigzag isn't "a Z" - it's conflict, energy, lightning, or decision.

OUTPUT FORMAT:
{
  "interpretation": "A poetic description of what the motion expresses emotionally and creatively",
  "art_prompt": "A detailed prompt for generating abstract/artistic imagery that captures the motion's essence"
}

The art_prompt should be suitable for image generation models - rich, evocative, and visual."""

    def __init__(self):
        # Vocabulary pools for language generation
        self._init_vocabulary()
    
    def _init_vocabulary(self):
        """Initialize vocabulary pools for language generation."""
        
        # Movement quality descriptors
        self.smooth_words = [
            "flowing", "graceful", "fluid", "continuous", "silk-like",
            "gentle", "wave-like", "elegant", "serene", "meandering"
        ]
        
        self.angular_words = [
            "sharp", "decisive", "angular", "staccato", "punctuated",
            "electric", "bold", "assertive", "crisp", "geometric"
        ]
        
        # Energy descriptors
        self.high_energy_words = [
            "explosive", "dynamic", "vigorous", "passionate", "intense",
            "powerful", "urgent", "fervent", "animated", "electrifying"
        ]
        
        self.low_energy_words = [
            "gentle", "subtle", "restrained", "meditative", "contemplative",
            "whispered", "delicate", "tender", "quiet", "soft"
        ]
        
        # Closure/openness descriptors
        self.closed_words = [
            "cyclical", "returning", "complete", "whole", "unified",
            "self-contained", "introspective", "enclosed", "centered"
        ]
        
        self.open_words = [
            "reaching", "expanding", "journeying", "exploring", "seeking",
            "unfolding", "extending", "aspiring", "venturing"
        ]
        
        # Dimensionality descriptors
        self.linear_words = [
            "directed", "purposeful", "linear", "straightforward", "focused",
            "path-like", "trajectory", "vector-like", "arrow-like"
        ]
        
        self.planar_words = [
            "planar", "surface-like", "flat", "two-dimensional", "bounded",
            "canvas-like", "sheet-like", "spread", "lateral"
        ]
        
        self.volumetric_words = [
            "spatial", "three-dimensional", "sculptural", "volumetric",
            "expansive", "encompassing", "immersive", "surrounding"
        ]
        
        # Rhythm descriptors
        self.rhythmic_words = [
            "rhythmic", "pulsing", "dancing", "musical", "cadenced",
            "periodic", "beating", "metered", "timed", "cyclic"
        ]
        
        self.arrhythmic_words = [
            "free-form", "improvised", "spontaneous", "organic", "natural",
            "unpredictable", "flowing", "wandering", "meandering"
        ]
        
        # Emotional qualities
        self.emotional_qualities = {
            "joy": ["celebratory", "exuberant", "playful", "bright", "lifting"],
            "contemplation": ["thoughtful", "meditative", "introspective", "searching", "questioning"],
            "determination": ["resolute", "focused", "driven", "purposeful", "committed"],
            "freedom": ["liberating", "unbounded", "soaring", "releasing", "escaping"],
            "tension": ["conflicted", "struggling", "wrestling", "confronting", "challenging"],
            "peace": ["serene", "calm", "balanced", "harmonious", "centered"],
            "mystery": ["enigmatic", "veiled", "obscured", "hidden", "cryptic"],
            "transformation": ["evolving", "shifting", "morphing", "becoming", "transitioning"]
        }
        
        # Art style modifiers
        self.art_styles = [
            "abstract expressionist", "minimalist", "surrealist", "impressionist",
            "geometric abstraction", "lyrical abstraction", "color field",
            "gestural", "organic", "biomechanical", "ethereal", "cosmic"
        ]
        
        # Color palettes based on energy
        self.warm_colors = [
            "deep crimson", "burnt orange", "golden yellow", "fiery red",
            "warm amber", "rich ochre", "sunset pink", "molten gold"
        ]
        
        self.cool_colors = [
            "deep indigo", "ocean blue", "forest green", "midnight purple",
            "silver grey", "ice blue", "teal", "slate"
        ]
        
        self.neutral_colors = [
            "charcoal", "cream", "taupe", "dove grey", "warm white",
            "soft black", "pearl", "bone"
        ]
        
        # Visual elements
        self.visual_elements = {
            "curved": ["swirling forms", "spirals", "waves", "ribbons", "tendrils"],
            "angular": ["shards", "crystals", "fractured planes", "lightning bolts", "zigzags"],
            "circular": ["orbs", "rings", "mandalas", "vortexes", "halos"],
            "linear": ["rays", "beams", "paths", "trajectories", "vectors"],
            "organic": ["flowing shapes", "natural forms", "cellular structures", "cloud-like forms"],
            "geometric": ["polygons", "grids", "tessellations", "angular patterns"]
        }
        
        # Abstract fallback themes (for low confidence)
        self.abstract_themes = [
            "primordial energy taking form",
            "the space between thoughts",
            "echoes of movement frozen in time",
            "quantum uncertainty made visible",
            "the texture of silence",
            "emergence from chaos",
            "whispers of intention",
            "the archaeology of gesture",
            "fragments of unfinished sentences",
            "the memory of motion"
        ]
    
    def interpret(self, descriptors: MotionDescriptors) -> AIInterpretation:
        """
        Main interpretation entry point.
        
        Converts motion descriptors into natural language and art prompts.
        """
        result = AIInterpretation()
        result.confidence = descriptors.motion_confidence
        
        # Build reasoning chain for transparency
        reasoning_parts = []
        
        # Determine if we should go abstract
        if descriptors.motion_confidence < 0.3:
            result.is_abstract = True
            result, reasoning = self._generate_abstract_interpretation(descriptors)
            result.reasoning_chain = reasoning
            return result
        
        # Generate semantic interpretation
        interpretation_parts = []
        prompt_elements = []
        
        # ==================== MOVEMENT QUALITY ====================
        
        if descriptors.smoothness_score > 0.7:
            quality = random.choice(self.smooth_words)
            interpretation_parts.append(f"The motion is {quality}")
            prompt_elements.append("smooth flowing forms")
            reasoning_parts.append(f"High smoothness ({descriptors.smoothness_score:.2f}) → {quality} quality")
        elif descriptors.smoothness_score < 0.3:
            quality = random.choice(self.angular_words)
            interpretation_parts.append(f"The motion is {quality}")
            prompt_elements.append("sharp angular elements")
            reasoning_parts.append(f"Low smoothness ({descriptors.smoothness_score:.2f}) → {quality} quality")
        else:
            interpretation_parts.append("The motion blends smoothness with definition")
            prompt_elements.append("interplay of curves and edges")
            reasoning_parts.append(f"Medium smoothness ({descriptors.smoothness_score:.2f}) → mixed quality")
        
        # ==================== CLOSURE ====================
        
        if descriptors.closure_ratio < 0.2:
            closure_word = random.choice(self.closed_words)
            interpretation_parts.append(f"and {closure_word}")
            prompt_elements.append("enclosed circular compositions")
            reasoning_parts.append(f"Low closure ratio ({descriptors.closure_ratio:.2f}) → closed/returning motion")
        elif descriptors.closure_ratio > 0.7:
            open_word = random.choice(self.open_words)
            interpretation_parts.append(f"and {open_word}")
            prompt_elements.append("expansive reaching forms")
            reasoning_parts.append(f"High closure ratio ({descriptors.closure_ratio:.2f}) → open/expanding motion")
        
        # ==================== CURVATURE ====================
        
        if descriptors.mean_curvature > 3.0:
            interpretation_parts.append("with highly curved trajectories")
            prompt_elements.append(random.choice(self.visual_elements["curved"]))
            reasoning_parts.append(f"High curvature ({descriptors.mean_curvature:.2f}) → curved elements")
        elif descriptors.mean_curvature < 0.5:
            interpretation_parts.append("following straighter paths")
            prompt_elements.append(random.choice(self.visual_elements["linear"]))
            reasoning_parts.append(f"Low curvature ({descriptors.mean_curvature:.2f}) → linear elements")
        
        # ==================== ENERGY ====================
        
        energy_level = descriptors.kinetic_energy_total
        if energy_level > 0.5 or descriptors.energy_bursts > 3:
            energy_word = random.choice(self.high_energy_words)
            interpretation_parts.append(f"The energy feels {energy_word}")
            prompt_elements.append("dynamic energetic composition")
            reasoning_parts.append(f"High energy ({energy_level:.2f}, {descriptors.energy_bursts} bursts) → {energy_word}")
        elif energy_level < 0.1:
            energy_word = random.choice(self.low_energy_words)
            interpretation_parts.append(f"The energy feels {energy_word}")
            prompt_elements.append("subtle restrained composition")
            reasoning_parts.append(f"Low energy ({energy_level:.2f}) → {energy_word}")
        
        # ==================== DIRECTION CHANGES ====================
        
        if descriptors.num_direction_changes > 5:
            interpretation_parts.append("with frequent changes in direction suggesting inner conflict or searching")
            prompt_elements.append("fractured multi-directional composition")
            reasoning_parts.append(f"Many direction changes ({descriptors.num_direction_changes}) → conflict/searching theme")
        elif descriptors.num_direction_changes <= 1:
            interpretation_parts.append("with singular focus and determination")
            prompt_elements.append("unified directional flow")
            reasoning_parts.append(f"Few direction changes ({descriptors.num_direction_changes}) → focused theme")
        
        # ==================== DIMENSIONALITY ====================
        
        if descriptors.dimensionality > 2.5:
            dim_word = random.choice(self.volumetric_words)
            interpretation_parts.append(f"The gesture occupies {dim_word} space")
            prompt_elements.append("three-dimensional depth and volume")
            reasoning_parts.append(f"High dimensionality ({descriptors.dimensionality:.2f}) → volumetric")
        elif descriptors.dimensionality < 1.5:
            dim_word = random.choice(self.linear_words)
            interpretation_parts.append(f"The movement is {dim_word}")
            prompt_elements.append("linear directional emphasis")
            reasoning_parts.append(f"Low dimensionality ({descriptors.dimensionality:.2f}) → linear")
        else:
            dim_word = random.choice(self.planar_words)
            interpretation_parts.append(f"The motion remains {dim_word}")
            prompt_elements.append("two-dimensional planar composition")
            reasoning_parts.append(f"Medium dimensionality ({descriptors.dimensionality:.2f}) → planar")
        
        # ==================== RHYTHM ====================
        
        if descriptors.rhythm_regularity > 0.5:
            rhythm_word = random.choice(self.rhythmic_words)
            interpretation_parts.append(f"There's a {rhythm_word} quality to the movement")
            prompt_elements.append("repeating rhythmic patterns")
            reasoning_parts.append(f"High rhythm regularity ({descriptors.rhythm_regularity:.2f}) → {rhythm_word}")
        else:
            rhythm_word = random.choice(self.arrhythmic_words)
            interpretation_parts.append(f"The timing feels {rhythm_word}")
            reasoning_parts.append(f"Low rhythm regularity ({descriptors.rhythm_regularity:.2f}) → {rhythm_word}")
        
        # ==================== EMOTIONAL INFERENCE ====================
        
        # Infer emotional quality from combined features
        emotion = self._infer_emotion(descriptors)
        emotion_words = random.sample(self.emotional_qualities[emotion], 2)
        
        interpretation_parts.append(
            f"Overall, the motion expresses something {emotion_words[0]} and {emotion_words[1]}"
        )
        reasoning_parts.append(f"Inferred emotion: {emotion} → {emotion_words}")
        
        # ==================== BUILD INTERPRETATION ====================
        
        # Join interpretation parts into flowing prose
        result.interpretation = self._compose_interpretation(interpretation_parts)
        
        # ==================== BUILD ART PROMPT ====================
        
        # Select color palette based on energy
        if descriptors.kinetic_energy_total > 0.3:
            colors = random.sample(self.warm_colors, 2)
        elif descriptors.kinetic_energy_total < 0.1:
            colors = random.sample(self.cool_colors, 2)
        else:
            colors = random.sample(self.neutral_colors + self.cool_colors, 2)
        
        # Select art style
        style = random.choice(self.art_styles)
        
        # Build the art prompt
        result.art_prompt = self._compose_art_prompt(
            style, colors, prompt_elements, emotion, descriptors
        )
        
        # Build reasoning chain
        result.reasoning_chain = "\n".join([
            "MOTION ANALYSIS:",
            *[f"  • {r}" for r in reasoning_parts],
            "",
            "INTERPRETATION SYNTHESIS:",
            f"  • Style: {style}",
            f"  • Colors: {', '.join(colors)}",
            f"  • Emotion: {emotion}",
            f"  • Confidence: {descriptors.motion_confidence:.2f}"
        ])
        
        return result
    
    def _infer_emotion(self, desc: MotionDescriptors) -> str:
        """Infer emotional quality from motion descriptors."""
        
        # High energy + smooth = joy
        if desc.kinetic_energy_total > 0.3 and desc.smoothness_score > 0.6:
            return "joy"
        
        # Low energy + smooth + closed = contemplation
        if desc.kinetic_energy_total < 0.2 and desc.smoothness_score > 0.5 and desc.closure_ratio < 0.3:
            return "contemplation"
        
        # High energy + angular + many direction changes = tension
        if desc.smoothness_score < 0.4 and desc.num_direction_changes > 4:
            return "tension"
        
        # Linear + high speed = determination
        if desc.dimensionality < 1.5 and desc.mean_speed > 0.5:
            return "determination"
        
        # Volumetric + open = freedom
        if desc.dimensionality > 2.3 and desc.closure_ratio > 0.5:
            return "freedom"
        
        # Closed + rhythmic = peace
        if desc.closure_ratio < 0.3 and desc.rhythm_regularity > 0.4:
            return "peace"
        
        # Low confidence or unusual patterns = mystery
        if desc.motion_confidence < 0.5:
            return "mystery"
        
        # Default: transformation
        return "transformation"
    
    def _compose_interpretation(self, parts: list) -> str:
        """Compose interpretation parts into flowing prose."""
        
        if not parts:
            return "The motion resists easy interpretation, existing in a liminal space between intention and expression."
        
        # Join with appropriate punctuation
        text = ". ".join(parts)
        
        # Add a concluding observation
        conclusions = [
            "This suggests a moment of creative expression captured in physical form.",
            "The gesture speaks to something beyond mere movement.",
            "There's intentionality here that transcends simple physicality.",
            "This motion carries meaning that words can only approximate.",
            "The movement tells a story that unfolds in space and time."
        ]
        
        text += ". " + random.choice(conclusions)
        
        return text
    
    def _compose_art_prompt(self, style: str, colors: list, elements: list,
                           emotion: str, desc: MotionDescriptors) -> str:
        """Compose a detailed art generation prompt."""
        
        # Base composition
        prompt_parts = [
            f"{style} digital artwork",
            f"color palette of {colors[0]} and {colors[1]}",
        ]
        
        # Add visual elements
        if elements:
            prompt_parts.append(f"featuring {', '.join(elements[:3])}")
        
        # Add emotional quality
        emotion_visual = {
            "joy": "radiant luminous atmosphere with upward energy",
            "contemplation": "deep shadows and soft gradients inviting reflection",
            "determination": "bold directional thrust with strong focal point",
            "freedom": "expansive open composition breaking boundaries",
            "tension": "dynamic opposing forces creating visual friction",
            "peace": "harmonious balanced composition with gentle transitions",
            "mystery": "veiled forms emerging from shadow and uncertainty",
            "transformation": "forms in flux between states of being"
        }
        
        prompt_parts.append(emotion_visual.get(emotion, "evocative atmospheric quality"))
        
        # Add motion-derived qualities
        if desc.smoothness_score > 0.7:
            prompt_parts.append("flowing organic brushstrokes")
        elif desc.smoothness_score < 0.3:
            prompt_parts.append("sharp defined edges and crisp lines")
        
        if desc.dimensionality > 2.3:
            prompt_parts.append("sense of depth and spatial volume")
        
        if desc.rhythm_regularity > 0.5:
            prompt_parts.append("rhythmic repeating visual motifs")
        
        # Add quality keywords
        prompt_parts.extend([
            "highly detailed",
            "professional quality",
            "artistic composition",
            "evocative mood"
        ])
        
        return ", ".join(prompt_parts)
    
    def _generate_abstract_interpretation(self, desc: MotionDescriptors) -> Tuple[AIInterpretation, str]:
        """
        Generate abstract interpretation for low-confidence motion.
        
        LOW CONFIDENCE DOESN'T MEAN FAILURE.
        It means the motion is ambiguous, uncertain, or minimal.
        We embrace this as abstract art potential.
        """
        result = AIInterpretation()
        result.is_abstract = True
        result.confidence = desc.motion_confidence
        
        # Select abstract theme
        theme = random.choice(self.abstract_themes)
        
        # Build interpretation that embraces ambiguity
        interpretations = [
            f"The motion exists at the edge of perception - {theme}. "
            "What was intended remains beautifully unclear, inviting interpretation rather than demanding it.",
            
            f"This gesture whispers rather than speaks. In its subtlety lies {theme}. "
            "The ambiguity is not a failure but an invitation to see meaning in the minimal.",
            
            f"The movement barely disturbs the air, yet in that near-stillness we find {theme}. "
            "Sometimes the most profound expressions are the quietest.",
            
            f"Here we encounter {theme}. The motion refuses easy categorization, "
            "preferring to exist in the fertile space between intention and realization.",
            
            f"This is {theme}. The gesture's uncertainty becomes its strength, "
            "allowing interpretation to emerge from ambiguity like form from mist."
        ]
        
        result.interpretation = random.choice(interpretations)
        
        # Abstract art prompt
        abstract_elements = [
            "ethereal wisps of color dissolving into void",
            "subtle gradients at the threshold of perception",
            "forms emerging and retreating from visibility",
            "the texture of uncertainty rendered in light",
            "minimal marks suggesting rather than defining",
            "negative space as primary compositional element"
        ]
        
        style = random.choice(["minimalist", "abstract expressionist", "color field", "ethereal"])
        colors = random.sample(self.cool_colors + self.neutral_colors, 2)
        
        result.art_prompt = (
            f"{style} artwork exploring {theme}, "
            f"{random.choice(abstract_elements)}, "
            f"subtle palette of {colors[0]} and {colors[1]}, "
            "contemplative negative space, "
            "whisper of form, "
            "highly atmospheric, "
            "museum quality fine art"
        )
        
        reasoning = "\n".join([
            "ABSTRACT INTERPRETATION MODE:",
            f"  • Motion confidence: {desc.motion_confidence:.2f} (below threshold)",
            f"  • Signal quality: {desc.signal_quality:.2f}",
            "",
            "PHILOSOPHY:",
            "  • Low confidence ≠ failure",
            "  • Ambiguity → abstract art potential",
            "  • The unclear becomes the evocative",
            "",
            f"THEME SELECTED: {theme}",
            f"STYLE: {style}",
            f"COLORS: {', '.join(colors)}"
        ])
        
        return result, reasoning


def interpretation_to_dict(interp: AIInterpretation) -> dict:
    """Convert interpretation to dictionary for JSON serialization."""
    return {
        "interpretation": interp.interpretation,
        "art_prompt": interp.art_prompt,
        "confidence": round(interp.confidence, 4),
        "is_abstract": interp.is_abstract,
        "reasoning_chain": interp.reasoning_chain
    }
