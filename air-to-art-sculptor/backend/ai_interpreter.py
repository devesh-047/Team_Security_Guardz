"""
AI Interpreter - Air-to-Art Sculptor

This module converts motion descriptors into:
1. Natural language interpretation (Gemini-style)
2. Art generation prompts (Nano Banana-style)

UPDATED: Now supports shape-aware interpretation mode.

ENGINEERING PHILOSOPHY:
- Motion intent interpretation, NOT gesture recognition
- Descriptors → Language → Art
- Same motion may produce different outputs (randomness embraced)
- Ambiguity generates abstract art, never failure
- AI reasoning must be transparent and explainable

SHAPE-AWARE MODE (NEW):
When a shape is detected, the interpreter:
- Does NOT classify or name the shape (that's done by shape_detector)
- DOES describe emotional/artistic qualities of drawing that shape
- MAY explain why partial shapes weren't fully recognized
- MAY suggest stylistic embellishments for detected shapes

LLM USAGE RULES (STRICT):
- ❌ MUST NOT classify shapes
- ✅ MAY describe emotions, intent, ambiguity
- ✅ MAY explain why a shape failed detection
- ✅ MAY stylize already-detected shapes
"""

import random
from dataclasses import dataclass
from typing import Optional, Tuple
from motion_processor import MotionDescriptors
from arbitration import ArbitrationResult, OutputMode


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
    
    UPDATED: Now supports shape-aware interpretation via interpret_with_shape().
    When shapes are detected, interpretation focuses on artistic qualities
    rather than shape classification (which is handled deterministically).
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

    # System prompt for shape-aware mode (NEW)
    SHAPE_AWARE_PROMPT = """You are assisting with artistic interpretation of detected shapes.

CRITICAL RULES:
1. The shape has ALREADY BEEN DETECTED by geometric algorithms
2. You must NOT classify or name the shape yourself
3. You MAY describe the emotional quality of drawing this shape
4. You MAY suggest artistic embellishments or stylizations
5. For partial shapes, you MAY explain the artistic value of imperfection

Your role is to add ARTISTIC MEANING to shapes, not to identify them."""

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
    
    # ==================== SHAPE-AWARE INTERPRETATION (NEW) ====================
    
    def interpret_with_shape(self, 
                             descriptors: MotionDescriptors,
                             arbitration: ArbitrationResult) -> AIInterpretation:
        """
        Shape-aware interpretation that respects arbitration decisions.
        
        This method:
        1. For SHAPE_DETECTED: Adds artistic meaning to detected shapes
        2. For PARTIAL_SHAPE: Describes the attempted shape and its beauty
        3. For ABSTRACT_ART: Uses the original abstract pipeline
        4. For NO_MOTION: Generates minimal/contemplative output
        
        CRITICAL: LLM guidance from arbitration is followed strictly.
        The interpreter NEVER classifies shapes - that's done geometrically.
        """
        result = AIInterpretation()
        result.confidence = descriptors.motion_confidence
        
        # Route based on arbitration mode
        if arbitration.mode == OutputMode.NO_MOTION:
            return self._interpret_no_motion(descriptors, arbitration)
        
        elif arbitration.mode == OutputMode.SHAPE_DETECTED:
            return self._interpret_detected_shape(descriptors, arbitration)
        
        elif arbitration.mode == OutputMode.PARTIAL_SHAPE:
            return self._interpret_partial_shape(descriptors, arbitration)
        
        else:  # ABSTRACT_ART
            # Use original abstract interpretation, but include arbitration context
            return self._interpret_abstract_with_context(descriptors, arbitration)
    
    def _interpret_no_motion(self, 
                             descriptors: MotionDescriptors,
                             arbitration: ArbitrationResult) -> AIInterpretation:
        """Generate interpretation for no/minimal motion."""
        result = AIInterpretation()
        result.confidence = descriptors.motion_confidence
        result.is_abstract = True
        
        stillness_interpretations = [
            "In the stillness, there is presence. The absence of motion speaks to "
            "potential energy held in suspension, a breath before action.",
            
            "The gesture exists at the threshold of perception - a meditation on "
            "the space between intention and expression.",
            
            "Minimal movement carries maximal meaning when we listen carefully. "
            "This is the art of restraint, of choosing not to move.",
            
            "Like the pause between musical notes, this stillness defines the rhythm "
            "of expression as much as motion ever could.",
            
            "The quietest gestures often hold the deepest meaning. In this moment "
            "of near-stillness, we find contemplation made visible."
        ]
        
        result.interpretation = random.choice(stillness_interpretations)
        
        # Minimal, contemplative art prompt
        colors = random.sample(self.neutral_colors, 2)
        result.art_prompt = (
            "minimalist contemplative artwork, vast negative space, "
            f"subtle gradient of {colors[0]} to {colors[1]}, "
            "single subtle mark suggesting presence, "
            "meditative atmosphere, zen-like simplicity, "
            "museum quality fine art, peaceful and restrained"
        )
        
        result.reasoning_chain = "\n".join([
            "NO MOTION MODE:",
            f"  • Motion confidence: {descriptors.motion_confidence:.2f}",
            "  • Generating contemplative/minimal interpretation",
            "",
            "ARBITRATION GUIDANCE:",
            f"  {arbitration.llm_guidance[:200]}..."
        ])
        
        return result
    
    def _interpret_detected_shape(self,
                                   descriptors: MotionDescriptors,
                                   arbitration: ArbitrationResult) -> AIInterpretation:
        """
        Generate interpretation for a clearly detected shape.
        
        CRITICAL: We do NOT classify the shape here - it's already detected.
        We describe the ARTISTIC and EMOTIONAL qualities of drawing this shape.
        """
        result = AIInterpretation()
        result.confidence = arbitration.shape_confidence
        result.is_abstract = False
        
        shape_type = arbitration.detected_shape or "form"
        
        # Shape-specific artistic interpretations (without naming the shape in output)
        shape_qualities = {
            "circle": {
                "qualities": ["wholeness", "continuity", "cycles", "unity", "meditation"],
                "visual": ["flowing continuous line", "unified form", "cyclical energy"],
                "emotion": "peace"
            },
            "ellipse": {
                "qualities": ["orbit", "embrace", "elongated wholeness", "planetary motion"],
                "visual": ["stretched circle", "orbital path", "elliptical flow"],
                "emotion": "contemplation"
            },
            "square": {
                "qualities": ["stability", "order", "foundation", "balance", "structure"],
                "visual": ["four equal sides", "perfect corners", "grounded form"],
                "emotion": "determination"
            },
            "rectangle": {
                "qualities": ["proportion", "ratio", "frames", "boundaries", "windows"],
                "visual": ["proportional sides", "rectangular frame", "bounded space"],
                "emotion": "determination"
            },
            "triangle": {
                "qualities": ["direction", "ascension", "trinity", "dynamic tension"],
                "visual": ["three-pointed form", "triangular energy", "directional thrust"],
                "emotion": "determination"
            },
            "line": {
                "qualities": ["direction", "purpose", "journey", "connection", "division"],
                "visual": ["linear path", "directed stroke", "connecting mark"],
                "emotion": "determination"
            }
        }
        
        # Get shape-specific or default qualities
        sq = shape_qualities.get(shape_type, {
            "qualities": ["intentionality", "form", "structure", "purpose"],
            "visual": ["defined form", "intentional stroke", "geometric expression"],
            "emotion": "transformation"
        })
        
        quality_1, quality_2 = random.sample(sq["qualities"], 2)
        visual = random.choice(sq["visual"])
        
        # Build interpretation without explicitly naming the shape
        interpretations = [
            f"The motion traces a form with clear intention - there is {quality_1} in its "
            f"execution and {quality_2} in its meaning. The hand knew what it wanted to create.",
            
            f"A deliberate gesture emerges, speaking of {quality_1} and {quality_2}. "
            f"The precision reveals focused intent, a mind directing hand with purpose.",
            
            f"In this {visual}, we see {quality_1} made manifest. "
            f"The clarity of execution suggests a vision clearly held and faithfully rendered.",
            
            f"The gesture expresses {quality_1} through {quality_2} - a form that speaks "
            "of intentionality and presence. This was not accidental art."
        ]
        
        result.interpretation = random.choice(interpretations)
        
        # Art prompt that enhances the detected shape artistically
        style = random.choice(["geometric abstraction", "minimalist", "modern", "constructivist"])
        emotion = sq.get("emotion", "transformation")
        
        if descriptors.kinetic_energy_total > 0.3:
            colors = random.sample(self.warm_colors, 2)
            energy_mod = "dynamic energetic"
        else:
            colors = random.sample(self.cool_colors, 2)
            energy_mod = "serene contemplative"
        
        result.art_prompt = (
            f"{style} artwork featuring {visual}, "
            f"{energy_mod} composition, "
            f"palette of {colors[0]} and {colors[1]}, "
            "clean precise lines with artistic embellishment, "
            "professional quality, museum-worthy presentation, "
            f"expressing {quality_1} and {quality_2}"
        )
        
        result.reasoning_chain = "\n".join([
            "SHAPE DETECTED MODE:",
            f"  • Shape: {shape_type} (detected geometrically)",
            f"  • Confidence: {arbitration.shape_confidence:.2%}",
            "",
            "INTERPRETATION APPROACH:",
            "  • Shape classification handled by geometric algorithms",
            "  • AI provides artistic/emotional interpretation only",
            f"  • Qualities emphasized: {quality_1}, {quality_2}",
            "",
            "LLM RESTRICTIONS FOLLOWED:",
            f"  {arbitration.llm_restrictions[:150]}..."
        ])
        
        return result
    
    def _interpret_partial_shape(self,
                                  descriptors: MotionDescriptors,
                                  arbitration: ArbitrationResult) -> AIInterpretation:
        """
        Generate interpretation for a partially-matched shape.
        
        The shape wasn't clearly detected, but there's something there.
        We describe the attempt and find beauty in imperfection.
        """
        result = AIInterpretation()
        result.confidence = arbitration.shape_confidence
        result.is_abstract = False  # We have something to show
        
        attempted = arbitration.attempted_shape or "form"
        issues = arbitration.partial_match_info or "uncertain execution"
        
        # Interpretations that embrace imperfection
        imperfection_beauty = [
            f"The gesture reaches toward form but finds its own path. "
            f"In its deviation from perfect geometry, there's authentic human expression - "
            f"the hand's natural waver, the mind's shifting intention.",
            
            f"An attempted shape emerges, though not quite realized. "
            f"But perfection is not the goal here - the beauty lies in the attempt, "
            f"in the space between intention and execution.",
            
            f"The motion suggests structure without demanding it. "
            f"Like a sketch before a painting, it captures the essence of intent "
            f"while allowing for spontaneous deviation.",
            
            f"There is something almost-formed here - a shape glimpsed through motion's haze. "
            f"The imprecision speaks to process over product, journey over destination.",
            
            f"The gesture hovers between geometric clarity and organic flow. "
            f"In this liminal space, we find unique expression - neither purely abstract "
            f"nor rigidly defined, but beautifully in-between."
        ]
        
        result.interpretation = random.choice(imperfection_beauty)
        
        # Art prompt that shows the attempted shape with artistic interpretation
        style = random.choice(["gestural", "expressionist", "sketch-like", "organic"])
        colors = random.sample(self.neutral_colors + self.cool_colors, 2)
        
        result.art_prompt = (
            f"{style} artwork capturing attempted form, "
            "balance of intention and spontaneity, "
            f"soft palette of {colors[0]} and {colors[1]}, "
            "visible brushwork suggesting process, "
            "imperfect geometry with organic flow, "
            "artistic value in the imprecise, "
            "thoughtful composition celebrating attempt over achievement"
        )
        
        result.reasoning_chain = "\n".join([
            "PARTIAL SHAPE MODE:",
            f"  • Attempted shape: {attempted}",
            f"  • Confidence: {arbitration.shape_confidence:.2%}",
            f"  • Issues: {issues[:100]}...",
            "",
            "INTERPRETATION APPROACH:",
            "  • Embracing imperfection as artistic feature",
            "  • Not forcing shape classification",
            "  • Finding beauty in the attempt",
            "",
            "LLM GUIDANCE FOLLOWED:",
            f"  {arbitration.llm_guidance[:150]}..."
        ])
        
        return result
    
    def _interpret_abstract_with_context(self,
                                          descriptors: MotionDescriptors,
                                          arbitration: ArbitrationResult) -> AIInterpretation:
        """
        Abstract interpretation with shape detection context.
        
        Uses the original abstract pipeline but acknowledges that
        shape detection was attempted and yielded no clear result.
        """
        # Use original abstract interpretation
        if descriptors.motion_confidence < 0.3:
            result, reasoning = self._generate_abstract_interpretation(descriptors)
        else:
            result = self.interpret(descriptors)
        
        # Add context about shape detection attempt
        result.reasoning_chain += "\n\n" + "\n".join([
            "SHAPE DETECTION CONTEXT:",
            f"  • Mode: {arbitration.mode.value}",
            f"  • Decision: {arbitration.decision_reasoning[:100]}...",
            "",
            "NO SHAPE DETECTED:",
            "  • Proceeding with semantic motion interpretation",
            "  • Abstract art mode engaged"
        ])
        
        return result


def interpretation_to_dict(interp: AIInterpretation) -> dict:
    """Convert interpretation to dictionary for JSON serialization."""
    return {
        "interpretation": interp.interpretation,
        "art_prompt": interp.art_prompt,
        "confidence": round(interp.confidence, 4),
        "is_abstract": interp.is_abstract,
        "reasoning_chain": interp.reasoning_chain
    }
