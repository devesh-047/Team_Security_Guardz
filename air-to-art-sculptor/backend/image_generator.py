"""
Image Generator - Air-to-Art Sculptor (Hackathon Edition)

Uses Nano Banana API for image generation.
Builds prompts from Gemini interpretation output.

Simple, clean, hackathon-ready.
"""

import os
import json
import base64
import logging
import requests
from typing import Optional
import hashlib
import colorsys

from .gemini_interpreter import GeminiInterpretation


logger = logging.getLogger(__name__)


class ImageGenerator:
    """
    Generates artwork using Nano Banana API.
    
    Falls back to placeholder SVGs if API is unavailable.
    """
    
    # Set to True to enable image generation (uses API credits)
    ENABLE_IMAGE_GENERATION = True
    
    # def __init__(self):
    #     # No API key needed for Imagen if GEMINI_API_KEY is set (used by google-genai)
    #     if not self.ENABLE_IMAGE_GENERATION:
    #         self.genai = None
    #         self.types = None
    #         self._available = False
    #         logger.info("⏸ Image generation DISABLED (set ENABLE_IMAGE_GENERATION=True to enable)")
    #         return
            
    #     try:
    #         import google.genai as genai
    #         from google.genai import types
    #         self.genai = genai
    #         self.types = types
    #         self._available = True
    #         logger.info("✓ Google Imagen 4 API ready (via google-genai)")
    #     except ImportError:
    #         self.genai = None
    #         self.types = None
    #         self._available = False
    #         logger.warning("⚠ google-genai package not installed - using placeholder images")
    def __init__(self):
        self.api_key = os.environ.get("STABILITY_API_KEY")
        self.is_available = self.api_key is not None
    # @property
    # def is_available(self) -> bool:
    #     return self._available
    def generate(self, interpretation: GeminiInterpretation):
        # Always return a string: PNG data URL on success, SVG placeholder on error/disabled
        if not self.ENABLE_IMAGE_GENERATION or not self.is_available:
            return self._generate_placeholder(interpretation.art_prompt or "", interpretation)

        prompt = self._build_prompt(interpretation)
        url = "https://api.stability.ai/v2beta/stable-image/generate/core"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "image/*"  # Request binary image instead of JSON
        }
        data = {
            "prompt": prompt,
            "output_format": "png"
        }
        try:
            # Send as multipart/form-data by using both files and data parameters
            response = requests.post(url, headers=headers, files={"none": ''}, data=data)
            if response.status_code != 200:
                logging.error(f"Stability AI error: {response.status_code} {response.text}")
                return self._generate_placeholder(prompt or "", interpretation)
            # Response is binary image data
            image_bytes = response.content
            image_base64 = base64.b64encode(image_bytes).decode("utf-8")
            return f"data:image/png;base64,{image_base64}"
        except Exception as e:
            logging.error(f"Stability AI exception: {e}")
            return self._generate_placeholder(prompt or "", interpretation)
    # def generate(self, interpretation: GeminiInterpretation) -> str:
    #     """
    #     Generate artwork from Gemini interpretation using Gemini 2.5 Flash Image API.
    #     Returns base64-encoded image data URL (PNG).
    #     """
    #     prompt = interpretation.art_prompt or self._build_prompt(interpretation)
    #     if self.is_available and prompt:
    #         try:
    #             client = self.genai.Client()
    #             response = client.models.generate_content(
    #                 model='gemini-2.5-flash-image',
    #                 contents=[prompt],
    #                 config=self.types.GenerateContentConfig(
    #                     response_modalities=['Image']
    #                 )
    #             )
    #             # Extract image from response.parts
    #             for part in getattr(response, 'parts', []):
    #                 if hasattr(part, 'inline_data') and hasattr(part.inline_data, 'data'):
    #                     img_b64 = part.inline_data.data
    #                     return f"data:image/png;base64,{img_b64}"
    #             logger.warning("Gemini API returned no image parts, using placeholder.")
    #         except Exception as e:
    #             logger.error(f"Gemini API error: {e}")
    #     # Fallback to placeholder
    #     return self._generate_placeholder(prompt, interpretation)
    
    def _build_prompt(self, interpretation: GeminiInterpretation) -> str:
        """
        Build image generation prompt from Gemini interpretation.
        
        Combines:
        - Detected shape (if confident)
        - Motion style (speed, energy, emotion)
        - Base art prompt from Gemini
        """
        parts = []
        
        # If a shape was detected, emphasize it
        if interpretation.is_confident and interpretation.interpreted_shape != "unknown":
            shape = interpretation.interpreted_shape
            emotion = interpretation.emotion
            energy = interpretation.energy
            
            shape_prompts = {
                "circle": f"Primary subject: a dominant central circle, {emotion} energy, continuous flowing motion, circular geometry defines the composition",
                "square": f"Primary subject: a bold square, {emotion} intent, strong orthogonal edges, square geometry defines the composition, four distinct corners",
                "triangle": f"Primary subject: a dynamic triangle, three decisive points, {emotion} presence, triangular geometry defines the composition",
                "line": f"Primary subject: a decisive straight line, {emotion} and direct, linear geometry defines the composition",
                "spiral": f"Primary subject: an expanding spiral, {emotion} unwinding motion, spiral geometry defines the composition",
                "wave": f"Primary subject: a rhythmic wave pattern, {emotion} oscillation, wave geometry defines the composition"
            }
            
            base = shape_prompts.get(shape, f"Primary subject: a {shape} shape drawn with {emotion} motion")
            parts.append(base)
            parts.append(f"{shape} motif repeated, structured composition, geometric emphasis")
            # Add energy-based modifiers
            if energy == "high":
                parts.append("vibrant colors, dynamic motion blur, high contrast")
            elif energy == "low":
                parts.append("subtle tones, soft edges, gentle gradients")
            else:
                parts.append("balanced composition, harmonious colors")
        
        # Use Gemini's art prompt if available
        if interpretation.art_prompt:
            parts.append(interpretation.art_prompt)
        
        # Always add quality modifiers
        parts.append("digital art, artistic, no text, no watermark")
        
        return ", ".join(parts)
    
    # _call_banana_api is now obsolete and removed.
    
    def _generate_placeholder(self, prompt: str, interpretation: GeminiInterpretation) -> str:
        """
        Generate a placeholder SVG image.
        
        Creates visually interesting abstract art based on the prompt.
        """
        # Hash prompt for deterministic but varied colors
        hash_val = int(hashlib.md5(prompt.encode()).hexdigest()[:8], 16)
        
        # Emotion-based color palettes
        emotion_colors = {
            "calm": [(0.55, 0.4, 0.7), (0.60, 0.3, 0.6)],      # Blue-ish
            "focused": [(0.75, 0.4, 0.6), (0.80, 0.3, 0.5)],   # Purple
            "assertive": [(0.00, 0.5, 0.7), (0.05, 0.4, 0.6)], # Red
            "playful": [(0.12, 0.5, 0.7), (0.85, 0.5, 0.7)],   # Orange + Pink
            "chaotic": [(0.95, 0.6, 0.7), (0.15, 0.6, 0.6)],   # Magenta + Yellow
            "hesitant": [(0.45, 0.3, 0.5), (0.50, 0.2, 0.4)],  # Teal
        }
        
        colors = emotion_colors.get(interpretation.emotion, [(0.6, 0.4, 0.6), (0.7, 0.3, 0.5)])
        
        # Convert HSL to RGB hex
        def hsl_to_hex(h, s, l):
            r, g, b = colorsys.hls_to_rgb(h, l, s)
            return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
        
        color1 = hsl_to_hex(*colors[0])
        color2 = hsl_to_hex(*colors[1])
        
        # Add some variation from hash
        accent_hue = (hash_val % 360) / 360
        accent = hsl_to_hex(accent_hue, 0.6, 0.5)
        
        # Shape-based SVG elements
        shape = interpretation.interpreted_shape if interpretation.is_confident else "abstract"
        
        if shape == "circle":
            shape_element = f'<circle cx="200" cy="200" r="120" fill="none" stroke="{accent}" stroke-width="8" opacity="0.8"/>'
        elif shape == "square":
            shape_element = f'<rect x="80" y="80" width="240" height="240" fill="none" stroke="{accent}" stroke-width="8" opacity="0.8"/>'
        elif shape == "triangle":
            shape_element = f'<polygon points="200,60 320,320 80,320" fill="none" stroke="{accent}" stroke-width="8" opacity="0.8"/>'
        elif shape == "line":
            shape_element = f'<line x1="60" y1="200" x2="340" y2="200" stroke="{accent}" stroke-width="8" stroke-linecap="round" opacity="0.8"/>'
        else:
            # Abstract flowing shapes
            cx = 100 + (hash_val % 200)
            cy = 100 + ((hash_val // 256) % 200)
            r = 50 + (hash_val % 80)
            shape_element = f'''
                <circle cx="{cx}" cy="{cy}" r="{r}" fill="{accent}" opacity="0.4"/>
                <ellipse cx="{400-cx}" cy="{400-cy}" rx="{r*0.8}" ry="{r*1.2}" fill="{accent}" opacity="0.3"/>
            '''
        
        # Energy-based background complexity
        energy = interpretation.energy
        if energy == "high":
            bg_elements = f'''
                <circle cx="100" cy="100" r="150" fill="{color1}" opacity="0.3"/>
                <circle cx="300" cy="300" r="180" fill="{color2}" opacity="0.3"/>
                <circle cx="350" cy="100" r="100" fill="{accent}" opacity="0.2"/>
            '''
        elif energy == "low":
            bg_elements = f'''
                <rect width="400" height="400" fill="{color1}" opacity="0.2"/>
            '''
        else:
            bg_elements = f'''
                <circle cx="150" cy="150" r="200" fill="{color1}" opacity="0.25"/>
                <circle cx="280" cy="280" r="180" fill="{color2}" opacity="0.25"/>
            '''
        
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400">
            <defs>
                <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" style="stop-color:#1a1a2e"/>
                    <stop offset="100%" style="stop-color:#16213e"/>
                </linearGradient>
                <filter id="glow">
                    <feGaussianBlur stdDeviation="4" result="blur"/>
                    <feMerge>
                        <feMergeNode in="blur"/>
                        <feMergeNode in="SourceGraphic"/>
                    </feMerge>
                </filter>
            </defs>
            
            <rect width="400" height="400" fill="url(#bg)"/>
            {bg_elements}
            <g filter="url(#glow)">
                {shape_element}
            </g>
        </svg>'''
        
        # Encode as data URL
        svg_bytes = svg.encode('utf-8')
        b64 = base64.b64encode(svg_bytes).decode('utf-8')
        return f"data:image/svg+xml;base64,{b64}"
