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

from gemini_interpreter import GeminiInterpretation

logger = logging.getLogger(__name__)


class ImageGenerator:
    """
    Generates artwork using Nano Banana API.
    
    Falls back to placeholder SVGs if API is unavailable.
    """
    
    def __init__(self):
        self.api_key = os.environ.get('BANANA_API_KEY', '')
        self.api_url = os.environ.get('BANANA_API_URL', 'https://api.nanobanana.com/v1/generate')
        
        self._available = bool(self.api_key)
        
        if self._available:
            logger.info("✓ Nano Banana API configured")
        else:
            logger.warning("⚠ BANANA_API_KEY not set - using placeholder images")
    
    @property
    def is_available(self) -> bool:
        return self._available
    
    def generate(self, interpretation: GeminiInterpretation) -> str:
        """
        Generate artwork from Gemini interpretation.
        
        Returns base64-encoded image data URL.
        """
        # Build the prompt
        prompt = self._build_prompt(interpretation)
        
        # Try Nano Banana API
        if self.is_available:
            image = self._call_banana_api(prompt)
            if image:
                return image
        
        # Fallback to placeholder
        return self._generate_placeholder(prompt, interpretation)
    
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
                "circle": f"A perfect circle traced in the air, {emotion} energy, continuous flowing motion",
                "square": f"A bold square shape drawn with {emotion} intent, four distinct corners",
                "triangle": f"A dynamic triangle form, three decisive points, {emotion} presence",
                "line": f"A decisive straight line cutting through space, {emotion} and direct",
                "spiral": f"An expanding spiral, {emotion} unwinding motion, organic flow",
                "wave": f"A rhythmic wave pattern, {emotion} oscillation, flowing energy"
            }
            
            base = shape_prompts.get(shape, f"A {shape} shape drawn with {emotion} motion")
            parts.append(base)
            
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
    
    def _call_banana_api(self, prompt: str) -> Optional[str]:
        """
        Call Nano Banana API for image generation.
        
        Returns base64 data URL or None on failure.
        """
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            body = {
                "prompt": prompt,
                "negative_prompt": "blurry, low quality, text, watermark, signature, ugly",
                "width": 512,
                "height": 512,
                "num_inference_steps": 25,
                "guidance_scale": 7.5
            }
            
            logger.info(f"Calling Nano Banana API with prompt: {prompt[:100]}...")
            
            response = requests.post(
                self.api_url,
                headers=headers,
                json=body,
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                
                # Handle different response formats
                if "image" in data:
                    return f"data:image/png;base64,{data['image']}"
                elif "images" in data and len(data["images"]) > 0:
                    return f"data:image/png;base64,{data['images'][0]}"
                elif "output" in data:
                    return f"data:image/png;base64,{data['output']}"
                else:
                    logger.warning(f"Unexpected Banana API response format: {list(data.keys())}")
            else:
                logger.warning(f"Banana API returned {response.status_code}: {response.text[:200]}")
            
        except requests.Timeout:
            logger.error("Banana API request timed out")
        except Exception as e:
            logger.error(f"Banana API error: {e}")
        
        return None
    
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
