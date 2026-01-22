"""
Flask Backend - Air-to-Art Sculptor

Main application server that:
1. Receives raw IMU data from ESP8266
2. Processes motion through physics pipeline
3. Generates AI interpretation
4. Generates artwork via image API
5. Serves frontend interface

ARCHITECTURE:
    ESP8266 → /upload_motion → Motion Processing → AI Interpretation → Image Generation → Frontend
"""

import os
import json
import base64
import logging
import requests
from io import BytesIO
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import numpy as np

def to_serializable(val):
    if isinstance(val, np.integer):
        return int(val)
    elif isinstance(val, np.floating):
        return float(val)
    elif isinstance(val, np.ndarray):
        return val.tolist()
    elif isinstance(val, dict):
        return {k: to_serializable(v) for k, v in val.items()}
    elif isinstance(val, list):
        return [to_serializable(v) for v in val]
    else:
        return val

from motion_processor import MotionProcessor, format_descriptors_for_debug
from ai_interpreter import AIInterpreter, interpretation_to_dict

# ==================== CONFIGURATION ====================

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# Flask application
app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')

# Enable CORS for ESP8266 requests
CORS(app)

# Initialize processors (singleton pattern)
motion_processor = MotionProcessor()
ai_interpreter = AIInterpreter()

# Image generation configuration
# Using a placeholder service - replace with your preferred image API
# Options: Stability AI, DALL-E, Midjourney API, or local Stable Diffusion
IMAGE_API_URL = os.environ.get('IMAGE_API_URL', 'https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image')
IMAGE_API_KEY = os.environ.get('IMAGE_API_KEY', '')

# Fallback: Generate placeholder images if no API configured
USE_PLACEHOLDER_IMAGES = not IMAGE_API_KEY

# Store latest result for frontend polling
latest_result = None

# ==================== ROUTES ====================

@app.route('/')
def index():
    """Serve the main frontend interface."""
    return render_template('index.html')


@app.route('/upload_motion', methods=['POST'])
def upload_motion():
    """
    Main endpoint for receiving motion data from ESP8266.
    
    Expected JSON payload:
    {
        "device_id": "esp8266_001",
        "capture_duration_ms": 5000,
        "sample_rate_hz": 20,
        "sample_count": 100,
        "config": {
            "accel_range_g": 2,
            "gyro_range_dps": 250,
            "accel_sensitivity": 16384,
            "gyro_sensitivity": 131
        },
        "samples": [
            {"ax": 123, "ay": -456, "az": 16000, "gx": 10, "gy": -5, "gz": 2},
            ...
        ]
    }
    
    Returns:
    {
        "status": "success",
        "motion_descriptors": {...},
        "ai_interpretation": {...},
        "art_prompt": "...",
        "generated_image": "base64_or_url"
    }
    """
    global latest_result
    
    try:
        # Parse incoming JSON
        payload = request.get_json()
        
        if not payload:
            return jsonify({
                "status": "error",
                "message": "No JSON payload received"
            }), 400
        
        logger.info(f"Received motion data: {payload.get('sample_count', 0)} samples from {payload.get('device_id', 'unknown')}")
        
        # Validate payload structure
        required_fields = ['samples', 'config']
        for field in required_fields:
            if field not in payload:
                return jsonify({
                    "status": "error",
                    "message": f"Missing required field: {field}"
                }), 400
        
        samples = payload.get('samples', [])
        if len(samples) < 10:
            return jsonify({
                "status": "error",
                "message": f"Insufficient samples: {len(samples)} (minimum 10 required)"
            }), 400
        
        # ==================== PROCESSING PIPELINE ====================
        
        logger.info("Starting motion processing pipeline...")
        
        # Step 1: Process motion data
        logger.info("  [1/4] Processing motion physics...")
        descriptors, positions = motion_processor.process(payload)
        descriptors_dict = format_descriptors_for_debug(descriptors)
        
        logger.info(f"  → Motion confidence: {descriptors.motion_confidence:.2f}")
        logger.info(f"  → Dimensionality: {descriptors.dimensionality:.2f}")
        logger.info(f"  → Smoothness: {descriptors.smoothness_score:.2f}")
        
        # Step 2: Generate AI interpretation
        logger.info("  [2/4] Generating AI interpretation...")
        interpretation = ai_interpreter.interpret(descriptors)
        interpretation_dict = interpretation_to_dict(interpretation)
        
        logger.info(f"  → Abstract mode: {interpretation.is_abstract}")
        logger.info(f"  → Interpretation preview: {interpretation.interpretation[:100]}...")
        
        # Step 3: Generate artwork
        logger.info("  [3/4] Generating artwork...")
        image_data = generate_artwork(interpretation.art_prompt)
        
        # Step 4: Prepare response
        logger.info("  [4/4] Preparing response...")
        
        result = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "device_id": payload.get('device_id', 'unknown'),
            "motion_descriptors": descriptors_dict,
            "ai_interpretation": interpretation_dict,
            "generated_image": image_data,
            "path_data": positions.tolist() if positions is not None else []
        }
        
        # Store for frontend polling
        latest_result = result
        
        logger.info("Pipeline complete!")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error processing motion: {str(e)}", exc_info=True)
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@app.route('/latest_result', methods=['GET'])
def get_latest_result():
    """
    Get the latest processing result for frontend polling.
    """
    if latest_result:
            # Convert all numpy types to native Python types for JSON serialization
            import numpy as np
            def convert_np(obj):
                if isinstance(obj, dict):
                    return {k: convert_np(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_np(v) for v in obj]
                elif isinstance(obj, np.generic):
                    return obj.item()
                else:
                    return obj
            return jsonify(convert_np(latest_result))
    else:
        return jsonify({
            "status": "waiting",
            "message": "No motion data received yet"
        })


@app.route('/demo_motion', methods=['POST'])
def demo_motion():
    """
    Generate demo motion data for testing without hardware.
    
    Query parameters:
    - type: 'circular', 'linear', 'random', 'gentle', 'energetic'
    """
    import numpy as np
    
    motion_type = request.args.get('type', 'random')
    
    # Generate synthetic IMU data
    samples = generate_demo_samples(motion_type)
    
    # Create payload matching ESP8266 format
    payload = {
        "device_id": "demo_generator",
        "capture_duration_ms": 5000,
        "sample_rate_hz": 20,
        "sample_count": len(samples),
        "config": {
            "accel_range_g": 2,
            "gyro_range_dps": 250,
            "accel_sensitivity": 16384,
            "gyro_sensitivity": 131
        },
        "samples": samples
    }
    
    # Process through normal pipeline by making internal request
    # This ensures demo and real data go through identical processing
    
    global latest_result
    
    try:
        logger.info(f"Processing demo motion: {motion_type}")
        
        # Process motion
        descriptors, positions = motion_processor.process(payload)
        descriptors_dict = format_descriptors_for_debug(descriptors)
        
        # Generate interpretation
        interpretation = ai_interpreter.interpret(descriptors)
        interpretation_dict = interpretation_to_dict(interpretation)
        
        # Generate artwork
        image_data = generate_artwork(interpretation.art_prompt)
        
        result = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "device_id": "demo_generator",
            "motion_type": motion_type,
            "motion_descriptors": descriptors_dict,
            "ai_interpretation": interpretation_dict,
            "generated_image": image_data,
            "path_data": positions.tolist() if positions is not None else []
        }
        
        latest_result = result
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Demo error: {str(e)}", exc_info=True)
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "image_api_configured": not USE_PLACEHOLDER_IMAGES
    })


# ==================== IMAGE GENERATION ====================

def generate_artwork(prompt: str) -> str:
    """
    Generate artwork from the art prompt.
    
    Returns base64-encoded image or URL depending on API.
    Falls back to placeholder generation if no API configured.
    """
    if USE_PLACEHOLDER_IMAGES:
        return generate_placeholder_image(prompt)
    
    try:
        # Stability AI API example
        # Modify this for your preferred image generation API
        
        headers = {
            "Authorization": f"Bearer {IMAGE_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        body = {
            "text_prompts": [
                {
                    "text": prompt,
                    "weight": 1.0
                },
                {
                    "text": "blurry, low quality, text, watermark, signature",
                    "weight": -1.0
                }
            ],
            "cfg_scale": 7,
            "height": 1024,
            "width": 1024,
            "samples": 1,
            "steps": 30,
            "style_preset": "digital-art"
        }
        
        response = requests.post(
            IMAGE_API_URL,
            headers=headers,
            json=body,
            timeout=60
        )
        
        if response.status_code == 200:
            data = response.json()
            # Stability AI returns base64 in artifacts
            if "artifacts" in data and len(data["artifacts"]) > 0:
                return f"data:image/png;base64,{data['artifacts'][0]['base64']}"
        
        logger.warning(f"Image API returned {response.status_code}, using placeholder")
        return generate_placeholder_image(prompt)
        
    except Exception as e:
        logger.error(f"Image generation failed: {e}")
        return generate_placeholder_image(prompt)


def generate_placeholder_image(prompt: str) -> str:
    """
    Generate a placeholder image when no API is available.
    
    Uses SVG to create a visually interesting placeholder that
    incorporates elements from the prompt.
    """
    import hashlib
    import colorsys
    
    # Generate deterministic but varied colors from prompt
    hash_val = int(hashlib.md5(prompt.encode()).hexdigest()[:8], 16)
    
    # Generate color palette
    hue1 = (hash_val % 360) / 360
    hue2 = ((hash_val // 360) % 360) / 360
    
    # Convert to RGB hex
    r1, g1, b1 = colorsys.hls_to_rgb(hue1, 0.4, 0.7)
    r2, g2, b2 = colorsys.hls_to_rgb(hue2, 0.3, 0.6)
    
    color1 = f"#{int(r1*255):02x}{int(g1*255):02x}{int(b1*255):02x}"
    color2 = f"#{int(r2*255):02x}{int(g2*255):02x}{int(b2*255):02x}"
    
    # Generate SVG
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400">
  <defs>
    <linearGradient id="grad1" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:{color1};stop-opacity:1" />
      <stop offset="100%" style="stop-color:{color2};stop-opacity:1" />
    </linearGradient>
    <filter id="glow">
      <feGaussianBlur stdDeviation="3" result="coloredBlur"/>
      <feMerge>
        <feMergeNode in="coloredBlur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>
  
  <!-- Background -->
  <rect width="400" height="400" fill="#1a1a2e"/>
  
  <!-- Abstract shapes based on hash -->
  <circle cx="{100 + (hash_val % 200)}" cy="{100 + ((hash_val // 256) % 200)}" 
          r="{50 + (hash_val % 50)}" fill="url(#grad1)" opacity="0.6" filter="url(#glow)"/>
  
  <ellipse cx="{200 + ((hash_val // 1024) % 100)}" cy="{250}" 
           rx="{80 + ((hash_val // 2048) % 40)}" ry="{40 + ((hash_val // 4096) % 30)}" 
           fill="{color2}" opacity="0.4"/>
  
  <path d="M {50 + (hash_val % 100)} {300} 
           Q {200} {200 + ((hash_val // 512) % 100)} 
           {350 - (hash_val % 100)} {100 + ((hash_val // 128) % 100)}"
        stroke="{color1}" stroke-width="3" fill="none" opacity="0.7" filter="url(#glow)"/>
  
  <!-- Decorative elements -->
  <circle cx="50" cy="50" r="20" fill="{color1}" opacity="0.3"/>
  <circle cx="350" cy="350" r="30" fill="{color2}" opacity="0.3"/>
  
  <!-- Title area -->
  <rect x="20" y="360" width="360" height="30" fill="rgba(0,0,0,0.5)" rx="5"/>
  <text x="200" y="380" text-anchor="middle" fill="white" font-family="Arial" font-size="11">
    Air-to-Art: Placeholder (Configure IMAGE_API_KEY)
  </text>
</svg>'''
    
    # Encode SVG as data URI
    svg_encoded = base64.b64encode(svg.encode()).decode()
    return f"data:image/svg+xml;base64,{svg_encoded}"


# ==================== DEMO DATA GENERATION ====================

def generate_demo_samples(motion_type: str) -> list:
    """
    Generate synthetic IMU samples for testing.
    
    Types:
    - circular: Smooth circular motion
    - linear: Straight line motion
    - random: Random chaotic motion
    - gentle: Subtle, minimal motion
    - energetic: Fast, dynamic motion
    """
    import numpy as np
    
    n_samples = 100  # 5 seconds at 20Hz
    samples = []
    
    # Base noise level (simulates sensor noise)
    noise_level = 100  # LSB units
    
    # Gravity in raw units (assuming Z-up, ±2g range, 16384 LSB/g)
    gravity_z = 16384
    
    if motion_type == 'circular':
        # Circular motion in XY plane
        for i in range(n_samples):
            t = i / n_samples * 2 * np.pi * 2  # Two circles
            
            # Centripetal acceleration for circular motion
            radius = 0.3  # meters (arbitrary)
            omega = 2 * np.pi / 2.5  # 2.5 second period
            
            # a = -ω²r (centripetal)
            accel_magnitude = omega ** 2 * radius * 9.81  # m/s² -> need to convert to g
            
            ax = int(-np.cos(t) * accel_magnitude / 9.81 * 16384 + np.random.randn() * noise_level)
            ay = int(-np.sin(t) * accel_magnitude / 9.81 * 16384 + np.random.randn() * noise_level)
            az = int(gravity_z + np.random.randn() * noise_level)
            
            # Rotation around Z axis
            gx = int(np.random.randn() * noise_level * 0.5)
            gy = int(np.random.randn() * noise_level * 0.5)
            gz = int(omega * 131 + np.random.randn() * noise_level * 0.5)  # Constant rotation
            
            samples.append({"ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz})
    
    elif motion_type == 'linear':
        # Linear motion with acceleration then deceleration
        for i in range(n_samples):
            t = i / n_samples
            
            # Accelerate first half, decelerate second half
            if t < 0.5:
                accel = 0.5 * 9.81 * 16384 / 9.81  # 0.5g forward
            else:
                accel = -0.5 * 9.81 * 16384 / 9.81  # 0.5g backward
            
            ax = int(accel + np.random.randn() * noise_level)
            ay = int(np.random.randn() * noise_level)
            az = int(gravity_z + np.random.randn() * noise_level)
            
            gx = int(np.random.randn() * noise_level * 0.5)
            gy = int(np.random.randn() * noise_level * 0.5)
            gz = int(np.random.randn() * noise_level * 0.5)
            
            samples.append({"ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz})
    
    elif motion_type == 'energetic':
        # Fast, dynamic motion with bursts
        for i in range(n_samples):
            t = i / n_samples
            
            # Random bursts
            burst = np.sin(t * 20) * np.exp(-((t - 0.3) ** 2) / 0.1) + \
                    np.sin(t * 15) * np.exp(-((t - 0.7) ** 2) / 0.1)
            
            ax = int(burst * 8000 + np.random.randn() * noise_level * 2)
            ay = int(burst * 6000 * np.cos(t * 10) + np.random.randn() * noise_level * 2)
            az = int(gravity_z + burst * 3000 + np.random.randn() * noise_level)
            
            gx = int(burst * 500 + np.random.randn() * noise_level)
            gy = int(burst * 400 + np.random.randn() * noise_level)
            gz = int(burst * 300 + np.random.randn() * noise_level)
            
            samples.append({"ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz})
    
    elif motion_type == 'gentle':
        # Subtle, minimal motion
        for i in range(n_samples):
            t = i / n_samples
            
            # Very gentle sine wave
            gentle = np.sin(t * np.pi * 2) * 0.05  # 0.05g
            
            ax = int(gentle * 16384 + np.random.randn() * noise_level * 0.5)
            ay = int(gentle * 8000 * np.cos(t * np.pi) + np.random.randn() * noise_level * 0.5)
            az = int(gravity_z + np.random.randn() * noise_level * 0.5)
            
            gx = int(np.random.randn() * noise_level * 0.3)
            gy = int(np.random.randn() * noise_level * 0.3)
            gz = int(np.random.randn() * noise_level * 0.3)
            
            samples.append({"ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz})
    
    else:  # 'random' or default
        # Random chaotic motion
        for i in range(n_samples):
            # Random walk acceleration
            ax = int(np.random.randn() * 3000 + np.random.randn() * noise_level)
            ay = int(np.random.randn() * 3000 + np.random.randn() * noise_level)
            az = int(gravity_z + np.random.randn() * 2000 + np.random.randn() * noise_level)
            
            gx = int(np.random.randn() * 200)
            gy = int(np.random.randn() * 200)
            gz = int(np.random.randn() * 200)
            
            samples.append({"ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz})
    
    return samples


# ==================== MAIN ====================

if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("   Air-to-Art Sculptor - Backend Server")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Configuration:")
    logger.info(f"  Image API configured: {not USE_PLACEHOLDER_IMAGES}")
    if USE_PLACEHOLDER_IMAGES:
        logger.info("  (Set IMAGE_API_KEY environment variable for real image generation)")
    logger.info("")
    logger.info("Endpoints:")
    logger.info("  GET  /              - Web interface")
    logger.info("  POST /upload_motion - Receive motion data from ESP8266")
    logger.info("  GET  /latest_result - Get latest processing result")
    logger.info("  POST /demo_motion   - Generate demo motion (type=circular|linear|random|gentle|energetic)")
    logger.info("  GET  /health        - Health check")
    logger.info("")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
