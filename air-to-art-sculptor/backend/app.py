"""
Flask Backend - Air-to-Art Sculptor (Hackathon Edition)

SIMPLIFIED pipeline:
    MPU6050 Data → Light Preprocessing → Gemini → Nano Banana → Frontend

NO complex trajectory reconstruction
NO deterministic shape detection
NO over-engineered arbitration

Just: Motion → AI → Art
"""

import os
import json
import logging
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.exceptions import ClientDisconnected, BadRequest
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Import simplified modules
from motion_processor import extract_motion_features, features_to_dict, MotionFeatures
from gemini_interpreter import GeminiInterpreter, interpretation_to_dict
from image_generator import ImageGenerator


# ==================== CONFIGURATION ====================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')

CORS(app)

# Initialize processors (singletons)
gemini = GeminiInterpreter()
image_gen = ImageGenerator()

# Latest result for frontend polling
latest_result = None


# ==================== HELPER FUNCTIONS ====================

def to_serializable(val):
    """Convert numpy types to native Python types."""
    if isinstance(val, np.integer):
        return int(val)
    elif isinstance(val, np.floating):
        return float(val)
    elif isinstance(val, np.ndarray):
        return val.tolist()
    elif isinstance(val, np.bool_):
        return bool(val)
    elif isinstance(val, dict):
        return {k: to_serializable(v) for k, v in val.items()}
    elif isinstance(val, (list, tuple)):
        return [to_serializable(v) for v in val]
    return val


# ==================== ROUTES ====================

@app.route('/')
def index():
    """Serve the main frontend."""
    return render_template('index.html')


@app.route('/upload_motion', methods=['POST'])
def upload_motion():
    """
    Main endpoint for ESP8266 motion data.
    
    Pipeline: Extract Features → Gemini Interpret → Generate Image
    """
    global latest_result
    
    try:
        # Handle client disconnection gracefully (common with ESP8266)
        try:
            # Get raw data first to handle potential disconnection
            raw_data = request.get_data(as_text=True)
            if not raw_data:
                return jsonify({"status": "error", "message": "Empty request body"}), 400
            payload = json.loads(raw_data)
        except (ClientDisconnected, BadRequest) as e:
            logger.warning(f"⚠️ Client disconnected during upload: {e}")
            return jsonify({"status": "error", "message": "Client disconnected"}), 400
        except json.JSONDecodeError as e:
            logger.warning(f"⚠️ Invalid JSON received: {e}")
            return jsonify({"status": "error", "message": "Invalid JSON"}), 400
        
        if not payload:
            return jsonify({"status": "error", "message": "No JSON payload"}), 400
        
        samples = payload.get('samples', [])
        if len(samples) < 5:
            return jsonify({"status": "error", "message": "Not enough samples"}), 400
        
        logger.info(f"📡 Received {len(samples)} samples from {payload.get('device_id', 'unknown')}")
        
        # Step 1: Extract motion features (LIGHT preprocessing)
        logger.info("  [1/3] Extracting motion features...")
        features = extract_motion_features(payload)
        
        logger.info(f"  → Energy: {features.energy_level}, Smoothness: {features.smoothness:.2f}")
        logger.info(f"  → Direction changes: {features.direction_changes}, Stationary: {features.is_stationary}")
        
        # Step 2: Gemini interpretation
        logger.info("  [2/3] Calling Gemini for interpretation...")
        interpretation = gemini.interpret(features)
        
        logger.info(f"  → Shape: {interpretation.interpreted_shape} "
                   f"(confidence: {interpretation.shape_confidence:.2f})")
        logger.info(f"  → Abstract: {interpretation.is_abstract}, Emotion: {interpretation.emotion}")
        
        # Step 3: Generate image
        logger.info("  [3/3] Generating artwork...")
        image_data = image_gen.generate(interpretation)
        
        logger.info("  ✓ Pipeline complete!")
        
        # Build response
        result = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "device_id": payload.get('device_id', 'unknown'),
            
            # Motion features
            "motion_features": features_to_dict(features),
            
            # Gemini interpretation
            "interpretation": interpretation_to_dict(interpretation),
            
            # Generated image
            "generated_image": image_data,
            
            # API status
            "gemini_available": gemini.is_available,
            "image_api_available": image_gen.is_available
        }
        
        latest_result = result
        return jsonify(to_serializable(result))
    
    except (ClientDisconnected, BadRequest) as e:
        logger.warning(f"⚠️ Client error: {e}")
        return jsonify({"status": "error", "message": "Client connection error"}), 400
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/latest_result', methods=['GET'])
def get_latest_result():
    """Get latest result for frontend polling."""
    if latest_result:
        return jsonify(to_serializable(latest_result))
    return jsonify({"status": "waiting", "message": "No motion data yet"})


@app.route('/demo_generate', methods=['POST'])
def demo_generate():
    """
    Demo Mode: Bypass fake MPU data and directly inject semantic values.
    
    Accepts:
        - shape: circle, line, polygon, wave, random
        - emotion: energetic, gentle, calm, chaotic, neutral
    
    Directly populates MotionFeatures with semantic values instead of
    physics-derived values, then feeds into existing Gemini pipeline.
    """
    global latest_result
    
    try:
        # Get shape and emotion from request
        data = request.get_json() or {}
        selected_shape = data.get('shape', 'circle').lower()
        selected_emotion = data.get('emotion', 'neutral').lower()
        
        logger.info(f"🎨 Demo generate: shape={selected_shape}, emotion={selected_emotion}")
        
        # Handle random shape
        if selected_shape == 'random':
            import random
            selected_shape = random.choice(['circle', 'line', 'polygon', 'wave'])
            logger.info(f"   → Random shape selected: {selected_shape}")
        
        # Map emotion to energy/smoothness values
        emotion_mappings = {
            'energetic': {'energy_level': 'high', 'smoothness': 0.4, 'color_intensity': 0.9, 'speed': 'fast'},
            'gentle': {'energy_level': 'low', 'smoothness': 0.9, 'color_intensity': 0.5, 'speed': 'slow'},
            'calm': {'energy_level': 'low', 'smoothness': 0.95, 'color_intensity': 0.4, 'speed': 'slow'},
            'chaotic': {'energy_level': 'high', 'smoothness': 0.2, 'color_intensity': 0.85, 'speed': 'fast'},
            'neutral': {'energy_level': 'medium', 'smoothness': 0.6, 'color_intensity': 0.6, 'speed': 'medium'}
        }
        
        emotion_values = emotion_mappings.get(selected_emotion, emotion_mappings['neutral'])
        
        # Create MotionFeatures directly with semantic values (bypass MPU simulation)
        features = MotionFeatures(
            energy_level=emotion_values['energy_level'],
            smoothness=emotion_values['smoothness'],
            direction_changes=2 if selected_shape == 'polygon' else (0 if selected_shape == 'circle' else 1),
            is_stationary=False,
            is_planar=True,
            shape_candidates=[{"shape": selected_shape, "score": 1.0}],
            shape_scores={selected_shape: 1.0}
        )
        
        logger.info(f"   → Features: energy={features.energy_level}, smoothness={features.smoothness:.2f}")
        logger.info(f"   → Shape candidate: {selected_shape} (score=1.0)")
        
        # Use existing Gemini pipeline (NO PROMPT CHANGES)
        interpretation = gemini.interpret(features)
        
        # Override emotion in interpretation to match user selection
        interpretation.emotion = selected_emotion
        interpretation.energy = emotion_values['energy_level']
        interpretation.speed = emotion_values['speed']
        
        logger.info(f"   → Gemini interpretation: {interpretation.interpreted_shape}")
        
        # Generate image using existing pipeline
        image_data = image_gen.generate(interpretation)
        
        logger.info("   ✓ Demo generation complete!")
        
        result = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "device_id": f"demo_{selected_shape}_{selected_emotion}",
            "demo_mode": True,
            "selected_shape": selected_shape,
            "selected_emotion": selected_emotion,
            "motion_features": features_to_dict(features),
            "interpretation": interpretation_to_dict(interpretation),
            "generated_image": image_data,
            "gemini_available": gemini.is_available,
            "image_api_available": image_gen.is_available
        }
        
        latest_result = result
        return jsonify(to_serializable(result))
        
    except Exception as e:
        logger.error(f"Demo generate error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/demo_motion', methods=['POST'])
def demo_motion():
    """Legacy demo motion endpoint - kept for backwards compatibility."""
    global latest_result
    
    motion_type = request.args.get('type', 'random')
    samples = generate_demo_samples(motion_type)
    
    payload = {
        "device_id": f"demo_{motion_type}",
        "sample_rate_hz": 20,
        "config": {
            "accel_sensitivity": 16384,
            "gyro_sensitivity": 131
        },
        "samples": samples
    }
    
    try:
        logger.info(f"🎮 Demo motion: {motion_type}")
        
        # Same pipeline as real data
        features = extract_motion_features(payload)
        interpretation = gemini.interpret(features)
        image_data = image_gen.generate(interpretation)
        
        result = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "device_id": f"demo_{motion_type}",
            "motion_type": motion_type,
            "motion_features": features_to_dict(features),
            "interpretation": interpretation_to_dict(interpretation),
            "generated_image": image_data,
            "gemini_available": gemini.is_available,
            "image_api_available": image_gen.is_available
        }
        
        latest_result = result
        return jsonify(to_serializable(result))
        
    except Exception as e:
        logger.error(f"Demo error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "gemini_available": gemini.is_available,
        "image_api_available": image_gen.is_available
    })


# ==================== DEMO DATA GENERATION ====================

def generate_demo_samples(motion_type: str, num_samples: int = 100):
    """
    Generate synthetic IMU samples for demo mode.
    
    Types: circular, linear, polygon, random, gentle, energetic, none
    """
    samples = []
    
    # Gravity baseline
    gravity = 16384  # 1g in raw units
    
    for i in range(num_samples):
        t = i / 20.0  # 20 Hz
        
        if motion_type == 'circular':
            # Smooth circular motion
            ax = int(np.sin(t * 2 * np.pi / 2) * 3000)
            ay = int(np.cos(t * 2 * np.pi / 2) * 3000)
            az = gravity + int(np.sin(t * 4 * np.pi) * 500)
            
        elif motion_type == 'polygon':
            # 5-segment motion with sharp turns
            segment = int((t / 5.0) * 5) % 5
            intensity = 2600
            if segment == 0:
                ax, ay = intensity, 0
            elif segment == 1:
                ax, ay = int(intensity * 0.6), int(intensity * 0.9)
            elif segment == 2:
                ax, ay = -intensity, int(intensity * 0.3)
            elif segment == 3:
                ax, ay = -int(intensity * 0.4), -intensity
            else:
                ax, ay = int(intensity * 0.8), -int(intensity * 0.6)
            az = gravity
            
        elif motion_type == 'linear':
            # Straight line motion
            ax = int(2000 * (1 - abs(t - 2.5) / 2.5))  # Ramp up then down
            ay = int(500 * np.sin(t))  # Small wobble
            az = gravity
            
        elif motion_type == 'energetic':
            # High energy chaotic motion
            ax = int(np.sin(t * 8) * 5000 + np.random.normal(0, 1000))
            ay = int(np.cos(t * 6) * 5000 + np.random.normal(0, 1000))
            az = gravity + int(np.sin(t * 10) * 2000)
            
        elif motion_type == 'gentle':
            # Slow, smooth motion
            ax = int(np.sin(t * 0.5) * 1000)
            ay = int(np.cos(t * 0.5) * 1000)
            az = gravity
            
        elif motion_type == 'none':
            # Minimal motion (stationary)
            ax = int(np.random.normal(0, 100))
            ay = int(np.random.normal(0, 100))
            az = gravity + int(np.random.normal(0, 50))
            
        else:  # random
            ax = int(np.random.normal(0, 2000))
            ay = int(np.random.normal(0, 2000))
            az = gravity + int(np.random.normal(0, 1000))
        
        # Add gyro data (less important for our use case)
        gx = int(np.random.normal(0, 50))
        gy = int(np.random.normal(0, 50))
        gz = int(np.random.normal(0, 50))
        
        samples.append({
            "ax": ax, "ay": ay, "az": az,
            "gx": gx, "gy": gy, "gz": gz
        })
    
    return samples


# ==================== MAIN ====================

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    print("\n" + "="*60)
    print("  AIR-TO-ART SCULPTOR - Hackathon Edition")
    print("="*60)
    #print(f"  Gemini API: {'✓ Available' if gemini.is_available else '✗ Not configured'}")
    print(f"  Image API:  {'✓ Available' if image_gen.is_available else '✗ Using placeholders'}")
    print("="*60)
    print(f"  Open http://localhost:{port} in your browser")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=port, debug=True)
