# Air-to-Art Sculptor

> Transform hand motion in the air into interpreted generative artwork using physics-based motion reconstruction and semantic AI interpretation.

**This is NOT gesture recognition. This is motion intent interpretation.**

![System Overview](docs/system-overview.png)

## Philosophy

- **Motion → Geometry → Descriptors → Language → Art**
- Same motion may produce different outputs (this is a feature)
- Physics informs meaning; AI interprets, not classifies
- Ambiguity generates abstract art, never failure
- AI reasoning is always visible and explainable

## System Architecture

```
┌─────────────────┐     HTTP POST      ┌─────────────────────────────────────────────┐
│   ESP8266       │ ──────────────────▶│              Flask Backend                  │
│   + MPU6050     │    Raw IMU Data    │                                             │
│                 │                    │  ┌─────────────┐  ┌──────────────────┐      │
│  5-sec capture  │                    │  │   Motion    │  │      AI          │      │
│  @ 20Hz         │                    │  │  Processor  │─▶│  Interpreter     │      │
└─────────────────┘                    │  │             │  │                  │      │
                                       │  │ • Filtering │  │ • Language Gen   │      │
                                       │  │ • Physics   │  │ • Prompt Gen     │      │
                                       │  │ • Features  │  │ • Image API      │      │
                                       │  └─────────────┘  └──────────────────┘      │
                                       │                            │                │
                                       └────────────────────────────┼────────────────┘
                                                                    │
                                                                    ▼
                                       ┌─────────────────────────────────────────────┐
                                       │              Web Frontend                    │
                                       │                                             │
                                       │  • Motion Status         • AI Interpretation│
                                       │  • Generated Artwork     • Art Prompt       │
                                       │  • Reasoning Chain       • Descriptors      │
                                       └─────────────────────────────────────────────┘
```

## Project Structure

```
air-to-art-sculptor/
├── firmware/
│   └── air_to_art_sculptor/
│       └── air_to_art_sculptor.ino    # ESP8266 Arduino firmware
│
├── backend/
│   ├── app.py                          # Flask application
│   ├── motion_processor.py             # Physics & signal processing
│   ├── ai_interpreter.py               # Semantic interpretation
│   ├── requirements.txt                # Python dependencies
│   ├── templates/
│   │   └── index.html                  # Main UI template
│   └── static/
│       ├── css/
│       │   └── style.css               # UI styling
│       └── js/
│           └── app.js                  # Frontend logic
│
└── README.md
```

## Hardware Requirements

### Components
- **ESP8266** (NodeMCU or Wemos D1 Mini)
- **MPU6050** 6-axis IMU (accelerometer + gyroscope)

### Wiring
| MPU6050 | ESP8266 |
|---------|---------|
| VCC     | 3.3V    |
| GND     | GND     |
| SDA     | D2 (GPIO4) |
| SCL     | D1 (GPIO5) |

## Software Setup

### 1. Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the server
python app.py
```

The server will start on `http://0.0.0.0:5000`

### 2. Firmware Setup

1. **Install Arduino IDE** with ESP8266 board support
   - Add to Board Manager URLs: `http://arduino.esp8266.com/stable/package_esp8266com_index.json`
   - Install "ESP8266 by ESP8266 Community" from Board Manager

2. **Install Required Libraries**
   - Wire (built-in)
   - ArduinoJson (install via Library Manager)
   - ESP8266WiFi (included with board package)
   - ESP8266HTTPClient (included with board package)

3. **Configure Firmware**
   
   Edit `firmware/air_to_art_sculptor/air_to_art_sculptor.ino`:
   ```cpp
   const char* WIFI_SSID = "YOUR_WIFI_SSID";
   const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
   const char* BACKEND_URL = "http://YOUR_COMPUTER_IP:5000/upload_motion";
   ```

4. **Upload to ESP8266**
   - Select your board (NodeMCU 1.0 or Wemos D1 Mini)
   - Select correct COM port
   - Upload

### 3. Image Generation API (Optional)

For real image generation, configure an API key:

```bash
# Stability AI
export IMAGE_API_KEY="your-stability-ai-key"
export IMAGE_API_URL="https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image"
```

Without an API key, the system generates placeholder SVG images.

## Usage

### With Hardware

1. Power on ESP8266 (it will connect to WiFi automatically)
2. Open `http://localhost:5000` in your browser
3. Hold the device and make a motion for 5 seconds
4. Watch the AI interpret your motion and generate artwork

### Demo Mode (No Hardware)

1. Start the backend: `python app.py`
2. Open `http://localhost:5000`
3. Click any demo button:
   - **Circular**: Smooth rotational motion
   - **Linear**: Straight directional motion
   - **Energetic**: Fast, dynamic bursts
   - **Gentle**: Subtle, minimal motion
   - **Random**: Chaotic patterns

## How It Works

### 1. Motion Capture (Firmware)

The ESP8266 captures 5 seconds of IMU data at 20Hz:
- Raw accelerometer (ax, ay, az)
- Raw gyroscope (gx, gy, gz)

Data is sent as JSON to the backend. **No processing on device** - this keeps firmware simple and allows algorithm iteration.

### 2. Noise Filtering (Backend)

**A. Unit Conversion**
```
Accelerometer: raw → g → m/s² (16384 LSB/g for ±2g range)
Gyroscope: raw → °/s → rad/s (131 LSB/(°/s) for ±250°/s range)
```

**B. Gravity Removal**
```python
# Exponential low-pass filter (α=0.1)
gravity = α * current_accel + (1-α) * previous_gravity
linear_accel = measured_accel - gravity
```
*Why α=0.1?* Time constant τ ≈ 0.5s allows gravity tracking while ignoring brief hand motions.

**C. Temporal Smoothing**
```python
# 3-sample moving average at 20Hz = 150ms smoothing window
# Matches human reaction time, preserves intentional motion
smoothed = uniform_filter1d(accel, size=3)
```

**D. Drift Control**
```python
# Velocity damping (0.98 per sample)
velocity *= 0.98

# Zero-velocity update when stationary
if accel_magnitude < threshold:
    velocity *= 0.8
```
*Why 0.98?* Velocity halves in ~1.7 seconds, matching typical gesture duration.

### 3. Physics Reconstruction

```
acceleration → velocity → position (trapezoidal integration)
↓
Normalize scale, center at origin
↓
PCA for dimensionality detection (linear/planar/volumetric)
```

### 4. Feature Extraction

Continuous descriptors (NOT discrete labels):
- **Path Geometry**: length, displacement, efficiency, bounding box
- **Curvature**: mean, max, variance
- **Closure**: open vs closed (0-1 ratio)
- **Direction Changes**: count, intensity
- **Speed Profile**: mean, max, variance, acceleration
- **Energy**: total kinetic, burst count
- **Smoothness**: score (0=jerky, 1=smooth), jerk magnitude
- **Symmetry**: approximate score
- **Dimensionality**: 1=linear, 2=planar, 3=volumetric
- **Rhythm**: regularity score

### 5. AI Interpretation

Descriptors are converted to natural language:

```
"The motion is flowing and cyclical with highly curved trajectories. 
The energy feels dynamic. There's a rhythmic quality to the movement. 
Overall, the motion expresses something celebratory and playful."
```

Then to an art prompt:

```
"abstract expressionist digital artwork, color palette of deep crimson 
and golden yellow, featuring swirling forms and spirals, radiant 
luminous atmosphere with upward energy, flowing organic brushstrokes, 
rhythmic repeating visual motifs, highly detailed, professional quality"
```

### 6. Art Generation

The prompt is sent to an image generation API (Stability AI, DALL-E, etc.) or generates a placeholder SVG.

## API Reference

### POST /upload_motion

Receive motion data from ESP8266.

**Request:**
```json
{
  "device_id": "esp8266_001",
  "capture_duration_ms": 5000,
  "sample_rate_hz": 20,
  "sample_count": 100,
  "config": {
    "accel_sensitivity": 16384,
    "gyro_sensitivity": 131
  },
  "samples": [
    {"ax": 123, "ay": -456, "az": 16384, "gx": 10, "gy": -5, "gz": 2},
    ...
  ]
}
```

**Response:**
```json
{
  "status": "success",
  "timestamp": "2026-01-22T10:30:00",
  "motion_descriptors": { ... },
  "ai_interpretation": {
    "interpretation": "The motion is...",
    "art_prompt": "abstract expressionist...",
    "confidence": 0.85,
    "is_abstract": false,
    "reasoning_chain": "..."
  },
  "generated_image": "data:image/png;base64,..."
}
```

### POST /demo_motion?type={type}

Generate demo motion data.

Types: `circular`, `linear`, `energetic`, `gentle`, `random`

### GET /latest_result

Get the most recent processing result.

### GET /health

Health check endpoint.

## Failure Handling

- **Low confidence motion** → Abstract art mode
- **Insufficient samples** → Graceful error message
- **Image API failure** → SVG placeholder generation
- **Network issues** → Automatic retry

**The system NEVER outputs "unknown gesture" or crashes. Every motion produces meaningful art.**

## Configuration

### Firmware (`air_to_art_sculptor.ino`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CAPTURE_DURATION_MS` | 5000 | Capture window |
| `SAMPLE_INTERVAL_MS` | 50 | Sample rate (20Hz) |
| `INTER_CAPTURE_DELAY_MS` | 3000 | Wait between captures |

### Backend (`motion_processor.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gravity_alpha` | 0.1 | Gravity filter constant |
| `smoothing_window` | 3 | Moving average window |
| `velocity_damping` | 0.98 | Drift control factor |
| `zero_velocity_threshold` | 0.3 | Stationary detection (m/s²) |

## Troubleshooting

### ESP8266 Issues

**"WiFi Connection Failed"**
- Verify SSID and password
- Ensure 2.4GHz network (ESP8266 doesn't support 5GHz)
- Check serial monitor for debug output

**"MPU6050 Not Detected"**
- Verify I2C wiring (SDA/SCL not swapped)
- Check MPU6050 address (0x68 default, 0x69 if AD0 is HIGH)
- Ensure 3.3V power (not 5V on VCC)

### Backend Issues

**"Module not found"**
- Ensure virtual environment is activated
- Run `pip install -r requirements.txt`

**"Image generation failed"**
- Check IMAGE_API_KEY is set
- System will fall back to SVG placeholders

### General

**"Results look similar"**
- This is expected! The system has intentional randomness
- Try more varied motion types
- Check motion confidence in UI

## License

MIT License - See LICENSE file

## Acknowledgments

- MPU6050 library documentation
- Stability AI for image generation API
- Flask team for the excellent web framework

---

**Remember: This is motion INTENT interpretation, not gesture recognition.**
