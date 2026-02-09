# 🎨 Air-to-Art Sculptor - Gemini Hackathon Guide

> Transform hand movements into AI-generated art using Google Gemini and Nano Banana.

---

## 📌 System Overview

Air-to-Art Sculptor captures motion data from an MPU6050 sensor, interprets the user's intent using **Google Gemini AI**, and generates artwork using **Nano Banana** (or placeholder images).

This is a **hackathon demo** - clean, simple, and impressive.

---

## 🏗️ Architecture

```
┌─────────────────┐
│   MPU6050 +     │
│   ESP8266       │
│   (Hardware)    │
└────────┬────────┘
         │ HTTP POST /upload_motion
         ▼
┌─────────────────────────────────────────────────────────┐
│                    FLASK BACKEND                        │
│                                                         │
│  ┌─────────────┐   ┌──────────────┐   ┌─────────────┐  │
│  │   Motion    │   │   Gemini     │   │   Image     │  │
│  │  Features   │──▶│ Interpreter  │──▶│  Generator  │  │
│  │  Extractor  │   │   (AI)       │   │(Nano Banana)│  │
│  └─────────────┘   └──────────────┘   └─────────────┘  │
│                                                         │
│  • Light preprocessing only                             │
│  • NO trajectory reconstruction                         │
│  • NO deterministic shape detection                     │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│    Frontend     │
│  • Gemini       │
│    reasoning    │
│  • Generated    │
│    artwork      │
└─────────────────┘
```

---

## 🔄 How Motion → Art Works

### Step 1: Motion Capture
- ESP8266 + MPU6050 captures accelerometer data at ~20 Hz
- Data sent via HTTP POST to `/upload_motion`

### Step 2: Feature Extraction (Light Preprocessing)
Extracts only high-level features:
- **Duration** - How long the motion lasted
- **Speed** - Average and max movement intensity
- **Direction Changes** - Number of sharp turns
- **Closure Ratio** - Did motion return to start? (0 = closed, 1 = open)
- **Smoothness** - Jerky vs fluid motion
- **Energy Level** - low / medium / high

**NO** trajectory reconstruction, **NO** complex math!

### Step 3: Gemini Interpretation
Gemini receives motion summary and:
- **Interprets shape** (if confident): circle, square, triangle, line, etc.
- **Assesses style**: speed, energy, emotion
- **Provides reasoning**: Why it interpreted the motion this way
- **Generates art prompt**: Detailed prompt for image generation

**Output format:**
```json
{
    "interpreted_shape": "square",
    "shape_confidence": 0.85,
    "motion_style": {
        "speed": "medium",
        "energy": "high",
        "emotion": "assertive"
    },
    "reasoning": "Four distinct direction changes with planar motion...",
    "art_prompt": "A bold square shape, assertive motion, high energy..."
}
```

### Step 4: Image Generation
- If Gemini is **confident** (≥60%): Generate shape-aware art
- If Gemini is **uncertain**: Generate abstract art

Uses **Nano Banana API** for image generation, with SVG placeholder fallback.

### Step 5: Display
Frontend shows:
- Detected shape (or "unknown")
- Confidence meter
- Gemini's reasoning
- Motion style tags
- Generated artwork

---

## 🔑 API Key Setup

### Google Gemini API Key

1. **Go to Google AI Studio**
   - Visit: https://makersuite.google.com/app/apikey
   - Or: https://aistudio.google.com/app/apikey

2. **Create API Key**
   - Click "Create API Key"
   - Select a Google Cloud project (or create one)
   - Copy the generated key

3. **Set Environment Variable**

   **Windows (PowerShell):**
   ```powershell
   $env:GEMINI_API_KEY = "your-api-key-here"
   ```

   **Windows (CMD):**
   ```cmd
   set GEMINI_API_KEY=your-api-key-here
   ```

   **Linux/macOS:**
   ```bash
   export GEMINI_API_KEY="your-api-key-here"
   ```

4. **Or use .env file**
   
   Create `backend/.env`:
   ```
   GEMINI_API_KEY=your-api-key-here
   ```

### Nano Banana API Key (Optional)

If you have a Nano Banana API key for image generation:

```bash
export BANANA_API_KEY="your-banana-key"
export BANANA_API_URL="https://api.nanobanana.com/v1/generate"
```

Without this, the system uses beautiful SVG placeholder images.

---

## 🚀 How to Run

### 1. Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Set API Keys

```bash
# Required for AI interpretation
export GEMINI_API_KEY="your-gemini-key"

# Optional for real image generation
export BANANA_API_KEY="your-banana-key"
```

### 3. Run the Server

```bash
# Use the simplified hackathon version
python app_simple.py
```

### 4. Open in Browser

```
http://localhost:5000
```

### 5. Test Demo Modes

Click demo buttons to test different motion types:
- ⭕ **Circle** - Smooth circular motion
- ⬜ **Square** - Four corners with direction changes
- 🔺 **Triangle** - Three-point motion
- ➡️ **Line** - Straight linear movement
- ⚡ **Energetic** - High-energy chaotic motion
- 🌊 **Gentle** - Slow, smooth movement
- 🎲 **Random** - Unpredictable motion
- ✋ **No Motion** - Minimal/stationary

---

## ⚠️ Known Limitations

### Honest Caveats

1. **Shape detection is AI-based, not deterministic**
   - Gemini may not always correctly identify shapes
   - Confidence scores reflect uncertainty

2. **IMU data is noisy**
   - MPU6050 accelerometer has drift
   - Complex shapes may be hard to recognize

3. **No trajectory visualization**
   - We don't render the drawn path
   - Focus is on AI interpretation, not geometry

4. **Image generation latency**
   - Gemini + image API calls take a few seconds
   - Placeholder SVGs are instant fallback

5. **API rate limits**
   - Gemini has free tier rate limits
   - Heavy testing may hit quota

### What's NOT Included

- ❌ Complex trajectory reconstruction
- ❌ Deterministic shape fitting algorithms
- ❌ 3D path rendering
- ❌ Real-time streaming (batch processing only)

---

## 🎯 Hackathon Pitch Summary

### The Problem
Drawing in the air is intuitive, but translating that motion into art is hard.

### The Solution
**Air-to-Art Sculptor** uses Google Gemini to understand what you're trying to draw, then generates beautiful artwork that captures your intent.

### Key Features
- 🧠 **AI-Powered Interpretation** - Gemini understands motion intent
- 🎨 **Instant Art Generation** - Your motion becomes art in seconds
- 💬 **Transparent Reasoning** - See why the AI interpreted your motion
- 🔌 **Simple Hardware** - Just ESP8266 + MPU6050

### Tech Stack
- **Frontend**: Vanilla HTML/CSS/JS
- **Backend**: Python Flask
- **AI**: Google Gemini 1.5 Flash
- **Images**: Nano Banana / SVG Placeholders
- **Hardware**: ESP8266 + MPU6050

### Demo Flow
1. Wave your hand holding the sensor
2. Watch Gemini interpret your motion
3. See instant AI-generated art
4. Read the AI's reasoning

---

## 📁 File Structure

```
air-to-art-sculptor/
├── backend/
│   ├── app_simple.py          # ✅ Main Flask app (HACKATHON)
│   ├── motion_features.py     # ✅ Light motion preprocessing
│   ├── gemini_interpreter.py  # ✅ Gemini AI integration
│   ├── image_generator.py     # ✅ Nano Banana / SVG placeholders
│   ├── requirements.txt       # ✅ Python dependencies
│   ├── templates/
│   │   └── index_simple.html  # ✅ Clean hackathon UI
│   │
│   │ # DEPRECATED (kept for reference)
│   ├── app.py                 # Old complex pipeline
│   ├── motion_processor.py    # Over-engineered processing
│   ├── shape_detector.py      # Deterministic shape detection
│   ├── trajectory.py          # Trajectory reconstruction
│   ├── arbitration.py         # Complex arbitration logic
│   └── ai_interpreter.py      # Old AI interpreter
│
└── firmware/
    └── air_to_art_sculptor/
        └── src/
            └── main.cpp       # ESP8266 firmware (unchanged)
```

---

## ✅ Validation Checklist

| Scenario | Expected Behavior | Status |
|----------|-------------------|--------|
| No motion | Abstract art + "unknown" shape | ✅ |
| Simple line | Line detected (if confident) | ✅ |
| Square motion | Square detected (if confident) | ✅ |
| Circle motion | Circle detected (if confident) | ✅ |
| Noisy motion | Abstract art + explanation | ✅ |
| Gemini uncertain | Shows "unknown" + reasoning | ✅ |
| No API keys | Fallback to placeholders | ✅ |

---

## 🏆 Credits

- **Google Gemini** - AI interpretation engine
- **Nano Banana** - Image generation API
- **ESP8266 + MPU6050** - Motion capture hardware

---

*Made for Gemini Hackathon 2026*
