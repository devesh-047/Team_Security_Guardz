/*
 * Air-to-Art Sculptor - ESP8266 Firmware
 * 
 * RESPONSIBILITY: Stream raw IMU data only. No filtering or interpretation on device.
 * 
 * Hardware:
 *   - ESP8266 (NodeMCU/Wemos D1 Mini)
 *   - MPU6050 via I2C (SDA: D2/GPIO4, SCL: D1/GPIO5)
 * 
 * Behavior:
 *   1. Connect to WiFi on boot
 *   2. Initialize MPU6050
 *   3. Capture 5 seconds of IMU data at ~20Hz (100 samples)
 *   4. HTTP POST raw JSON payload to backend /upload_motion
 *   5. Wait before next capture cycle
 * 
 * ENGINEERING DECISION: Raw data only - all processing happens on backend
 * This keeps firmware simple, updatable, and allows algorithm iteration without reflashing.
 */

#include <ESP8266WiFi.h>
#include <ESP8266HTTPClient.h>
#include <WiFiClient.h>
#include <Wire.h>
#include <ArduinoJson.h>

// ==================== CONFIGURATION ====================

// WiFi credentials - UPDATE THESE
const char* WIFI_SSID = "Galaxy A72 9AB3";
const char* WIFI_PASSWORD = "12345678";

// Backend server - UPDATE THIS
const char* BACKEND_URL = "http://192.168.166.235:5000/upload_motion";

// MPU6050 I2C address (default: 0x68, alternate: 0x69 if AD0 is HIGH)
const uint8_t MPU6050_ADDR = 0x68;

// Capture parameters
const unsigned long CAPTURE_DURATION_MS = 5000;  // 5 seconds
const unsigned long SAMPLE_INTERVAL_MS = 50;     // 20 Hz sample rate
const int EXPECTED_SAMPLES = CAPTURE_DURATION_MS / SAMPLE_INTERVAL_MS;  // ~100 samples

// Wait time between capture cycles
const unsigned long INTER_CAPTURE_DELAY_MS = 3000;  // 3 seconds

// ==================== MPU6050 REGISTERS ====================

// Power management
#define MPU6050_REG_PWR_MGMT_1   0x6B

// Accelerometer data registers (high byte first)
#define MPU6050_REG_ACCEL_XOUT_H 0x3B

// Gyroscope data registers (high byte first)
#define MPU6050_REG_GYRO_XOUT_H  0x43

// Configuration registers
#define MPU6050_REG_CONFIG       0x1A
#define MPU6050_REG_GYRO_CONFIG  0x1B
#define MPU6050_REG_ACCEL_CONFIG 0x1C

// ==================== DATA STRUCTURES ====================

/*
 * IMU Sample Structure
 * 
 * Raw 16-bit signed values directly from MPU6050 registers.
 * Unit conversion happens on backend to allow calibration adjustments.
 * 
 * Accelerometer: ±2g range (default) → 16384 LSB/g
 * Gyroscope: ±250°/s range (default) → 131 LSB/(°/s)
 */
struct IMUSample {
  int16_t ax;  // Raw accelerometer X
  int16_t ay;  // Raw accelerometer Y
  int16_t az;  // Raw accelerometer Z
  int16_t gx;  // Raw gyroscope X
  int16_t gy;  // Raw gyroscope Y
  int16_t gz;  // Raw gyroscope Z
};

// Sample buffer - allocated statically to avoid heap fragmentation
IMUSample samples[EXPECTED_SAMPLES + 10];  // Small buffer margin
int sampleCount = 0;

// Flag to track if capture has been completed (one-shot mode)
bool captureCompleted = false;

// ==================== FUNCTION DECLARATIONS ====================

void setupWiFi();
void setupMPU6050();
void writeMPU6050Register(uint8_t reg, uint8_t value);
uint8_t readMPU6050Register(uint8_t reg);
IMUSample readIMUSample();
void captureMotion();
bool sendToBackend();
void indicateStatus(int pattern);
void printCSV();

// ==================== SETUP ====================

void setup() {
  // Initialize serial for debugging
  Serial.begin(115200);
  delay(100);
  
  Serial.println();
  Serial.println("========================================");
  Serial.println("   Air-to-Art Sculptor - ESP8266");
  Serial.println("========================================");
  Serial.println();
  
  // Initialize built-in LED for status indication
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, HIGH);  // LED off (active low)
  
  // Initialize I2C
  // ESP8266 default I2C pins: SDA=GPIO4 (D2), SCL=GPIO5 (D1)
  Wire.begin();
  Wire.setClock(400000);  // 400kHz I2C fast mode
  
  Serial.println("[I2C] Initialized at 400kHz");
  
  Serial.println("[I2C] Scanning for devices...");
  byte deviceCount = 0;
  for (byte addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("[I2C] Found device at 0x%02X\n", addr);
      deviceCount++;
    }
  }
  if (deviceCount == 0) {
    Serial.println("[I2C] ERROR: No devices found! Check wiring.");
  }
  
  // Setup MPU6050
  setupMPU6050();
  
  // Connect to WiFi
  setupWiFi();
  
  Serial.println();
  Serial.println("[READY] System initialized");
  Serial.println("[INFO] Starting 5-second capture immediately after reset...");
  Serial.println("[INFO] Press RESET button to capture again.");
  delay(1000);
}

// ==================== MAIN LOOP ====================

void loop() {
  // One-shot mode: only capture once after reset
  if (captureCompleted) {
    // Do nothing - waiting for reset button to be pressed
    delay(1000);
    return;
  }
  
  Serial.println();
  Serial.println("----------------------------------------");
  Serial.println("[CAPTURE] Starting 5-second motion capture");
  Serial.println("----------------------------------------");
  
  // Visual indicator: LED on during capture
  digitalWrite(LED_BUILTIN, LOW);  // LED on
  
  // Capture motion data
  captureMotion();
  
  // Visual indicator: LED off, processing
  digitalWrite(LED_BUILTIN, HIGH);  // LED off
  
  Serial.printf("[CAPTURE] Complete. Collected %d samples\n", sampleCount);
  
  // Print data as CSV format to Serial
  Serial.println();
  Serial.println("[CSV] Printing captured data in CSV format...");
  Serial.println("[CSV] Copy the data below (between START and END markers):");
  Serial.println();
  printCSV();
  
  // Send data to backend
  Serial.println("[UPLOAD] Sending to backend...");
  
  bool success = sendToBackend();
  
  if (success) {
    Serial.println("[UPLOAD] Success!");
    // Blink LED rapidly to indicate success
    for (int i = 0; i < 5; i++) {
      digitalWrite(LED_BUILTIN, LOW);
      delay(100);
      digitalWrite(LED_BUILTIN, HIGH);
      delay(100);
    }
  } else {
    Serial.println("[UPLOAD] Failed!");
    // Slow blink to indicate failure
    for (int i = 0; i < 3; i++) {
      digitalWrite(LED_BUILTIN, LOW);
      delay(500);
      digitalWrite(LED_BUILTIN, HIGH);
      delay(500);
    }
  }
  
  // Mark capture as completed - won't run again until reset
  captureCompleted = true;
  
  Serial.println();
  Serial.println("========================================");
  Serial.println("[DONE] Capture complete. Press RESET to capture again.");
  Serial.println("========================================");
}

// ==================== WIFI SETUP ====================

void setupWiFi() {
  Serial.printf("[WiFi] Connecting to %s", WIFI_SSID);
  
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  
  // Wait for connection with timeout
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 60) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  
  Serial.println();
  
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("[WiFi] Connected!");
    Serial.printf("[WiFi] IP Address: %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("[WiFi] Connection FAILED!");
    Serial.println("[WiFi] Continuing anyway - will retry on upload");
  }
}

// ==================== MPU6050 SETUP ====================

/*
 * MPU6050 Initialization
 * 
 * Configuration choices:
 *   - Accelerometer: ±2g range for maximum sensitivity to hand movements
 *   - Gyroscope: ±250°/s range sufficient for hand rotation speeds
 *   - DLPF: ~20Hz bandwidth to reduce high-frequency noise at hardware level
 * 
 * ENGINEERING DECISION: We use conservative ranges for hand motion.
 * Hand movements rarely exceed ±2g acceleration or ±250°/s rotation.
 * This maximizes ADC resolution for the motion we care about.
 */
void setupMPU6050() {
  Serial.println("[MPU6050] Initializing...");
  
  // Wake up MPU6050 (it starts in sleep mode)
  // Write 0 to PWR_MGMT_1 to clear sleep bit
  writeMPU6050Register(MPU6050_REG_PWR_MGMT_1, 0x00);
  delay(100);  // Wait for sensor to stabilize
  
  // Configure Digital Low Pass Filter (DLPF)
  // DLPF_CFG = 4: Accel BW=20Hz, Gyro BW=20Hz
  // This reduces high-frequency noise from vibration
  writeMPU6050Register(MPU6050_REG_CONFIG, 0x04);
  
  // Configure Gyroscope: ±250°/s full scale range
  // FS_SEL = 0: 131 LSB/(°/s) sensitivity
  writeMPU6050Register(MPU6050_REG_GYRO_CONFIG, 0x00);
  
  // Configure Accelerometer: ±2g full scale range
  // AFS_SEL = 0: 16384 LSB/g sensitivity
  writeMPU6050Register(MPU6050_REG_ACCEL_CONFIG, 0x00);
  
  // Verify communication by reading WHO_AM_I register
  uint8_t whoami = readMPU6050Register(0x75);
  
  if (whoami == 0x68) {
    Serial.println("[MPU6050] Detected (WHO_AM_I = 0x68)");
  } else {
    Serial.printf("[MPU6050] WARNING: Unexpected WHO_AM_I = 0x%02X\n", whoami);
    Serial.println("[MPU6050] Continuing anyway - may have alternate sensor");
  }
  
  Serial.println("[MPU6050] Configuration:");
  Serial.println("  - Accelerometer: ±2g (16384 LSB/g)");
  Serial.println("  - Gyroscope: ±250°/s (131 LSB/(°/s))");
  Serial.println("  - DLPF: ~20Hz bandwidth");
}

// ==================== MPU6050 I2C FUNCTIONS ====================

void writeMPU6050Register(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission(true);
}

uint8_t readMPU6050Register(uint8_t reg) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  
  Wire.requestFrom(MPU6050_ADDR, (uint8_t)1, (uint8_t)true);
  return Wire.read();
}

/*
 * Read single IMU sample
 * 
 * Reads all 6 sensor values in one burst read for timing consistency.
 * MPU6050 stores data as big-endian 16-bit signed integers.
 */
IMUSample readIMUSample() {
  IMUSample sample;
  
  // Start burst read from accelerometer X high byte
  // Reading 14 bytes: ACCEL(6) + TEMP(2) + GYRO(6)
  // We skip the temperature bytes
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(MPU6050_REG_ACCEL_XOUT_H);
  Wire.endTransmission(false);
  
  Wire.requestFrom(MPU6050_ADDR, (uint8_t)14, (uint8_t)true);
  
  // Read accelerometer (big-endian)
  sample.ax = (Wire.read() << 8) | Wire.read();
  sample.ay = (Wire.read() << 8) | Wire.read();
  sample.az = (Wire.read() << 8) | Wire.read();
  
  // Skip temperature (2 bytes)
  Wire.read();
  Wire.read();
  
  // Read gyroscope (big-endian)
  sample.gx = (Wire.read() << 8) | Wire.read();
  sample.gy = (Wire.read() << 8) | Wire.read();
  sample.gz = (Wire.read() << 8) | Wire.read();
  
  return sample;
}

// ==================== MOTION CAPTURE ====================

/*
 * Capture 5 seconds of motion data
 * 
 * Uses millis() for timing to maintain consistent sample rate.
 * Non-blocking approach allows for future extensions (WiFi checks, etc.)
 */
void captureMotion() {
  sampleCount = 0;
  
  unsigned long captureStart = millis();
  unsigned long nextSampleTime = captureStart;
  
  Serial.println("[CAPTURE] Recording...");
  
  while (millis() - captureStart < CAPTURE_DURATION_MS) {
    // Check if it's time for next sample
    if (millis() >= nextSampleTime) {
      // Read IMU data
      if (sampleCount < EXPECTED_SAMPLES + 10) {
        samples[sampleCount] = readIMUSample();
        sampleCount++;
      }
      
      // Schedule next sample
      nextSampleTime += SAMPLE_INTERVAL_MS;
      
      // Progress indication every 20 samples (1 second)
      if (sampleCount % 20 == 0) {
        Serial.printf("[CAPTURE] %d samples collected...\n", sampleCount);
      }
    }
    
    // Small yield to prevent watchdog timeout
    yield();
  }
}

// ==================== DATA UPLOAD ====================

/*
 * Send captured motion data to backend
 * 
 * JSON Payload Structure:
 * {
 *   "device_id": "esp8266_001",
 *   "capture_duration_ms": 5000,
 *   "sample_rate_hz": 20,
 *   "sample_count": 100,
 *   "config": {
 *     "accel_range_g": 2,
 *     "gyro_range_dps": 250,
 *     "accel_sensitivity": 16384,
 *     "gyro_sensitivity": 131
 *   },
 *   "samples": [
 *     {"ax": 123, "ay": -456, "az": 16000, "gx": 10, "gy": -5, "gz": 2},
 *     ...
 *   ]
 * }
 * 
 * ENGINEERING DECISION: Include sensor configuration in payload
 * This allows backend to correctly convert raw values without assumptions.
 */
bool sendToBackend() {
  // Check WiFi connection
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[UPLOAD] WiFi not connected, attempting reconnect...");
    WiFi.reconnect();
    
    int attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 20) {
      delay(250);
      attempts++;
    }
    
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("[UPLOAD] WiFi reconnect failed!");
      return false;
    }
  }
  
  WiFiClient client;
  HTTPClient http;
  
  Serial.printf("[UPLOAD] Connecting to %s\n", BACKEND_URL);
  
  if (!http.begin(client, BACKEND_URL)) {
    Serial.println("[UPLOAD] HTTP begin failed!");
    return false;
  }
  
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(30000);  // 30 second timeout for large payload
  
  // Build JSON payload
  // Use streaming approach to avoid memory issues with large arrays
  String payload = "{";
  
  // Metadata
  payload += "\"device_id\":\"esp8266_001\",";
  payload += "\"capture_duration_ms\":5000,";
  payload += "\"sample_rate_hz\":20,";
  payload += "\"sample_count\":" + String(sampleCount) + ",";
  
  // Sensor configuration (critical for unit conversion on backend)
  payload += "\"config\":{";
  payload += "\"accel_range_g\":2,";
  payload += "\"gyro_range_dps\":250,";
  payload += "\"accel_sensitivity\":16384,";  // LSB/g
  payload += "\"gyro_sensitivity\":131";      // LSB/(°/s)
  payload += "},";
  
  // Sample array
  payload += "\"samples\":[";
  
  for (int i = 0; i < sampleCount; i++) {
    if (i > 0) payload += ",";
    
    payload += "{";
    payload += "\"ax\":" + String(samples[i].ax) + ",";
    payload += "\"ay\":" + String(samples[i].ay) + ",";
    payload += "\"az\":" + String(samples[i].az) + ",";
    payload += "\"gx\":" + String(samples[i].gx) + ",";
    payload += "\"gy\":" + String(samples[i].gy) + ",";
    payload += "\"gz\":" + String(samples[i].gz);
    payload += "}";
    
    // Yield periodically to prevent watchdog timeout
    if (i % 20 == 0) yield();
  }
  
  payload += "]}";
  
  Serial.printf("[UPLOAD] Payload size: %d bytes\n", payload.length());
  
  // Send HTTP POST
  int httpCode = http.POST(payload);
  
  if (httpCode > 0) {
    Serial.printf("[UPLOAD] HTTP response code: %d\n", httpCode);
    
    if (httpCode == HTTP_CODE_OK) {
      String response = http.getString();
      Serial.println("[UPLOAD] Response preview:");
      
      // Print first 500 chars of response
      if (response.length() > 500) {
        Serial.println(response.substring(0, 500) + "...");
      } else {
        Serial.println(response);
      }
      
      http.end();
      return true;
    }
  } else {
    Serial.printf("[UPLOAD] HTTP error: %s\n", http.errorToString(httpCode).c_str());
  }
  
  http.end();
  return false;
}

// ==================== CSV OUTPUT ====================

/*
 * Print captured samples in CSV format to Serial
 * 
 * Format: sample_number,ax,ay,az,gx,gy,gz
 * 
 * User can copy this from Serial Monitor and save as .csv file
 */
void printCSV() {
  Serial.println("===== CSV START =====");
  
  // Print CSV header
  Serial.println("sample,ax,ay,az,gx,gy,gz");
  
  // Print each sample as a CSV row
  for (int i = 0; i < sampleCount; i++) {
    Serial.printf("%d,%d,%d,%d,%d,%d,%d\n",
      i + 1,
      samples[i].ax,
      samples[i].ay,
      samples[i].az,
      samples[i].gx,
      samples[i].gy,
      samples[i].gz
    );
    
    // Yield periodically to prevent watchdog timeout
    if (i % 20 == 0) yield();
  }
  
  Serial.println("===== CSV END =====");
  Serial.println();
  Serial.printf("[CSV] Total rows: %d (plus header)\n", sampleCount);
}
