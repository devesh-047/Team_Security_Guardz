/*
 * Air-to-Art Sculptor - ESP8266 Firmware
 * 
 * UPGRADED with noise filtering:
 * - Oversampling (4x) with averaging
 * - Median filter for outlier rejection
 * - Motion detection (skip stationary periods)
 * - Optimized DLPF settings
 * 
 * Hardware:
 *   - ESP8266 (NodeMCU/Wemos D1 Mini)
 *   - MPU6050 via I2C (SDA: D2/GPIO4, SCL: D1/GPIO5)
 */

#include <ESP8266WiFi.h>
#include <ESP8266HTTPClient.h>
#include <WiFiClient.h>
#include <WiFiClientSecure.h>
#include <Wire.h>
#include <ArduinoJson.h>

// ==================== CONFIGURATION ====================

const char* WIFI_SSID = "Nothing";
const char* WIFI_PASSWORD = "Nothing123";

// Backend server - UPDATE THIS (set to host LAN IP)
const char* BACKEND_URL = "https://ai-based-air-to-art-sculptor-production.up.railway.app/upload_motion";

const uint8_t MPU6050_ADDR = 0x68;

// Capture parameters
const unsigned long CAPTURE_DURATION_MS = 5000;  // 5 seconds
const unsigned long SAMPLE_INTERVAL_MS = 50;     // 20 Hz output rate
const int EXPECTED_SAMPLES = CAPTURE_DURATION_MS / SAMPLE_INTERVAL_MS;

// === NOISE FILTERING PARAMETERS ===
const int OVERSAMPLE_COUNT = 4;          // Read 4x and average
const int MEDIAN_WINDOW_SIZE = 3;        // Median filter window
const int16_t MOTION_THRESHOLD = 800;    // ~0.05g threshold for motion detection
const int16_t NOISE_FLOOR = 150;         // Values below this are noise (clamp to 0)

const unsigned long INTER_CAPTURE_DELAY_MS = 3000;

// ==================== MPU6050 REGISTERS ====================

#define MPU6050_REG_PWR_MGMT_1   0x6B
#define MPU6050_REG_ACCEL_XOUT_H 0x3B
#define MPU6050_REG_GYRO_XOUT_H  0x43
#define MPU6050_REG_CONFIG       0x1A
#define MPU6050_REG_GYRO_CONFIG  0x1B
#define MPU6050_REG_ACCEL_CONFIG 0x1C
#define MPU6050_REG_SMPLRT_DIV   0x19

// ==================== DATA STRUCTURES ====================

struct IMUSample {
  int16_t ax, ay, az;
  int16_t gx, gy, gz;
};

// Sample buffer
IMUSample samples[EXPECTED_SAMPLES + 10];
int sampleCount = 0;
bool captureCompleted = false;

// Calibration offsets (computed at startup)
int16_t accel_offset_x = 0;
int16_t accel_offset_y = 0;
int16_t accel_offset_z = 0;
int16_t gyro_offset_x = 0;
int16_t gyro_offset_y = 0;
int16_t gyro_offset_z = 0;

// Median filter buffers
int16_t ax_buffer[MEDIAN_WINDOW_SIZE];
int16_t ay_buffer[MEDIAN_WINDOW_SIZE];
int16_t az_buffer[MEDIAN_WINDOW_SIZE];
int median_index = 0;

// ==================== FUNCTION DECLARATIONS ====================

void setupWiFi();
void setupMPU6050();
void calibrateSensor();
void writeMPU6050Register(uint8_t reg, uint8_t value);
uint8_t readMPU6050Register(uint8_t reg);
IMUSample readIMURaw();
IMUSample readIMUFiltered();
int16_t median3(int16_t a, int16_t b, int16_t c);
int16_t clampNoise(int16_t value);
void captureMotion();
bool sendToBackend();
void printCSV();

// ==================== SETUP ====================

void setup() {
  Serial.begin(115200);
  delay(100);
  
  Serial.println();
  Serial.println("========================================");
  Serial.println("   Air-to-Art Sculptor - ESP8266");
  Serial.println("   Enhanced Noise Filtering v2.0");
  Serial.println("========================================");
  Serial.println();
  
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, HIGH);
  
  Wire.begin();
  Wire.setClock(400000);
  
  Serial.println("[I2C] Scanning for devices...");
  byte deviceCount = 0;
  for (byte addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("[I2C] Found device at 0x%02X\n", addr);
      deviceCount++;
    }
  }
  
  setupMPU6050();
  
  // Calibrate sensor (IMPORTANT: device must be stationary!)
  Serial.println();
  Serial.println("[CALIBRATION] Keep device STILL for 2 seconds...");
  delay(500);
  calibrateSensor();
  
  setupWiFi();
  
  Serial.println();
  Serial.println("[READY] System initialized with noise filtering");
  Serial.println("[INFO] Filtering: 4x oversampling + median filter + noise floor");
  Serial.println("[INFO] Press RESET button to capture.");
  delay(1000);
}

// ==================== MAIN LOOP ====================

void loop() {
  if (captureCompleted) {
    delay(1000);
    return;
  }
  
  Serial.println();
  Serial.println("----------------------------------------");
  Serial.println("[CAPTURE] Starting filtered motion capture");
  Serial.println("----------------------------------------");
  
  digitalWrite(LED_BUILTIN, LOW);
  captureMotion();
  digitalWrite(LED_BUILTIN, HIGH);
  
  Serial.printf("[CAPTURE] Complete. Collected %d samples\n", sampleCount);
  
  printCSV();
  
  Serial.println("[UPLOAD] Sending to backend...");
  bool success = sendToBackend();
  
  if (success) {
    Serial.println("[UPLOAD] Success!");
    for (int i = 0; i < 5; i++) {
      digitalWrite(LED_BUILTIN, LOW);
      delay(100);
      digitalWrite(LED_BUILTIN, HIGH);
      delay(100);
    }
  } else {
    Serial.println("[UPLOAD] Failed!");
    for (int i = 0; i < 3; i++) {
      digitalWrite(LED_BUILTIN, LOW);
      delay(500);
      digitalWrite(LED_BUILTIN, HIGH);
      delay(500);
    }
  }
  
  captureCompleted = true;
  
  Serial.println();
  Serial.println("========================================");
  Serial.println("[DONE] Press RESET to capture again.");
  Serial.println("========================================");
}

// ==================== MPU6050 SETUP ====================

void setupMPU6050() {
  Serial.println("[MPU6050] Initializing with optimized settings...");
  
  // Wake up
  writeMPU6050Register(MPU6050_REG_PWR_MGMT_1, 0x00);
  delay(100);
  
  // Set sample rate divider
  // Sample Rate = 1kHz / (1 + SMPLRT_DIV)
  // For 100Hz internal rate: SMPLRT_DIV = 9
  writeMPU6050Register(MPU6050_REG_SMPLRT_DIV, 9);
  
  // Configure DLPF (Digital Low Pass Filter)
  // DLPF_CFG = 3: Accel BW=44Hz, Gyro BW=42Hz, Delay=4.9ms
  // This is better for hand motion (less aggressive than 20Hz)
  writeMPU6050Register(MPU6050_REG_CONFIG, 0x03);
  
  // Gyroscope: ±250°/s
  writeMPU6050Register(MPU6050_REG_GYRO_CONFIG, 0x00);
  
  // Accelerometer: ±2g
  writeMPU6050Register(MPU6050_REG_ACCEL_CONFIG, 0x00);
  
  uint8_t whoami = readMPU6050Register(0x75);
  Serial.printf("[MPU6050] WHO_AM_I = 0x%02X %s\n", 
    whoami, (whoami == 0x68) ? "(OK)" : "(unexpected)");
  
  Serial.println("[MPU6050] Configuration:");
  Serial.println("  - Sample rate: 100Hz internal");
  Serial.println("  - DLPF: 44Hz bandwidth (optimized for hand motion)");
  Serial.println("  - Accelerometer: ±2g");
  Serial.println("  - Gyroscope: ±250°/s");
}

// ==================== SENSOR CALIBRATION ====================

/*
 * Calibrate sensor offsets
 * 
 * MUST be called with device stationary!
 * Computes average offset over 50 samples to subtract from readings.
 */
void calibrateSensor() {
  Serial.println("[CALIBRATION] Measuring offsets...");
  
  long sum_ax = 0, sum_ay = 0, sum_az = 0;
  long sum_gx = 0, sum_gy = 0, sum_gz = 0;
  
  const int CAL_SAMPLES = 50;
  
  for (int i = 0; i < CAL_SAMPLES; i++) {
    IMUSample s = readIMURaw();
    sum_ax += s.ax;
    sum_ay += s.ay;
    sum_az += s.az;
    sum_gx += s.gx;
    sum_gy += s.gy;
    sum_gz += s.gz;
    delay(20);
    
    if (i % 10 == 0) Serial.print(".");
  }
  Serial.println();
  
  // Compute offsets (what to subtract to get zero when stationary)
  accel_offset_x = sum_ax / CAL_SAMPLES;
  accel_offset_y = sum_ay / CAL_SAMPLES;
  // Z offset: subtract 1g (16384) since gravity points down
  accel_offset_z = (sum_az / CAL_SAMPLES) - 16384;
  
  gyro_offset_x = sum_gx / CAL_SAMPLES;
  gyro_offset_y = sum_gy / CAL_SAMPLES;
  gyro_offset_z = sum_gz / CAL_SAMPLES;
  
  Serial.println("[CALIBRATION] Offsets computed:");
  Serial.printf("  Accel: X=%d, Y=%d, Z=%d\n", 
    accel_offset_x, accel_offset_y, accel_offset_z);
  Serial.printf("  Gyro:  X=%d, Y=%d, Z=%d\n", 
    gyro_offset_x, gyro_offset_y, gyro_offset_z);
  
  // Initialize median filter buffers
  for (int i = 0; i < MEDIAN_WINDOW_SIZE; i++) {
    ax_buffer[i] = 0;
    ay_buffer[i] = 0;
    az_buffer[i] = 0;
  }
}

// ==================== I2C FUNCTIONS ====================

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
 * Read raw IMU sample (single read, no filtering)
 */
IMUSample readIMURaw() {
  IMUSample sample;
  
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(MPU6050_REG_ACCEL_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU6050_ADDR, (uint8_t)14, (uint8_t)true);
  
  sample.ax = (Wire.read() << 8) | Wire.read();
  sample.ay = (Wire.read() << 8) | Wire.read();
  sample.az = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();  // Skip temperature
  sample.gx = (Wire.read() << 8) | Wire.read();
  sample.gy = (Wire.read() << 8) | Wire.read();
  sample.gz = (Wire.read() << 8) | Wire.read();
  
  return sample;
}

// ==================== NOISE FILTERING ====================

/*
 * Median of 3 values - removes outliers/spikes
 */
int16_t median3(int16_t a, int16_t b, int16_t c) {
  if ((a >= b && a <= c) || (a >= c && a <= b)) return a;
  if ((b >= a && b <= c) || (b >= c && b <= a)) return b;
  return c;
}

/*
 * Clamp small values to zero (noise floor)
 */
int16_t clampNoise(int16_t value) {
  if (abs(value) < NOISE_FLOOR) return 0;
  return value;
}

/*
 * Read IMU with full filtering pipeline:
 * 1. Oversample 4x and average
 * 2. Subtract calibration offsets
 * 3. Apply median filter
 * 4. Clamp noise floor
 */
IMUSample readIMUFiltered() {
  // === STEP 1: Oversample and average ===
  long sum_ax = 0, sum_ay = 0, sum_az = 0;
  long sum_gx = 0, sum_gy = 0, sum_gz = 0;
  
  for (int i = 0; i < OVERSAMPLE_COUNT; i++) {
    IMUSample raw = readIMURaw();
    sum_ax += raw.ax;
    sum_ay += raw.ay;
    sum_az += raw.az;
    sum_gx += raw.gx;
    sum_gy += raw.gy;
    sum_gz += raw.gz;
    delayMicroseconds(500);  // Small delay between reads
  }
  
  int16_t avg_ax = sum_ax / OVERSAMPLE_COUNT;
  int16_t avg_ay = sum_ay / OVERSAMPLE_COUNT;
  int16_t avg_az = sum_az / OVERSAMPLE_COUNT;
  int16_t avg_gx = sum_gx / OVERSAMPLE_COUNT;
  int16_t avg_gy = sum_gy / OVERSAMPLE_COUNT;
  int16_t avg_gz = sum_gz / OVERSAMPLE_COUNT;
  
  // === STEP 2: Subtract calibration offsets ===
  avg_ax -= accel_offset_x;
  avg_ay -= accel_offset_y;
  avg_az -= accel_offset_z;
  avg_gx -= gyro_offset_x;
  avg_gy -= gyro_offset_y;
  avg_gz -= gyro_offset_z;
  
  // === STEP 3: Median filter (for accelerometer only) ===
  // Update circular buffer
  ax_buffer[median_index] = avg_ax;
  ay_buffer[median_index] = avg_ay;
  az_buffer[median_index] = avg_az;
  median_index = (median_index + 1) % MEDIAN_WINDOW_SIZE;
  
  // Apply median
  int16_t med_ax = median3(ax_buffer[0], ax_buffer[1], ax_buffer[2]);
  int16_t med_ay = median3(ay_buffer[0], ay_buffer[1], ay_buffer[2]);
  int16_t med_az = median3(az_buffer[0], az_buffer[1], az_buffer[2]);
  
  // === STEP 4: Clamp noise floor ===
  IMUSample filtered;
  filtered.ax = clampNoise(med_ax);
  filtered.ay = clampNoise(med_ay);
  filtered.az = clampNoise(med_az);
  filtered.gx = clampNoise(avg_gx);
  filtered.gy = clampNoise(avg_gy);
  filtered.gz = clampNoise(avg_gz);
  
  return filtered;
}

// ==================== MOTION CAPTURE ====================

void captureMotion() {
  sampleCount = 0;
  
  // Prime the median filter
  for (int i = 0; i < MEDIAN_WINDOW_SIZE; i++) {
    IMUSample prime = readIMURaw();
    ax_buffer[i] = prime.ax - accel_offset_x;
    ay_buffer[i] = prime.ay - accel_offset_y;
    az_buffer[i] = prime.az - accel_offset_z;
    delay(10);
  }
  
  unsigned long captureStart = millis();
  unsigned long nextSampleTime = captureStart;
  
  Serial.println("[CAPTURE] Recording with filtering...");
  
  while (millis() - captureStart < CAPTURE_DURATION_MS) {
    if (millis() >= nextSampleTime) {
      if (sampleCount < EXPECTED_SAMPLES + 10) {
        samples[sampleCount] = readIMUFiltered();
        sampleCount++;
      }
      
      nextSampleTime += SAMPLE_INTERVAL_MS;
      
      if (sampleCount % 20 == 0) {
        Serial.printf("[CAPTURE] %d samples...\n", sampleCount);
      }
    }
    yield();
  }
}

// ==================== NETWORK FUNCTIONS ====================

void setupWiFi() {
  Serial.printf("[WiFi] Connecting to %s", WIFI_SSID);
  
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 60) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  
  Serial.println();
  
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("[WiFi] Connected!");
    Serial.printf("[WiFi] IP: %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("[WiFi] Connection FAILED!");
  }
}

bool sendToBackend() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[UPLOAD] WiFi not connected!");
    return false;
  }
  
  WiFiClientSecure client;
  client.setInsecure();  // Disable certificate validation
  client.setTimeout(15000);  // 15 second SSL handshake timeout
  HTTPClient http;
  
  if (!http.begin(client, BACKEND_URL)) {
    Serial.println("[UPLOAD] HTTP begin failed!");
    return false;
  }
  
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(60000);  // 60 seconds for full request
  
  // Build JSON payload
  String payload = "{";
  payload += "\"device_id\":\"esp8266_filtered\",";
  payload += "\"capture_duration_ms\":5000,";
  payload += "\"sample_rate_hz\":20,";
  payload += "\"sample_count\":" + String(sampleCount) + ",";
  
  // Include filtering info
  payload += "\"filtering\":{";
  payload += "\"oversample\":4,";
  payload += "\"median_window\":3,";
  payload += "\"noise_floor\":" + String(NOISE_FLOOR) + ",";
  payload += "\"calibrated\":true";
  payload += "},";
  
  payload += "\"config\":{";
  payload += "\"accel_range_g\":2,";
  payload += "\"gyro_range_dps\":250,";
  payload += "\"accel_sensitivity\":16384,";
  payload += "\"gyro_sensitivity\":131";
  payload += "},";
  
  payload += "\"calibration\":{";
  payload += "\"accel_offset_x\":" + String(accel_offset_x) + ",";
  payload += "\"accel_offset_y\":" + String(accel_offset_y) + ",";
  payload += "\"accel_offset_z\":" + String(accel_offset_z) + ",";
  payload += "\"gyro_offset_x\":" + String(gyro_offset_x) + ",";
  payload += "\"gyro_offset_y\":" + String(gyro_offset_y) + ",";
  payload += "\"gyro_offset_z\":" + String(gyro_offset_z);
  payload += "},";
  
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
    if (i % 20 == 0) yield();
  }
  
  payload += "]}";
  
  Serial.printf("[UPLOAD] Payload: %d bytes\n", payload.length());
  
  int httpCode = http.POST(payload);
  
  if (httpCode == HTTP_CODE_OK) {
    Serial.println("[UPLOAD] Success!");
    String response = http.getString();
    Serial.println(response.substring(0, min(500, (int)response.length())));
    http.end();
    return true;
  }
  
  Serial.printf("[UPLOAD] Error: %d\n", httpCode);
  http.end();
  return false;
}

void printCSV() {
  Serial.println("===== CSV START =====");
  Serial.println("sample,ax,ay,az,gx,gy,gz");
  
  for (int i = 0; i < sampleCount; i++) {
    Serial.printf("%d,%d,%d,%d,%d,%d,%d\n",
      i + 1,
      samples[i].ax, samples[i].ay, samples[i].az,
      samples[i].gx, samples[i].gy, samples[i].gz);
    if (i % 20 == 0) yield();
  }
  
  Serial.println("===== CSV END =====");
}