// =============================================================================
// unit_0 Track & Flipper Controller Firmware (ESP32 / Arduino-ESP32)
// =============================================================================
// Implements hardware/control/PROTOCOL.md (115200 baud, newline-terminated):
//   CMD,<seq>,<left_pwm>,<right_pwm>,<front_flipper_rad>,<rear_flipper_rad>,<estop>[*XX]
//   STOP[*XX]
//   PING[*XX]
//   TEL,<seq>,<left_pwm>,<right_pwm>,<front_rad>,<rear_rad>,<watchdog_ok>,<estop>
//
// Safety features:
//   - All motor enable pins driven LOW and PWM=0 before any setup
//   - Hard ±40% PWM duty cap (MAX_PWM_DUTY = 0.40f) matching pwm_limiter_node.py
//   - Flipper soft-limit clamping matching unit_0_gazebo.urdf (+UP / -DOWN)
//   - 500 ms watchdog fail-safe zeroes tracks and flippers immediately on timeout
//   - Software e-stop latch (+ optional hardware NC e-stop pin)
//   - Compatible with BOTH Arduino-ESP32 v2.x and v3.x LEDC APIs
//
// NOTE: Flipper angle control in this starter firmware is OPEN-LOOP
// (time-integrated estimate). Add encoders or potentiometers before relying on
// accurate flipper angles during floor/ramp runs.
// =============================================================================

#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"

struct MotorChannel {
  uint8_t rpwmPin;
  uint8_t lpwmPin;
  uint8_t enPin;
  uint8_t rpwmCh;
  uint8_t lpwmCh;
  bool invert;
};

static const MotorChannel MOTOR_LEFT  = {PIN_LEFT_RPWM,  PIN_LEFT_LPWM,  PIN_LEFT_EN,  CH_LEFT_RPWM,  CH_LEFT_LPWM,  INVERT_LEFT_TRACK};
static const MotorChannel MOTOR_RIGHT = {PIN_RIGHT_RPWM, PIN_RIGHT_LPWM, PIN_RIGHT_EN, CH_RIGHT_RPWM, CH_RIGHT_LPWM, INVERT_RIGHT_TRACK};
static const MotorChannel MOTOR_FRONT = {PIN_FRONT_RPWM, PIN_FRONT_LPWM, PIN_FRONT_EN, CH_FRONT_RPWM, CH_FRONT_LPWM, INVERT_FRONT_FLIPPER};
static const MotorChannel MOTOR_REAR  = {PIN_REAR_RPWM,  PIN_REAR_LPWM,  PIN_REAR_EN,  CH_REAR_RPWM,  CH_REAR_LPWM,  INVERT_REAR_FLIPPER};

// --- Runtime State ---
static uint32_t g_seq = 0;
static float g_cmdLeftPct = 0.0f;
static float g_cmdRightPct = 0.0f;
static float g_tgtFrontRad = 0.0f;
static float g_tgtRearRad = 0.0f;

static float g_appliedLeftPct = 0.0f;
static float g_appliedRightPct = 0.0f;
static float g_estFrontRad = 0.0f;
static float g_estRearRad = 0.0f;

static bool g_hasValidCmd = false;
static bool g_watchdogOk = false;
static bool g_estopLatched = false;
static uint32_t g_lastValidCmdMs = 0;
static uint32_t g_lastTelemetryMs = 0;
static uint32_t g_lastStepMs = 0;

static char g_lineBuf[SERIAL_LINE_MAX + 1];
static uint16_t g_lineLen = 0;
static bool g_lineOverflow = false;

// --- Helpers ---
static float clampFloat(float v, float lo, float hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

static void pwmAttachPin(uint8_t pin, uint8_t ch) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  (void)ch;
  ledcAttach(pin, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcWrite(pin, 0);
#else
  ledcSetup(ch, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcAttachPin(pin, ch);
  ledcWrite(ch, 0);
#endif
}

static void pwmWriteDuty(uint8_t pin, uint8_t ch, uint32_t duty) {
  if (duty > PWM_MAX_COUNT) duty = PWM_MAX_COUNT;
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  (void)ch;
  ledcWrite(pin, duty);
#else
  (void)pin;
  ledcWrite(ch, duty);
#endif
}

static void setupMotor(const MotorChannel &m) {
  pinMode(m.enPin, OUTPUT);
  digitalWrite(m.enPin, LOW);
  pwmAttachPin(m.rpwmPin, m.rpwmCh);
  pwmAttachPin(m.lpwmPin, m.lpwmCh);
}

static void applyMotorPct(const MotorChannel &m, float pct) {
  float clamped = clampFloat(pct, -MAX_PWM_PCT, MAX_PWM_PCT);
  if (m.invert) clamped = -clamped;

  if (fabsf(clamped) < 0.05f) {
    pwmWriteDuty(m.rpwmPin, m.rpwmCh, 0);
    pwmWriteDuty(m.lpwmPin, m.lpwmCh, 0);
    digitalWrite(m.enPin, LOW);
    return;
  }

  uint32_t duty = (uint32_t)lroundf((fabsf(clamped) / 100.0f) * (float)PWM_MAX_COUNT);
  if (duty > PWM_MAX_COUNT) duty = PWM_MAX_COUNT;
  digitalWrite(m.enPin, HIGH);
  if (clamped > 0.0f) {
    pwmWriteDuty(m.lpwmPin, m.lpwmCh, 0);
    pwmWriteDuty(m.rpwmPin, m.rpwmCh, duty);
  } else {
    pwmWriteDuty(m.rpwmPin, m.rpwmCh, 0);
    pwmWriteDuty(m.lpwmPin, m.lpwmCh, duty);
  }
}

static void zeroAllMotors() {
  g_appliedLeftPct = 0.0f;
  g_appliedRightPct = 0.0f;
  applyMotorPct(MOTOR_LEFT, 0.0f);
  applyMotorPct(MOTOR_RIGHT, 0.0f);
  applyMotorPct(MOTOR_FRONT, 0.0f);
  applyMotorPct(MOTOR_REAR, 0.0f);
}

static float computeFlipperPwm(float targetRad, float estRad) {
  float err = targetRad - estRad;
  if (fabsf(err) <= FLIPPER_DEADBAND_RAD) return 0.0f;
  float pct = err * FLIPPER_KP_PCT_PER_RAD;
  if (fabsf(pct) < FLIPPER_MIN_ACTIVE_PCT) {
    pct = (err > 0.0f) ? FLIPPER_MIN_ACTIVE_PCT : -FLIPPER_MIN_ACTIVE_PCT;
  }
  return clampFloat(pct, -MAX_PWM_PCT, MAX_PWM_PCT);
}

static void emitTelemetry() {
  char out[128];
  snprintf(
      out,
      sizeof(out),
      "TEL,%lu,%.1f,%.1f,%.3f,%.3f,%d,%d",
      (unsigned long)g_seq,
      g_appliedLeftPct,
      g_appliedRightPct,
      g_estFrontRad,
      g_estRearRad,
      g_watchdogOk ? 1 : 0,
      g_estopLatched ? 1 : 0);
  Serial.println(out);
}

static void emitError(const char *reason) {
  Serial.print("ERR,");
  Serial.println(reason);
}

static int hexNibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  return -1;
}

static bool verifyAndStripChecksum(char *line) {
  char *star = strrchr(line, '*');
  if (star == NULL) return true; // Optional checksum omitted
  if (strlen(star + 1) != 2) return false;
  int hi = hexNibble(star[1]);
  int lo = hexNibble(star[2]);
  if (hi < 0 || lo < 0) return false;
  uint8_t expected = (uint8_t)((hi << 4) | lo);
  uint8_t calc = 0;
  for (const char *p = line; p < star; ++p) {
    calc ^= (uint8_t)(*p);
  }
  if (calc != expected) return false;
  *star = '\0';
  return true;
}

static bool parseUint32Strict(const char *s, uint32_t *out) {
  if (s == NULL || *s == '\0') return false;
  for (const char *p = s; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') return false;
  }
  char *end = NULL;
  unsigned long long v = strtoull(s, &end, 10);
  if (end == s || *end != '\0' || v > 4294967295ULL) return false;
  *out = (uint32_t)v;
  return true;
}

static bool parseFloatStrict(const char *s, float *out) {
  if (s == NULL || *s == '\0') return false;
  char *end = NULL;
  float v = strtof(s, &end);
  if (end == s || *end != '\0' || !isfinite(v)) return false;
  *out = v;
  return true;
}

static void processLine(char *line, uint32_t nowMs) {
  if (line[0] == '\0') return;

  if (!verifyAndStripChecksum(line)) {
    emitError("BAD_CHECKSUM");
    return;
  }

  if (strcmp(line, "PING") == 0) {
    // PING reports live state without feeding the track-motion watchdog.
    emitTelemetry();
    return;
  }

  if (strcmp(line, "STOP") == 0) {
    g_cmdLeftPct = 0.0f;
    g_cmdRightPct = 0.0f;
    g_tgtFrontRad = g_estFrontRad;
    g_tgtRearRad = g_estRearRad;
    g_watchdogOk = false;
    zeroAllMotors();
    emitTelemetry();
    return;
  }

  if (strncmp(line, "CMD,", 4) != 0) {
    emitError("BAD_FORMAT");
    return;
  }

  // Split exactly 7 comma-separated fields:
  // CMD,<seq>,<left_pwm>,<right_pwm>,<front_rad>,<rear_rad>,<estop>
  char *tokens[8];
  int count = 0;
  char *cursor = line;
  while (count < 8) {
    tokens[count++] = cursor;
    char *comma = strchr(cursor, ',');
    if (comma == NULL) break;
    *comma = '\0';
    cursor = comma + 1;
  }
  if (count != 7) {
    emitError("BAD_FORMAT");
    return;
  }

  uint32_t seq = 0;
  float leftPct = 0.0f;
  float rightPct = 0.0f;
  float frontRad = 0.0f;
  float rearRad = 0.0f;
  uint32_t estopVal = 0;

  if (!parseUint32Strict(tokens[1], &seq) ||
      !parseFloatStrict(tokens[2], &leftPct) ||
      !parseFloatStrict(tokens[3], &rightPct) ||
      !parseFloatStrict(tokens[4], &frontRad) ||
      !parseFloatStrict(tokens[5], &rearRad) ||
      !parseUint32Strict(tokens[6], &estopVal)) {
    emitError("BAD_FORMAT");
    return;
  }

  if (leftPct < -100.0f || leftPct > 100.0f ||
      rightPct < -100.0f || rightPct > 100.0f ||
      estopVal > 1U) {
    emitError("OUT_OF_RANGE");
    return;
  }

  g_seq = seq;

  if (estopVal == 1U) {
    g_estopLatched = true;
    g_cmdLeftPct = 0.0f;
    g_cmdRightPct = 0.0f;
    g_tgtFrontRad = g_estFrontRad;
    g_tgtRearRad = g_estRearRad;
    g_watchdogOk = false;
    zeroAllMotors();
    emitTelemetry();
    return;
  }

  // Hardware e-stop overrides software clear attempt
  if (PIN_HW_ESTOP >= 0 && digitalRead((uint8_t)PIN_HW_ESTOP) == LOW) {
    g_estopLatched = true;
    zeroAllMotors();
    emitError("ESTOP_LATCHED");
    emitTelemetry();
    return;
  }

  if (g_estopLatched) {
    if (fabsf(leftPct) > 0.05f || fabsf(rightPct) > 0.05f) {
      zeroAllMotors();
      emitError("ESTOP_LATCHED");
      emitTelemetry();
      return;
    }
    // Software e-stop latch clears only when host explicitly sends zero tracks & estop=0
    g_estopLatched = false;
  }

  g_cmdLeftPct = clampFloat(leftPct, -MAX_PWM_PCT, MAX_PWM_PCT);
  g_cmdRightPct = clampFloat(rightPct, -MAX_PWM_PCT, MAX_PWM_PCT);
  g_tgtFrontRad = clampFloat(frontRad, FLIPPER_UP_MIN_RAD, FLIPPER_UP_MAX_RAD);
  g_tgtRearRad = clampFloat(rearRad, FLIPPER_UP_MIN_RAD, FLIPPER_UP_MAX_RAD);

  g_hasValidCmd = true;
  g_watchdogOk = true;
  g_lastValidCmdMs = nowMs;
}

static void pollSerial(uint32_t nowMs) {
  while (Serial.available() > 0) {
    int raw = Serial.read();
    if (raw < 0) break;
    char c = (char)raw;
    if (c == '\r') continue;
    if (c == '\n') {
      if (g_lineOverflow) {
        g_lineOverflow = false;
        g_lineLen = 0;
        emitError("LINE_TOO_LONG");
        continue;
      }
      g_lineBuf[g_lineLen] = '\0';
      processLine(g_lineBuf, nowMs);
      g_lineLen = 0;
      continue;
    }
    if (g_lineOverflow) continue;
    if (g_lineLen >= SERIAL_LINE_MAX) {
      g_lineOverflow = true;
      continue;
    }
    g_lineBuf[g_lineLen++] = c;
  }
}

void setup() {
  // Drive motor enables LOW and PWM=0 as early as possible
  setupMotor(MOTOR_LEFT);
  setupMotor(MOTOR_RIGHT);
  setupMotor(MOTOR_FRONT);
  setupMotor(MOTOR_REAR);

  if (PIN_HW_ESTOP >= 0) {
    pinMode((uint8_t)PIN_HW_ESTOP, INPUT);
  }
  if (PIN_STATUS_LED >= 0) {
    pinMode((uint8_t)PIN_STATUS_LED, OUTPUT);
    digitalWrite((uint8_t)PIN_STATUS_LED, LOW);
  }

  Serial.begin(SERIAL_BAUD);
  uint32_t now = millis();
  g_lastStepMs = now;
  g_lastTelemetryMs = now;
  zeroAllMotors();
  emitTelemetry();
}

void loop() {
  uint32_t now = millis();
  float dt = (float)(now - g_lastStepMs) * 0.001f;
  if (dt < 0.0f) dt = 0.0f;
  if (dt > 0.1f) dt = 0.1f;
  g_lastStepMs = now;

  pollSerial(now);

  // Check optional physical NC e-stop switch
  if (PIN_HW_ESTOP >= 0 && digitalRead((uint8_t)PIN_HW_ESTOP) == LOW) {
    if (!g_estopLatched) {
      g_estopLatched = true;
      g_watchdogOk = false;
      zeroAllMotors();
      emitTelemetry();
    }
  }

  // Enforce 500 ms communication watchdog
  bool prevWatchdog = g_watchdogOk;
  if (!g_hasValidCmd || (uint32_t)(now - g_lastValidCmdMs) > WATCHDOG_MS) {
    g_watchdogOk = false;
  }

  if (g_estopLatched || !g_watchdogOk) {
    g_cmdLeftPct = 0.0f;
    g_cmdRightPct = 0.0f;
    zeroAllMotors();
    if (prevWatchdog && !g_watchdogOk) {
      emitTelemetry();
    }
  } else {
    g_appliedLeftPct = clampFloat(g_cmdLeftPct, -MAX_PWM_PCT, MAX_PWM_PCT);
    g_appliedRightPct = clampFloat(g_cmdRightPct, -MAX_PWM_PCT, MAX_PWM_PCT);
    applyMotorPct(MOTOR_LEFT, g_appliedLeftPct);
    applyMotorPct(MOTOR_RIGHT, g_appliedRightPct);

    // Open-loop proportional flipper positioning with estimated angle integration
    float frontPwm = computeFlipperPwm(g_tgtFrontRad, g_estFrontRad);
    float rearPwm = computeFlipperPwm(g_tgtRearRad, g_estRearRad);
    applyMotorPct(MOTOR_FRONT, frontPwm);
    applyMotorPct(MOTOR_REAR, rearPwm);

    float frontRate = (frontPwm / MAX_PWM_PCT) * FLIPPER_OPEN_LOOP_RAD_S_AT_MAX;
    float rearRate = (rearPwm / MAX_PWM_PCT) * FLIPPER_OPEN_LOOP_RAD_S_AT_MAX;
    g_estFrontRad = clampFloat(g_estFrontRad + frontRate * dt, FLIPPER_UP_MIN_RAD, FLIPPER_UP_MAX_RAD);
    g_estRearRad = clampFloat(g_estRearRad + rearRate * dt, FLIPPER_UP_MIN_RAD, FLIPPER_UP_MAX_RAD);
  }

  if (PIN_STATUS_LED >= 0) {
    digitalWrite((uint8_t)PIN_STATUS_LED, (g_watchdogOk && !g_estopLatched) ? HIGH : LOW);
  }

  if ((uint32_t)(now - g_lastTelemetryMs) >= TELEMETRY_PERIOD_MS) {
    g_lastTelemetryMs = now;
    emitTelemetry();
  }
}
