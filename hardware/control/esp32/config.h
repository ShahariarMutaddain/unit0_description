#ifndef UNIT0_ESP32_CONFIG_H
#define UNIT0_ESP32_CONFIG_H

#include <stdint.h>

// =============================================================================
// unit_0 ESP32 (esp32dev) Hardware Pin Map & Safety Constants
// =============================================================================
// Motors (verified against urdf/unit_0.urdf & unit0_description/pwm_limiter_node.py):
//   - 4x 25GA370 12V 500RPM brushed DC gearmotors (replaced legacy CAD Motor_775_* labels)
//   - 3S LiPo/Li-ion battery pack (battery_3s_link: 11.1V nominal / 12.6V full)
//   - Track L/R: 20T:20T spur mesh (1:1), main wheel r=0.035m, sep=0.160m
//   - Flipper Front/Rear: 14T:22T spur reduction (1.5714:1)
//
// Motor driver note (IBT-2 / BTS7960):
//   - Each IBT-2 (BTS7960) module is a SINGLE-channel H-bridge (1 DC motor).
//   - Current URDF CAD models 2 boards (ibt2_1_link, ibt2_2_link) — enough for
//     Left + Right tracks. Driving Front + Rear flippers independently requires
//     2 additional IBT-2 modules (4 total) or a separate dual H-bridge driver.
//
// Logic level warning:
//   - ESP32 GPIOs are 3.3V ONLY (NOT 5V tolerant).
//   - BTS7960 / IBT-2 VCC logic can be powered from 3.3V or 5V depending on board
//     buffer IC (74HC244). Verify your module triggers reliably from 3.3V ESP32
//     PWM/EN signals; tie ESP32 GND, Pi 5 GND, driver logic GND, and battery GND
//     to a single common star ground.
//
// Boot-strapping safety:
//   - Avoids flash pins (GPIO 6-11), input-only pins (34-39) for outputs, and
//     strapping pins (0, 2, 12, 15) on motor enables/PWM so motors do not twitch
//     at reset.
// =============================================================================

// --- Serial & Protocol Timing ---
static const uint32_t SERIAL_BAUD          = 115200UL;
static const uint32_t WATCHDOG_MS          = 500UL;   // Zero outputs if no valid CMD in 500 ms
static const uint32_t TELEMETRY_PERIOD_MS  = 50UL;    // ~20 Hz TEL,... output
static const uint16_t SERIAL_LINE_MAX      = 128U;

// --- PWM Safety Cap & Carrier ---
static const float    MAX_PWM_DUTY         = 0.40f;   // 40% default cap (matches pwm_limiter_node.py)
static const float    MAX_PWM_PCT          = MAX_PWM_DUTY * 100.0f;
static const uint32_t PWM_FREQ_HZ          = 20000UL; // 20 kHz (inaudible, within BTS7960 rating)
static const uint8_t  PWM_RES_BITS         = 10U;     // 0..1023 duty counts
static const uint32_t PWM_MAX_COUNT        = (1UL << PWM_RES_BITS) - 1UL;

// --- Flipper Limits: unit_0 User Convention (+ = tips UP, - = tips DOWN) ---
// Verified against urdf/unit_0_gazebo.urdf & unit0_description/nav_utils.py:
//   Rev_CrossShaft_Front URDF joint = -front_up_rad within [-1.570796, +1.047198]
//   Rev_CrossShaft_Rear  URDF joint = +rear_up_rad  within [-1.047198, +1.570796]
static const float FLIPPER_UP_MIN_RAD      = -1.047f; // -60 deg tips DOWN
static const float FLIPPER_UP_MAX_RAD      =  1.570f; // +90 deg tips UP

// --- BENCH-CALIBRATE BEFORE FLOOR: Open-loop Flipper Motion Parameters ---
// Starter firmware estimates flipper angle by integrating commanded speed.
// Measure actual rad/s under 3S battery load with wheels lifted off the ground!
// Install quadrature encoders or potentiometers for true closed-loop angle control.
static const float FLIPPER_OPEN_LOOP_RAD_S_AT_MAX = 1.20f; // matches 40% of 3.0 rad/s cap
static const float FLIPPER_DEADBAND_RAD           = 0.02f;
static const float FLIPPER_KP_PCT_PER_RAD         = 120.0f; // proportional PWM% per rad error (clamped to MAX_PWM_PCT)
static const float FLIPPER_MIN_ACTIVE_PCT         = 12.0f;  // minimum breakaway PWM% (bench-calibrate!)

// --- Track & Flipper Motor Polarity Inversion Flags (Bench-Verify!) ---
static const bool INVERT_LEFT_TRACK    = false;
static const bool INVERT_RIGHT_TRACK   = false;
static const bool INVERT_FRONT_FLIPPER = false;
static const bool INVERT_REAR_FLIPPER  = false;

// --- IBT-2 #1: Left Main Track ---
static const uint8_t PIN_LEFT_RPWM     = 25; // Forward PWM
static const uint8_t PIN_LEFT_LPWM     = 26; // Reverse PWM
static const uint8_t PIN_LEFT_EN       = 27; // Tie R_EN + L_EN together to this pin

// --- IBT-2 #2: Right Main Track ---
static const uint8_t PIN_RIGHT_RPWM    = 32; // Forward PWM
static const uint8_t PIN_RIGHT_LPWM    = 33; // Reverse PWM
static const uint8_t PIN_RIGHT_EN      = 14; // Tie R_EN + L_EN together to this pin

// --- IBT-2 #3: Front Flipper Cross-Shaft (additional board beyond 2-board CAD) ---
static const uint8_t PIN_FRONT_RPWM    = 18; // Tips UP PWM (invert flag if reversed)
static const uint8_t PIN_FRONT_LPWM    = 19; // Tips DOWN PWM
static const uint8_t PIN_FRONT_EN      = 21; // Tie R_EN + L_EN together to this pin

// --- IBT-2 #4: Rear Flipper Cross-Shaft (additional board beyond 2-board CAD) ---
static const uint8_t PIN_REAR_RPWM     = 22; // Tips UP PWM (invert flag if reversed)
static const uint8_t PIN_REAR_LPWM     = 23; // Tips DOWN PWM
static const uint8_t PIN_REAR_EN       = 13; // Tie R_EN + L_EN together to this pin

// --- Optional Hardware E-Stop Input (active LOW NC switch to GND, -1 = disabled) ---
// When enabled, wire an external 10k pull-up to 3.3V if using GPIO 34-39 (no internal pullup).
static const int8_t  PIN_HW_ESTOP      = -1;

// --- Optional Status LED ---
static const int8_t  PIN_STATUS_LED    = 2;  // Onboard blue LED on most esp32dev boards

// --- Optional Encoder Inputs (Input-Only Pins, Not Used in Open-Loop Starter) ---
// NOTE: ESP32 GPIOs 34, 35, 36, 39 are input-only with NO internal pull-ups.
// Use external 4.7k-10k pull-ups to 3.3V if your encoder outputs are open-collector.
// BENCH-CALIBRATE counts-per-revolution (CPR) after mounting encoders.
static const bool    USE_ENCODERS           = false;
static const int8_t  PIN_ENC_LEFT_A         = 34;
static const int8_t  PIN_ENC_RIGHT_A        = 35;
static const int8_t  PIN_ENC_FRONT_A        = 36;
static const int8_t  PIN_ENC_REAR_A         = 39;
static const float   BENCH_ENC_CPR_TRACK    = 0.0f; // TODO: measure on bench (not installed in URDF)
static const float   BENCH_ENC_CPR_FLIPPER  = 0.0f; // TODO: measure on bench (not installed in URDF)

// --- LEDC Channel Assignments (Arduino-ESP32 v2.x compatibility) ---
static const uint8_t CH_LEFT_RPWM      = 0;
static const uint8_t CH_LEFT_LPWM      = 1;
static const uint8_t CH_RIGHT_RPWM     = 2;
static const uint8_t CH_RIGHT_LPWM     = 3;
static const uint8_t CH_FRONT_RPWM     = 4;
static const uint8_t CH_FRONT_LPWM     = 5;
static const uint8_t CH_REAR_RPWM      = 6;
static const uint8_t CH_REAR_LPWM      = 7;

#endif // UNIT0_ESP32_CONFIG_H
