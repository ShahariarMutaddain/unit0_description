"""unit_0 Raspberry Pi Pico (RP2040) GPIO pin map & safety constants.

Avoids USB-CDC (used for host serial protocol) and keeps GP0/GP1 free for an
optional hardware UART0 debug console. All RP2040 GPIOs are 3.3V ONLY (NOT 5V
tolerant). Tie Pico GND, Pi 5 GND, IBT-2 logic GND, and battery GND together.

Motor driver note (IBT-2 / BTS7960):
  - Each IBT-2 (BTS7960) module is a SINGLE-channel H-bridge (1 DC motor).
  - Current URDF CAD models 2 boards (ibt2_1_link, ibt2_2_link) for L/R tracks.
  - Driving Front + Rear flippers independently requires 2 additional IBT-2
    boards (4 total) or a separate dual H-bridge driver.
"""

# --- Serial & Timing ---
SERIAL_BAUD = 115200
WATCHDOG_MS = 500
TELEMETRY_PERIOD_MS = 50  # ~20 Hz TEL,... output
SERIAL_LINE_MAX = 128

# --- PWM Safety Cap & Carrier ---
MAX_PWM_DUTY = 0.40  # 40% default cap (matches unit0_description/pwm_limiter_node.py)
PWM_FREQ_HZ = 20000  # 20 kHz carrier

# --- Flipper Limits: unit_0 User Convention (+ = tips UP, - = tips DOWN) ---
# Verified against urdf/unit_0_gazebo.urdf & unit0_description/nav_utils.py
FLIPPER_UP_MIN_RAD = -1.047  # -60 deg tips DOWN
FLIPPER_UP_MAX_RAD = 1.570   # +90 deg tips UP

# --- BENCH-CALIBRATE BEFORE FLOOR: Open-loop Flipper Motion Parameters ---
# Starter firmware integrates commanded speed to estimate angle.
# Measure actual rad/s under 3S battery load with wheels lifted off the ground.
FLIPPER_OPEN_LOOP_RAD_S_AT_MAX = 1.20
FLIPPER_DEADBAND_RAD = 0.02
FLIPPER_KP_PCT_PER_RAD = 120.0
FLIPPER_MIN_ACTIVE_PCT = 12.0

# --- Motor Polarity Inversion Flags (Bench-Verify!) ---
INVERT_LEFT_TRACK = False
INVERT_RIGHT_TRACK = False
INVERT_FRONT_FLIPPER = False
INVERT_REAR_FLIPPER = False

# --- IBT-2 #1: Left Main Track ---
PIN_LEFT_RPWM = 2   # GP2 (PWM1 A)
PIN_LEFT_LPWM = 3   # GP3 (PWM1 B)
PIN_LEFT_EN = 4     # GP4 (tie R_EN + L_EN together)

# --- IBT-2 #2: Right Main Track ---
PIN_RIGHT_RPWM = 6  # GP6 (PWM3 A)
PIN_RIGHT_LPWM = 7  # GP7 (PWM3 B)
PIN_RIGHT_EN = 8    # GP8 (tie R_EN + L_EN together)

# --- IBT-2 #3: Front Flipper Cross-Shaft (additional board beyond 2-board CAD) ---
PIN_FRONT_RPWM = 10  # GP10 (PWM5 A)
PIN_FRONT_LPWM = 11  # GP11 (PWM5 B)
PIN_FRONT_EN = 12    # GP12 (tie R_EN + L_EN together)

# --- IBT-2 #4: Rear Flipper Cross-Shaft (additional board beyond 2-board CAD) ---
PIN_REAR_RPWM = 14   # GP14 (PWM7 A)
PIN_REAR_LPWM = 15   # GP15 (PWM7 B)
PIN_REAR_EN = 16     # GP16 (tie R_EN + L_EN together)

# --- Optional Hardware E-Stop (active LOW NC switch to GND, None = disabled) ---
PIN_HW_ESTOP = None  # e.g. 22 (GP22 with internal PULL_UP)

# --- Onboard Status LED ---
PIN_STATUS_LED = "LED"  # Use 25 on non-W Pico if firmware build rejects "LED"

# --- Optional Encoder Inputs (Not Used in Open-Loop Starter) ---
# BENCH-CALIBRATE CPR after mounting encoders on physical shafts.
USE_ENCODERS = False
PIN_ENC_LEFT_A = 18
PIN_ENC_RIGHT_A = 19
PIN_ENC_FRONT_A = 20
PIN_ENC_REAR_A = 21
BENCH_ENC_CPR_TRACK = 0.0
BENCH_ENC_CPR_FLIPPER = 0.0
