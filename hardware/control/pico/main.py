"""unit_0 Track & Flipper Controller Firmware (Raspberry Pi Pico / MicroPython).

Implements hardware/control/PROTOCOL.md over USB-CDC serial (115200 baud) using
the shared pure-Python state/parser module `protocol_logic.py`.

Deploy both `config.py`, `protocol_logic.py`, and `main.py` to the Pico root:
  mpremote cp config.py protocol_logic.py main.py :
"""

import sys
import time
import uselect
from machine import PWM, Pin

import config
from protocol_logic import RoverControlState


class MotorIBT2:
    """Single-channel IBT-2 (BTS7960) H-bridge driver wrapper at 20 kHz."""

    def __init__(self, rpwm_pin, lpwm_pin, en_pin, freq_hz, invert=False):
        self.en = Pin(en_pin, Pin.OUT, value=0)
        self.rpwm = PWM(Pin(rpwm_pin))
        self.lpwm = PWM(Pin(lpwm_pin))
        self.rpwm.freq(freq_hz)
        self.lpwm.freq(freq_hz)
        self.rpwm.duty_u16(0)
        self.lpwm.duty_u16(0)
        self.invert = bool(invert)
        self.max_pct = config.MAX_PWM_DUTY * 100.0

    def set_pct(self, pct):
        val = max(-self.max_pct, min(self.max_pct, float(pct)))
        if self.invert:
            val = -val
        if abs(val) < 0.05:
            self.rpwm.duty_u16(0)
            self.lpwm.duty_u16(0)
            self.en.value(0)
            return
        duty = int(round((abs(val) / 100.0) * 65535))
        if duty > 65535:
            duty = 65535
        self.en.value(1)
        if val > 0.0:
            self.lpwm.duty_u16(0)
            self.rpwm.duty_u16(duty)
        else:
            self.rpwm.duty_u16(0)
            self.lpwm.duty_u16(duty)

    def stop(self):
        self.rpwm.duty_u16(0)
        self.lpwm.duty_u16(0)
        self.en.value(0)


def _ticks_ms():
    return time.ticks_ms()


def _ticks_diff(a, b):
    return time.ticks_diff(a, b)


def _emit(line):
    sys.stdout.write(line + "\n")


def main():
    left_motor = MotorIBT2(
        config.PIN_LEFT_RPWM, config.PIN_LEFT_LPWM, config.PIN_LEFT_EN,
        config.PWM_FREQ_HZ, config.INVERT_LEFT_TRACK,
    )
    right_motor = MotorIBT2(
        config.PIN_RIGHT_RPWM, config.PIN_RIGHT_LPWM, config.PIN_RIGHT_EN,
        config.PWM_FREQ_HZ, config.INVERT_RIGHT_TRACK,
    )
    front_motor = MotorIBT2(
        config.PIN_FRONT_RPWM, config.PIN_FRONT_LPWM, config.PIN_FRONT_EN,
        config.PWM_FREQ_HZ, config.INVERT_FRONT_FLIPPER,
    )
    rear_motor = MotorIBT2(
        config.PIN_REAR_RPWM, config.PIN_REAR_LPWM, config.PIN_REAR_EN,
        config.PWM_FREQ_HZ, config.INVERT_REAR_FLIPPER,
    )

    hw_estop_pin = None
    if config.PIN_HW_ESTOP is not None:
        hw_estop_pin = Pin(config.PIN_HW_ESTOP, Pin.IN, Pin.PULL_UP)

    led = None
    if config.PIN_STATUS_LED is not None:
        try:
            led = Pin(config.PIN_STATUS_LED, Pin.OUT, value=0)
        except Exception:
            led = None

    state = RoverControlState(
        max_pwm_duty=config.MAX_PWM_DUTY,
        watchdog_ms=config.WATCHDOG_MS,
        max_line_len=config.SERIAL_LINE_MAX,
        flipper_rad_s_at_max=config.FLIPPER_OPEN_LOOP_RAD_S_AT_MAX,
        flipper_deadband_rad=config.FLIPPER_DEADBAND_RAD,
        flipper_kp_pct_per_rad=config.FLIPPER_KP_PCT_PER_RAD,
        flipper_min_active_pct=config.FLIPPER_MIN_ACTIVE_PCT,
    )

    poller = uselect.poll()
    poller.register(sys.stdin, uselect.POLLIN)

    rx_buf = ""
    rx_overflow = False
    last_tel_ms = _ticks_ms()
    _emit(state.format_telemetry())

    try:
        while True:
            now_ms = _ticks_ms()

            # Non-blocking serial read
            while poller.poll(0):
                ch = sys.stdin.read(1)
                if not ch:
                    break
                if ch == "\r":
                    continue
                if ch == "\n":
                    if rx_overflow:
                        rx_overflow = False
                        rx_buf = ""
                        _emit("ERR,LINE_TOO_LONG")
                    else:
                        replies = state.process_line(rx_buf, now_ms)
                        rx_buf = ""
                        for rep in replies:
                            _emit(rep)
                elif not rx_overflow:
                    if len(rx_buf) >= config.SERIAL_LINE_MAX:
                        rx_overflow = True
                    else:
                        rx_buf += ch

            if hw_estop_pin is not None:
                if state.set_hw_estop(hw_estop_pin.value() == 0):
                    _emit(state.format_telemetry())

            l_pct, r_pct, f_pct, rr_pct, wd_ok, estop, wd_trip = state.update(now_ms)
            left_motor.set_pct(l_pct)
            right_motor.set_pct(r_pct)
            front_motor.set_pct(f_pct)
            rear_motor.set_pct(rr_pct)

            if led is not None:
                led.value(1 if (wd_ok and not estop) else 0)

            if wd_trip or _ticks_diff(now_ms, last_tel_ms) >= config.TELEMETRY_PERIOD_MS:
                last_tel_ms = now_ms
                _emit(state.format_telemetry())

            time.sleep_ms(5)
    finally:
        left_motor.stop()
        right_motor.stop()
        front_motor.stop()
        rear_motor.stop()
        if led is not None:
            led.value(0)


if __name__ == "__main__":
    main()
