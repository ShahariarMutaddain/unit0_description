#!/usr/bin/env python3
"""Standalone OpenCV camera bench test for Raspberry Pi 5 (no ROS 2 required).

Checks device index/path, negotiated resolution, real capture FPS, brightness,
and exposure metadata. Works both with a desktop window and headless over SSH.

Examples:
  python3 hardware/perception/camera/camera_bench_test.py --device /dev/video0 --frames 60 --no-gui --save /tmp/cam_test.jpg
  python3 hardware/perception/camera/camera_bench_test.py --device 0 --width 640 --height 480 --fps 15
"""

import argparse
import time

import cv2
import numpy as np


def _parse_device(text):
    s = str(text).strip()
    return int(s) if s.isdigit() else s


def main(argv=None):
    parser = argparse.ArgumentParser(description="Standalone USB/UVC camera bench test (no ROS 2)")
    parser.add_argument("--device", default="/dev/video0", help="Camera index or /dev/videoX path")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--fourcc", default="MJPG", help="MJPG or YUYV")
    parser.add_argument("--frames", type=int, default=60, help="Frames to capture before exit (0 = until 'q')")
    parser.add_argument("--save", default="", help="Optional path to save last captured frame (e.g. /tmp/cam_test.jpg)")
    parser.add_argument("--no-gui", action="store_true", help="Disable cv2.imshow (for headless SSH sessions)")
    args = parser.parse_args(argv)

    src = _parse_device(args.device)
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open camera '{args.device}'. Check `ls -l /dev/video*` and permissions.")

    if args.fourcc and len(args.fourcc) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    req_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    req_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    req_fps = cap.get(cv2.CAP_PROP_FPS)
    exp_val = cap.get(cv2.CAP_PROP_EXPOSURE)
    auto_exp = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
    print(f"Opened {args.device}: negotiated={req_w}x{req_h} reported_fps={req_fps:.1f} auto_exp={auto_exp} exposure={exp_val}")

    t0 = time.monotonic()
    count = 0
    last_frame = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("WARNING: Dropped/empty frame")
                continue
            count += 1
            last_frame = frame
            elapsed = max(1e-6, time.monotonic() - t0)
            meas_fps = count / elapsed

            if not args.no_gui:
                vis = frame.copy()
                mean_luma = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
                cv2.putText(
                    vis,
                    f"{frame.shape[1]}x{frame.shape[0]} | {meas_fps:.1f} FPS | luma={mean_luma:.0f}",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 180),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("unit_0 Camera Bench Test", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            if args.frames > 0 and count >= args.frames:
                break
    finally:
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()

    elapsed = max(1e-6, time.monotonic() - t0)
    if last_frame is not None:
        mean_luma = float(np.mean(cv2.cvtColor(last_frame, cv2.COLOR_BGR2GRAY)))
        print(
            f"Captured {count} frames in {elapsed:.2f}s "
            f"({count / elapsed:.2f} FPS), shape={last_frame.shape}, mean_luma={mean_luma:.1f}"
        )
        if args.save:
            cv2.imwrite(args.save, last_frame)
            print(f"Saved last frame to {args.save}")
    else:
        raise SystemExit("ERROR: 0 valid frames captured.")


if __name__ == "__main__":
    main()
