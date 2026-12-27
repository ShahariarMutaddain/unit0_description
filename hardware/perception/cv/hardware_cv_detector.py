#!/usr/bin/env python3
"""Real-hardware Computer Vision detector for unit_0 (standalone OR ROS 2 Jazzy).

Reuses the exact HSV thresholds (`CLASS_DEFS`) from
`unit0_description/vision_detector_node.py` and pure-NumPy `rgb8` encoding from
`unit0_description/image_message_utils.py` (no `cv_bridge` dependency).

Modes:
  --source camera : Standalone OpenCV bench test on Pi 5 (no ROS 2 needed)
  --source ros2   : Subscribes to `/depth_camera/image` (or `--image-topic`) and
                    publishes `/vision/annotated_image` (rgb8) + `/vision/detections` (JSON)

Examples:
  python3 hardware/perception/cv/hardware_cv_detector.py --source camera --device /dev/video0 --no-gui --save /tmp/cv_out.jpg
  python3 hardware/perception/cv/hardware_cv_detector.py --source ros2 --image-topic /camera/image_raw
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from unit0_description.image_message_utils import (
        decode_depth_image,
        decode_image_to_bgr,
        fill_rgb8_image_message,
        is_overhead_red_bbox,
    )
except ImportError:
    from image_message_utils import (  # type: ignore
        decode_depth_image,
        decode_image_to_bgr,
        fill_rgb8_image_message,
        is_overhead_red_bbox,
    )

# Exact HSV thresholds copied from unit0_description/vision_detector_node.py (RMRC 2026C)
# Format: (label, [(h0, s0, v0, h1, s1, v1), ...], bgr_color, min_area_px)
CLASS_DEFS = [
    ("RED_OBSTACLE", [(0, 110, 70, 10, 255, 255), (165, 110, 70, 180, 255, 255)], (0, 50, 240), 700),
    ("GREEN_TARGET", [(42, 70, 60, 88, 255, 255)], (40, 210, 60), 700),
    ("BLUE_TARGET", [(95, 90, 60, 130, 255, 255)], (240, 140, 30), 900),
    ("WOOD_KRAIL", [(10, 55, 90, 26, 190, 235)], (50, 180, 230), 1800),
]


def _sample_depth_m(depth_img, x, y, w, h):
    if depth_img is None:
        return None
    dh, dw = depth_img.shape[:2]
    x0 = max(0, min(dw - 1, x + w // 4))
    x1 = max(x0 + 1, min(dw, x + 3 * w // 4))
    y0 = max(0, min(dh - 1, y + h // 4))
    y1 = max(y0 + 1, min(dh, y + 3 * h // 4))
    roi = depth_img[y0:y1, x0:x1].astype(np.float32)
    if depth_img.dtype == np.uint16:
        roi = roi * 0.001
    valid = roi[np.isfinite(roi) & (roi > 0.05) & (roi < 7.5)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def detect_arena_objects(bgr, depth_img=None, class_defs=CLASS_DEFS, hud_extra=""):
    """Run unit_0 HSV object detection on a BGR frame.

    Returns (annotated_bgr, detections_list).
    """
    annotated = bgr.copy()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ih, iw = bgr.shape[:2]
    kernel = np.ones((5, 5), np.uint8)
    detections = []

    for label, ranges, bgr_col, min_area in class_defs:
        mask = np.zeros((ih, iw), dtype=np.uint8)
        for h0, s0, v0, h1, s1, v1 in ranges:
            mask |= cv2.inRange(hsv, np.array([h0, s0, v0]), np.array([h1, s1, v1]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            det_label = label
            draw_col = bgr_col
            if label == "RED_OBSTACLE" and is_overhead_red_bbox(x, y, w, h, iw, ih):
                det_label = "RED_OVERHEAD_BAR"
                draw_col = (0, 140, 255)
            dist_m = _sample_depth_m(depth_img, x, y, w, h)
            dist_txt = f"{dist_m:.2f}m" if dist_m is not None else "?m"
            cx_norm = ((x + 0.5 * w) - 0.5 * iw) / (0.5 * iw)
            cy_norm = ((y + 0.5 * h) - 0.5 * ih) / (0.5 * ih)

            cv2.rectangle(annotated, (x, y), (x + w, y + h), draw_col, 2)
            tag = f"{det_label} ({dist_txt})"
            cv2.putText(
                annotated,
                tag,
                (x, max(18, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                draw_col,
                2,
                cv2.LINE_AA,
            )
            detections.append(
                {
                    "class": det_label,
                    "bbox_px": [int(x), int(y), int(w), int(h)],
                    "area_px": float(area),
                    "distance_m": round(dist_m, 3) if dist_m is not None else None,
                    "cx_norm": round(float(cx_norm), 3),
                    "cy_norm": round(float(cy_norm), 3),
                }
            )

    cv2.rectangle(annotated, (0, 0), (iw, 28), (24, 28, 34), -1)
    suffix = f" | {hud_extra}" if hud_extra else ""
    hud = f"unit_0 HW CV | Objects: {len(detections)}{suffix}"
    cv2.putText(annotated, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
    return annotated, detections


def _run_camera_mode(args):
    src = int(args.device) if str(args.device).strip().isdigit() else str(args.device).strip()
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open camera '{args.device}'")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    t0 = time.monotonic()
    frames = 0
    last_vis = None
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            frames += 1
            fps = frames / max(1e-6, time.monotonic() - t0)
            vis, dets = detect_arena_objects(bgr, hud_extra=f"{fps:.1f}FPS")
            last_vis = vis
            if frames % 15 == 1:
                print(json.dumps({"frame": frames, "fps": round(fps, 1), "detections": dets}), flush=True)
            if not args.no_gui:
                cv2.imshow("unit_0 Hardware CV Detector", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            if args.frames > 0 and frames >= args.frames:
                break
    finally:
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()

    if args.save and last_vis is not None:
        cv2.imwrite(args.save, last_vis)
        print(f"Saved annotated frame to {args.save}")


def _run_ros2_mode(args, ros_args):
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    class HardwareCvNode(Node):
        def __init__(self):
            super().__init__("unit0_hw_cv_detector")
            self.latest_depth = None
            self.pwm_text = "PWM=40%"
            self.img_pub = self.create_publisher(Image, "/vision/annotated_image", 10)
            self.det_pub = self.create_publisher(String, "/vision/detections", 10)

            self.create_subscription(Image, args.image_topic, self.on_image, 10)
            if args.image_topic != "/depth_camera/image":
                self.create_subscription(Image, "/depth_camera/image", self.on_image, 10)
            if args.depth_topic:
                self.create_subscription(Image, args.depth_topic, self.on_depth, 10)
            self.create_subscription(String, "/motor/pwm_status", self.on_pwm, 10)
            self.get_logger().info(
                f"unit0_hw_cv_detector listening on {args.image_topic} "
                f"-> /vision/annotated_image (rgb8) & /vision/detections"
            )

        def on_pwm(self, msg):
            self.pwm_text = msg.data

        def on_depth(self, msg):
            try:
                self.latest_depth = decode_depth_image(msg)
            except Exception as exc:
                self.get_logger().warn(f"Depth decode failed: {exc}")
                self.latest_depth = None

        def on_image(self, msg):
            try:
                bgr = decode_image_to_bgr(msg)
            except Exception as exc:
                self.get_logger().error(f"Image decode failed: {exc}")
                return
            annotated, dets = detect_arena_objects(bgr, depth_img=self.latest_depth, hud_extra=self.pwm_text)
            out_img = fill_rgb8_image_message(Image(), annotated, header=msg.header)
            if out_img.header.stamp.sec == 0 and out_img.header.stamp.nanosec == 0:
                out_img.header.stamp = self.get_clock().now().to_msg()
            self.img_pub.publish(out_img)
            self.det_pub.publish(String(data=json.dumps(dets)))

    rclpy.init(args=ros_args)
    node = HardwareCvNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description="unit_0 real-hardware CV detector")
    parser.add_argument("--source", choices=["camera", "ros2"], default="ros2", help="Input source mode")
    parser.add_argument("--device", default="/dev/video0", help="Camera device for --source camera")
    parser.add_argument("--image-topic", default="/camera/image_raw", help="RGB topic for --source ros2")
    parser.add_argument("--depth-topic", default="/depth_camera/depth_image", help="Optional depth topic (empty to disable)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--frames", type=int, default=0, help="Max frames in camera mode (0 = continuous)")
    parser.add_argument("--save", default="", help="Save last annotated frame in camera mode")
    parser.add_argument("--no-gui", action="store_true", help="Disable OpenCV preview window")
    args, ros_args = parser.parse_known_args(argv)

    if args.source == "camera":
        _run_camera_mode(args)
    else:
        _run_ros2_mode(args, ros_args)


if __name__ == "__main__":
    main()
