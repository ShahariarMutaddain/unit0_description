#!/usr/bin/env python3
"""Real-hardware USB/UVC (V4L2) camera publisher for unit_0 on ROS 2 Jazzy.

Publishes tightly packed `rgb8` `sensor_msgs/Image` and pinhole `CameraInfo`
using unit_0's pure-NumPy serializer (`image_message_utils.py`) with ZERO
`cv_bridge` dependency. Supports automatic reconnect on USB glitches.

Examples:
  python3 hardware/perception/camera/camera_node.py --device /dev/video0 \
      --topic /camera/image_raw --width 640 --height 480 --fps 15
  python3 hardware/perception/camera/camera_node.py --device 0 \
      --topic /depth_camera/image --frame-id depth_camera_optical_frame
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Resolve unit0_description/image_message_utils.py whether run from repo or installed.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from unit0_description.image_message_utils import fill_rgb8_image_message
except ImportError:
    from image_message_utils import fill_rgb8_image_message  # type: ignore


def parse_device_arg(device):
    """Return int camera index if numeric string, else device path string."""
    text = str(device).strip()
    if text.isdigit():
        return int(text)
    return text


def build_pinhole_camera_info_dict(width, height, horizontal_fov_rad=1.22):
    """Compute approximate pinhole intrinsics matching unit_0_gazebo.urdf defaults.

    Gazebo baseline: 640x480, horizontal_fov=1.22 rad (~69.9 deg). Replace with
    calibrated values from `camera_calibration` for accurate metric vision.
    """
    w = int(width)
    h = int(height)
    fx = (0.5 * w) / math.tan(0.5 * float(horizontal_fov_rad))
    fy = fx
    cx = 0.5 * w
    cy = 0.5 * h
    return {
        "width": w,
        "height": h,
        "distortion_model": "plumb_bob",
        "d": [0.0, 0.0, 0.0, 0.0, 0.0],
        "k": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0],
    }


def open_uvc_camera(device, width, height, fps, fourcc="MJPG"):
    """Open a V4L2/UVC camera via OpenCV with low-latency buffering."""
    src = parse_device_arg(device)
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return None
    if fourcc and len(fourcc) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, float(fps))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _camera_info_topic_for(image_topic):
    base = image_topic.rstrip("/")
    if base.endswith("/image_raw"):
        return base[: -len("/image_raw")] + "/camera_info"
    if base.endswith("/image"):
        return base[: -len("/image")] + "/camera_info"
    return base + "/camera_info"


def main(argv=None):
    parser = argparse.ArgumentParser(description="unit_0 ROS 2 Jazzy USB/UVC camera publisher")
    parser.add_argument("--device", default="/dev/video0", help="V4L2 device path or index (default: /dev/video0)")
    parser.add_argument("--topic", default="/camera/image_raw", help="Image topic (e.g. /camera/image_raw or /depth_camera/image)")
    parser.add_argument("--info-topic", default="", help="Optional CameraInfo topic override")
    parser.add_argument("--frame-id", default="depth_camera_optical_frame", help="Header frame_id")
    parser.add_argument("--width", type=int, default=640, help="Frame width in pixels (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Frame height in pixels (default: 480)")
    parser.add_argument("--fps", type=float, default=15.0, help="Target capture FPS (default: 15)")
    parser.add_argument("--hfov", type=float, default=1.22, help="Horizontal FOV in rad (default: 1.22, matches URDF)")
    parser.add_argument("--fourcc", default="MJPG", help="V4L2 FOURCC (MJPG lowers USB bandwidth on Pi 5)")
    args, ros_args = parser.parse_known_args(argv)

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image

    class CameraNode(Node):
        def __init__(self):
            super().__init__("unit0_hw_camera")
            self.declare_parameter("device", str(args.device))
            self.declare_parameter("topic", str(args.topic))
            self.declare_parameter("frame_id", str(args.frame_id))
            self.declare_parameter("width", int(args.width))
            self.declare_parameter("height", int(args.height))
            self.declare_parameter("fps", float(args.fps))
            self.declare_parameter("hfov", float(args.hfov))
            self.declare_parameter("fourcc", str(args.fourcc))

            self.device = str(self.get_parameter("device").value)
            self.image_topic = str(self.get_parameter("topic").value)
            self.info_topic = args.info_topic or _camera_info_topic_for(self.image_topic)
            self.frame_id = str(self.get_parameter("frame_id").value)
            self.width = int(self.get_parameter("width").value)
            self.height = int(self.get_parameter("height").value)
            self.fps = max(1.0, float(self.get_parameter("fps").value))
            self.hfov = float(self.get_parameter("hfov").value)
            self.fourcc = str(self.get_parameter("fourcc").value)

            self.img_pub = self.create_publisher(Image, self.image_topic, 10)
            self.info_pub = self.create_publisher(CameraInfo, self.info_topic, 10)

            self.cap = None
            self.fail_streak = 0
            self.next_reconnect_t = 0.0
            self._open_camera()

            self.create_timer(1.0 / self.fps, self._capture_and_publish)
            self.get_logger().info(
                f"unit0_hw_camera: dev={self.device} {self.width}x{self.height}@{self.fps:.1f}fps "
                f"-> {self.image_topic} (rgb8, pure NumPy) + {self.info_topic}"
            )

        def _open_camera(self):
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.cap = open_uvc_camera(self.device, self.width, self.height, self.fps, self.fourcc)
            if self.cap is not None:
                self.fail_streak = 0
                actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self.get_logger().info(f"Opened camera {self.device} ({actual_w}x{actual_h})")
            else:
                self.next_reconnect_t = time.monotonic() + 2.0
                self.get_logger().warn(f"Camera {self.device} unavailable; retrying in 2.0 s")

        def _capture_and_publish(self):
            if self.cap is None:
                if time.monotonic() >= self.next_reconnect_t:
                    self._open_camera()
                return

            ok, bgr = self.cap.read()
            if not ok or bgr is None or bgr.size == 0:
                self.fail_streak += 1
                if self.fail_streak >= 10:
                    self.get_logger().warn(f"Lost frames on {self.device}; reconnecting...")
                    self._open_camera()
                return
            self.fail_streak = 0

            if bgr.ndim == 2:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
            elif bgr.shape[2] == 4:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

            now_msg = self.get_clock().now().to_msg()
            img_msg = fill_rgb8_image_message(Image(), np.ascontiguousarray(bgr))
            img_msg.header.stamp = now_msg
            img_msg.header.frame_id = self.frame_id
            self.img_pub.publish(img_msg)

            h, w = bgr.shape[:2]
            info_d = build_pinhole_camera_info_dict(w, h, horizontal_fov_rad=self.hfov)
            ci = CameraInfo()
            ci.header.stamp = now_msg
            ci.header.frame_id = self.frame_id
            ci.width = info_d["width"]
            ci.height = info_d["height"]
            ci.distortion_model = info_d["distortion_model"]
            ci.d = info_d["d"]
            ci.k = info_d["k"]
            ci.r = info_d["r"]
            ci.p = info_d["p"]
            self.info_pub.publish(ci)

        def destroy_node(self):
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            super().destroy_node()

    rclpy.init(args=ros_args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
