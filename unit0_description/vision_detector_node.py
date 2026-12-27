#!/usr/bin/env python3
"""
Computer Vision Object Detector for unit_0 Depth_Camera in RMRC 2026C Arena.

Identifies arena objects from RGB-D camera stream:
  - RED_OBSTACLE     : Red Pinch-Point V-obstacles (floor-mounted)
  - RED_OVERHEAD_BAR : Red Negotiate overhead bars (horizontal upper bar)
  - GREEN_TARGET     : Green OMNI / LINEAR targets & Green goal pad
  - BLUE_TARGET      : Blue OMNI / LINEAR targets & Blue start zone
  - WOOD_KRAIL       : Wooden 10 cm K-Rail hurdles / ramp rails

Subscribes:
  /depth_camera/image_raw       (sensor_msgs/Image)
  /depth_camera/depth/image_raw (sensor_msgs/Image)
  /motor/pwm_status             (std_msgs/String)

Publishes:
  /vision/annotated_image       (sensor_msgs/Image)        -> view in RViz2 Image panel!
  /vision/detections            (std_msgs/String)          -> JSON summary
  /vision/markers               (visualization_msgs/MarkerArray) -> 3D labels in RViz2
"""

import json
import shutil
import subprocess
import time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
try:
    # Works when imported as a package from the source tree.
    from .image_message_utils import (
        decode_depth_image,
        decode_image_to_bgr,
        fill_rgb8_image_message,
        is_overhead_red_bbox,
    )
except ImportError:
    # The ament_cmake install places this helper beside the executable script.
    from image_message_utils import (
        decode_depth_image,
        decode_image_to_bgr,
        fill_rgb8_image_message,
        is_overhead_red_bbox,
    )
from std_msgs.msg import String, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


CLASS_DEFS = [
    ("RED_OBSTACLE", [(0, 110, 70, 10, 255, 255), (165, 110, 70, 180, 255, 255)], (0, 50, 240), 700),
    ("GREEN_TARGET", [(42, 70, 60, 88, 255, 255)], (40, 210, 60), 700),
    ("BLUE_TARGET",  [(95, 90, 60, 130, 255, 255)], (240, 140, 30), 900),
    ("WOOD_KRAIL",   [(10, 55, 90, 26, 190, 235)], (50, 180, 230), 1800),
]


class VisionDetectorNode(Node):
    def __init__(self):
        super().__init__("unit0_vision_detector")
        self.declare_parameter("show_window", False)
        self.show_window = bool(self.get_parameter("show_window").value)
        self.latest_depth = None
        self.pwm_text = "PWM=40%"

        self.img_pub = self.create_publisher(Image, "/vision/annotated_image", 10)
        self.det_pub = self.create_publisher(String, "/vision/detections", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/vision/markers", 10)

        self.create_subscription(Image, "/depth_camera/depth_image", self.on_depth, 10)
        self.create_subscription(Image, "/depth_camera/depth/image_raw", self.on_depth, 10)
        self.create_subscription(Image, "/depth_camera/image", self.on_image, 10)
        self.create_subscription(Image, "/depth_camera/image_raw", self.on_image, 10)
        self.create_subscription(String, "/motor/pwm_status", self.on_pwm, 10)
        self.got_frame = False
        self.frame_count = 0
        self.last_log_t = time.monotonic()
        self.last_save_t = 0.0
        self.win_name = "unit_0 Computer Vision (40% PWM)"
        self.win_ready = False
        self.fallback_proc = None
        if self.show_window:
            self._init_cv_window()
        self.create_timer(0.15, self.refresh_wait_window)
        self.create_timer(0.50, self.publish_wait_image)
        self.create_timer(2.0, self.log_heartbeat)
        self.get_logger().info("unit0_vision_detector ready on /depth_camera/image & /depth_camera/image_raw")

    def publish_wait_image(self):
        # Keep the Gazebo ImageDisplay panel alive even before the first sensor frame.
        if self.got_frame:
            return
        canvas = np.full((480, 640, 3), 28, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (640, 42), (18, 22, 28), -1)
        cv2.putText(canvas, "unit_0 COMPUTER VISION", (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (235, 240, 245), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Waiting for Gazebo RGB-D frames...", (95, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (120, 210, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Input: /depth_camera/image", (165, 265),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 190, 200), 1, cv2.LINE_AA)
        out = fill_rgb8_image_message(Image(), canvas)
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "depth_camera_link"
        self.img_pub.publish(out)

    def _init_cv_window(self):
        try:
            cv2.startWindowThread()
            cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.win_name, 800, 600)
            self.win_ready = True
        except Exception as e:
            self.get_logger().warn(f"OpenCV GUI failed ({e}); launching rqt_image_view fallback")
            self.show_window = False
            if shutil.which("ros2") and self.fallback_proc is None:
                try:
                    self.fallback_proc = subprocess.Popen(
                        ["ros2", "run", "rqt_image_view", "rqt_image_view", "/vision/annotated_image"]
                    )
                except Exception:
                    pass

    def log_heartbeat(self):
        if not self.got_frame:
            self.get_logger().warn("[CV] 0 camera frames received yet on /depth_camera/image (check Gazebo sensors)")
        else:
            self.get_logger().info(f"[CV] Streaming OK: {self.frame_count} frames received")

    def refresh_wait_window(self):
        if self.show_window and self.win_ready and not self.got_frame:
            try:
                canvas = np.full((480, 640, 3), 28, dtype=np.uint8)
                cv2.rectangle(canvas, (0, 0), (640, 36), (18, 22, 28), -1)
                cv2.putText(canvas, f"unit_0 Computer Vision | {self.pwm_text}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 245), 1, cv2.LINE_AA)
                cv2.putText(canvas, "Waiting for Gazebo camera stream...", (140, 230),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (120, 210, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, "Topic: /depth_camera/image", (195, 265),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 190, 200), 1, cv2.LINE_AA)
                cv2.imshow(self.win_name, canvas)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warn(f"CV window unavailable ({e}); trying rqt_image_view fallback")
                self.show_window = False
                if shutil.which("ros2") and self.fallback_proc is None:
                    try:
                        self.fallback_proc = subprocess.Popen(
                            ["ros2", "run", "rqt_image_view", "rqt_image_view", "/vision/annotated_image"]
                        )
                    except Exception:
                        pass

    def on_pwm(self, msg: String):
        self.pwm_text = msg.data

    def on_depth(self, msg: Image):
        try:
            self.latest_depth = decode_depth_image(msg)
        except Exception as exc:
            self.get_logger().warn(f"[CV] Depth decode error ({exc})")
            self.latest_depth = None

    def sample_depth_m(self, x: int, y: int, w: int, h: int):
        if self.latest_depth is None:
            return None
        dh, dw = self.latest_depth.shape[:2]
        x0 = max(0, min(dw - 1, x + w // 4))
        x1 = max(x0 + 1, min(dw, x + 3 * w // 4))
        y0 = max(0, min(dh - 1, y + h // 4))
        y1 = max(y0 + 1, min(dh, y + 3 * h // 4))
        roi = self.latest_depth[y0:y1, x0:x1].astype(np.float32)
        if self.latest_depth.dtype == np.uint16:
            roi = roi * 0.001
        valid = roi[np.isfinite(roi) & (roi > 0.05) & (roi < 7.5)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def on_image(self, msg: Image):
        try:
            bgr = decode_image_to_bgr(msg)
        except Exception as exc:
            self.get_logger().error(f"[CV] Failed to decode incoming camera image ({exc})")
            return
        self.got_frame = True
        self.frame_count += 1
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ih, iw = bgr.shape[:2]
        kernel = np.ones((5, 5), np.uint8)

        detections = []
        ma = MarkerArray()
        mid = 0

        for label, ranges, bgr_col, min_area in CLASS_DEFS:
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
                # Distinguish horizontal overhead Negotiate bars from floor V-pinch blocks
                det_label = label
                draw_col = bgr_col
                if label == "RED_OBSTACLE" and is_overhead_red_bbox(x, y, w, h, iw, ih):
                    det_label = "RED_OVERHEAD_BAR"
                    draw_col = (0, 140, 255)

                # Ignore floor-wide background detections taking >65% of bottom frame unless pad
                dist_m = self.sample_depth_m(x, y, w, h)
                dist_txt = f"{dist_m:.2f}m" if dist_m is not None else "?m"

                cx_norm = ((x + 0.5 * w) - 0.5 * iw) / (0.5 * iw)
                cy_norm = ((y + 0.5 * h) - 0.5 * ih) / (0.5 * ih)

                cv2.rectangle(bgr, (x, y), (x + w, y + h), draw_col, 2)
                tag = f"{det_label} ({dist_txt})"
                cv2.putText(
                    bgr, tag, (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, draw_col, 2, cv2.LINE_AA
                )
                detections.append({
                    "class": det_label,
                    "bbox_px": [int(x), int(y), int(w), int(h)],
                    "area_px": float(area),
                    "distance_m": round(dist_m, 3) if dist_m is not None else None,
                    "cx_norm": round(float(cx_norm), 3),
                    "cy_norm": round(float(cy_norm), 3),
                })

                if dist_m is not None and dist_m < 4.5:
                    py_cam = -cx_norm * dist_m * 0.65
                    pz_cam = -cy_norm * dist_m * 0.48
                    m = Marker()
                    m.header = msg.header
                    m.header.frame_id = "depth_camera_link"
                    m.ns = "cv_detections"
                    m.id = mid
                    mid += 1
                    m.type = Marker.TEXT_VIEW_FACING
                    m.action = Marker.ADD
                    m.pose.position.x = dist_m
                    m.pose.position.y = py_cam
                    m.pose.position.z = pz_cam + 0.08
                    m.pose.orientation.w = 1.0
                    m.scale.z = 0.07
                    m.color = ColorRGBA(
                        r=draw_col[2] / 255.0, g=draw_col[1] / 255.0, b=draw_col[0] / 255.0, a=0.95
                    )
                    m.text = tag
                    ma.markers.append(m)

        # HUD overlay bar
        cv2.rectangle(bgr, (0, 0), (iw, 28), (24, 28, 34), -1)
        hud = f"unit_0 CV | Objects: {len(detections)} | {self.pwm_text}"
        cv2.putText(bgr, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

        # Publish rgb8 directly: Gazebo Harmonic's gz-gui8 ImageDisplay only
        # renders RGB_INT8 (dropping BGR_INT8 frames), and avoids cv_bridge
        # CV_8UC3 KeyError issues on ROS Jazzy / OpenCV / NumPy 2.x.
        out_img = fill_rgb8_image_message(Image(), bgr, header=msg.header)
        if out_img.header.stamp.sec == 0 and out_img.header.stamp.nanosec == 0:
            out_img.header.stamp = self.get_clock().now().to_msg()
        self.img_pub.publish(out_img)
        self.det_pub.publish(String(data=json.dumps(detections)))
        self.marker_pub.publish(ma)

        now = time.monotonic()
        if now - self.last_save_t > 1.0:
            self.last_save_t = now
            try:
                cv2.imwrite("/tmp/unit0_cv_latest.jpg", bgr)
            except Exception:
                pass

        if self.show_window and self.win_ready:
            try:
                cv2.imshow(self.win_name, bgr)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warn(f"CV window unavailable ({e}); switching to rqt_image_view")
                self.show_window = False
                if shutil.which("ros2") and self.fallback_proc is None:
                    try:
                        self.fallback_proc = subprocess.Popen(
                            ["ros2", "run", "rqt_image_view", "rqt_image_view", "/vision/annotated_image"]
                        )
                    except Exception:
                        pass


def main():
    rclpy.init()
    node = VisionDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
