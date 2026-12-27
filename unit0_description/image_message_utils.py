"""Small ROS Image serialization & decoding helpers that do not depend on cv_bridge."""

import numpy as np


def fill_bgr8_image_message(message, image, header=None):
    """Fill a sensor_msgs/Image-compatible message with tightly packed BGR8 data.

    `cv_bridge.cv2_to_imgmsg` can fail on some ROS Jazzy installations because
    its cvtype_to_name table omits OpenCV's CV_8UC3 type (value 16). Constructing
    the message fields directly is unambiguous for the BGR uint8 arrays produced
    by this detector and preserves the exact image bytes for both placeholder
    and annotated frames.
    """
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 BGR image, got shape {pixels.shape}")
    if pixels.dtype != np.uint8:
        raise ValueError(f"expected uint8 BGR pixels, got dtype {pixels.dtype}")

    pixels = np.ascontiguousarray(pixels)
    height, width, _ = pixels.shape
    if header is not None:
        message.header = header
    message.height = int(height)
    message.width = int(width)
    message.encoding = "bgr8"
    message.is_bigendian = 0
    message.step = int(width * 3)
    message.data = pixels.tobytes()
    return message


def fill_rgb8_image_message(message, bgr_image, header=None):
    """Fill a sensor_msgs/Image-compatible message with tightly packed RGB8 data.

    Gazebo Harmonic's gz-gui8 ImageDisplay plugin only renders RGB_INT8 (plus
    float/gray/bayer) and drops BGR_INT8 frames with an unsupported-format
    warning. Publishing rgb8 works in Gazebo ImageDisplay, RViz2, and
    rqt_image_view alike.
    """
    pixels = np.asarray(bgr_image)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 BGR image, got shape {pixels.shape}")
    if pixels.dtype != np.uint8:
        raise ValueError(f"expected uint8 BGR pixels, got dtype {pixels.dtype}")

    rgb = np.ascontiguousarray(pixels[:, :, ::-1])
    height, width, _ = rgb.shape
    if header is not None:
        message.header = header
    message.height = int(height)
    message.width = int(width)
    message.encoding = "rgb8"
    message.is_bigendian = 0
    message.step = int(width * 3)
    message.data = rgb.tobytes()
    return message


def decode_image_to_bgr(message):
    """Decode a sensor_msgs/Image-compatible color message to an HxWx3 uint8 BGR ndarray."""
    height = int(message.height)
    width = int(message.width)
    step = int(message.step)
    enc = str(message.encoding).lower()
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image dimensions {width}x{height}")
    if raw.size < height * step:
        raise ValueError(f"image buffer too short: {raw.size} < {height * step}")
    rows = raw[:height * step].reshape(height, step)

    if enc == "rgb8":
        if step < width * 3:
            raise ValueError(f"rgb8 step {step} < {width * 3}")
        rgb = rows[:, :width * 3].reshape(height, width, 3)
        return np.ascontiguousarray(rgb[:, :, ::-1])
    if enc == "bgr8":
        if step < width * 3:
            raise ValueError(f"bgr8 step {step} < {width * 3}")
        return np.ascontiguousarray(rows[:, :width * 3].reshape(height, width, 3))
    if enc == "rgba8":
        if step < width * 4:
            raise ValueError(f"rgba8 step {step} < {width * 4}")
        rgba = rows[:, :width * 4].reshape(height, width, 4)
        return np.ascontiguousarray(rgba[:, :, 2::-1])
    if enc == "bgra8":
        if step < width * 4:
            raise ValueError(f"bgra8 step {step} < {width * 4}")
        bgra = rows[:, :width * 4].reshape(height, width, 4)
        return np.ascontiguousarray(bgra[:, :, :3])
    if enc in ("mono8", "8uc1"):
        if step < width:
            raise ValueError(f"{enc} step {step} < {width}")
        gray = rows[:, :width]
        return np.ascontiguousarray(np.repeat(gray[:, :, None], 3, axis=2))
    raise ValueError(f"unsupported color image encoding: {message.encoding}")


def decode_depth_image(message):
    """Decode a sensor_msgs/Image-compatible depth message (32FC1 or 16UC1) to a 2D ndarray."""
    height = int(message.height)
    width = int(message.width)
    step = int(message.step)
    enc = str(message.encoding).lower()
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid depth dimensions {width}x{height}")
    if raw.size < height * step:
        raise ValueError(f"depth buffer too short: {raw.size} < {height * step}")
    rows = raw[:height * step].reshape(height, step)
    big = bool(getattr(message, "is_bigendian", 0))

    if enc in ("32fc1", "float32"):
        if step < width * 4:
            raise ValueError(f"32FC1 step {step} < {width * 4}")
        dtype = ">f4" if big else "<f4"
        return np.ascontiguousarray(rows[:, :width * 4].view(dtype).reshape(height, width))
    if enc in ("16uc1", "mono16"):
        if step < width * 2:
            raise ValueError(f"16UC1 step {step} < {width * 2}")
        dtype = ">u2" if big else "<u2"
        return np.ascontiguousarray(rows[:, :width * 2].view(dtype).reshape(height, width))
    raise ValueError(f"unsupported depth image encoding: {message.encoding}")


def is_overhead_red_bbox(x, y, w, h, img_w: int = 640, img_h: int = 480) -> bool:
    """Return True when a red bounding box matches an overhead Negotiate bar.

    Uses both horizontal aspect ratio (wide thin bar, even when viewed while pitched
    uphill on a ramp) and upper-frame vertical placement so overhead bars are
    distinguished from tall/narrow floor V-pinch blocks (`RED_OBSTACLE`).
    """
    iw = max(1.0, float(img_w))
    ih = max(1.0, float(img_h))
    bw = float(w)
    bh = max(1.0, float(h))
    aspect = bw / bh
    h_frac = bh / ih
    w_frac = bw / iw
    cy_frac = (float(y) + 0.5 * bh) / ih
    bottom_frac = (float(y) + bh) / ih
    if aspect >= 2.8 and h_frac <= 0.22 and cy_frac <= 0.60:
        return True
    if bottom_frac <= 0.42 and h_frac <= 0.18 and w_frac >= 0.25:
        return True
    return False
