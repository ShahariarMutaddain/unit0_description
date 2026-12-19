"""Small ROS Image serialization helpers that do not depend on cv_bridge."""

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
