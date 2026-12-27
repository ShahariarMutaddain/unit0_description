import unittest
from types import SimpleNamespace

import numpy as np

from unit0_description.image_message_utils import (
    decode_depth_image,
    decode_image_to_bgr,
    fill_bgr8_image_message,
    fill_rgb8_image_message,
    is_overhead_red_bbox,
)


class ImageMessageSerializationTest(unittest.TestCase):
    def test_populates_sensor_image_fields_and_preserves_bgr_order(self):
        pixels = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8)
        header = object()
        message = fill_bgr8_image_message(SimpleNamespace(), pixels, header=header)

        self.assertIs(message.header, header)
        self.assertEqual((message.height, message.width), (2, 2))
        self.assertEqual(message.encoding, "bgr8")
        self.assertEqual(message.is_bigendian, 0)
        self.assertEqual(message.step, 6)
        self.assertEqual(message.data, pixels.tobytes())
        self.assertEqual(len(message.data), message.height * message.step)

    def test_makes_noncontiguous_image_tightly_packed(self):
        source = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)
        pixels = source[:, ::2, :]
        self.assertFalse(pixels.flags.c_contiguous)

        message = fill_bgr8_image_message(SimpleNamespace(), pixels)

        self.assertEqual((message.height, message.width), (2, 2))
        self.assertEqual(message.step, 6)
        self.assertEqual(message.data, np.ascontiguousarray(pixels).tobytes())

    def test_rejects_non_bgr8_shapes_and_types(self):
        with self.assertRaises(ValueError):
            fill_bgr8_image_message(SimpleNamespace(), np.zeros((4, 4), dtype=np.uint8))
        with self.assertRaises(ValueError):
            fill_bgr8_image_message(SimpleNamespace(), np.zeros((4, 4, 3), dtype=np.float32))

    def test_rgb8_serializer_swaps_bgr_channels_for_gazebo_image_display(self):
        bgr = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        msg = fill_rgb8_image_message(SimpleNamespace(), bgr)
        self.assertEqual(msg.encoding, "rgb8")
        self.assertEqual(msg.step, 6)
        expected_rgb = np.array([[[30, 20, 10], [60, 50, 40]]], dtype=np.uint8)
        self.assertEqual(msg.data, expected_rgb.tobytes())

    def test_decode_image_to_bgr_handles_rgb8_bgr8_and_padded_step(self):
        rgb = np.array([[[30, 20, 10], [60, 50, 40]]], dtype=np.uint8)
        padded = np.hstack([rgb.reshape(1, 6), np.array([[255, 254]], dtype=np.uint8)])
        msg = SimpleNamespace(height=1, width=2, step=8, encoding="rgb8", data=padded.tobytes())
        decoded = decode_image_to_bgr(msg)
        np.testing.assert_array_equal(decoded, np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8))

        bgr_msg = SimpleNamespace(height=1, width=2, step=6, encoding="bgr8", data=decoded.tobytes())
        np.testing.assert_array_equal(decode_image_to_bgr(bgr_msg), decoded)

    def test_decode_depth_image_supports_32fc1_and_16uc1(self):
        depth_f = np.array([[0.5, 1.25], [2.0, 3.5]], dtype=np.float32)
        msg_f = SimpleNamespace(height=2, width=2, step=8, encoding="32FC1", is_bigendian=0, data=depth_f.tobytes())
        np.testing.assert_allclose(decode_depth_image(msg_f), depth_f)

        depth_u = np.array([[500, 1250], [2000, 3500]], dtype=np.uint16)
        msg_u = SimpleNamespace(height=2, width=2, step=4, encoding="16UC1", is_bigendian=0, data=depth_u.tobytes())
        np.testing.assert_array_equal(decode_depth_image(msg_u), depth_u)

    def test_is_overhead_red_bbox_distinguishes_bar_from_pinch_block(self):
        # Overhead bar on flat deck (d=0.55 m): full-width thin horizontal red strip in upper frame
        self.assertTrue(is_overhead_red_bbox(0, 78, 640, 30, 640, 480))
        # Overhead bar seen while pitched uphill 15 deg (center shifts down to ~238 px, still very wide/thin!)
        self.assertTrue(is_overhead_red_bbox(40, 227, 560, 24, 640, 480))
        # Tall narrow floor V-pinch block (aspect ~0.4) must NOT classify as overhead bar
        self.assertFalse(is_overhead_red_bbox(80, 147, 67, 166, 640, 480))
        # Square test obstacle (100x100) must NOT classify as overhead bar
        self.assertFalse(is_overhead_red_bbox(40, 120, 100, 100, 640, 480))


if __name__ == "__main__":
    unittest.main()
