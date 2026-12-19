import unittest
from types import SimpleNamespace

import numpy as np

from unit0_description.image_message_utils import fill_bgr8_image_message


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


if __name__ == "__main__":
    unittest.main()
