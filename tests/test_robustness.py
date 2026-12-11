
import unittest
import numpy as np

from src.robustness import dim, blur, wrap_detector


class TestRobustness(unittest.TestCase):

    def setUp(self):
        self.image = np.full((10, 10, 3), 200, dtype=np.uint8)

    def test_dim(self):
        result = dim(self.image, 0.6)
        self.assertEqual(result.shape, self.image.shape)
        self.assertTrue(np.all(result == 120))

    def test_blur(self):
        result = blur(self.image, 5)
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_invalid_factor(self):
        with self.assertRaises(ValueError):
            dim(self.image, 1.5)

    def test_invalid_blur_size(self):
        with self.assertRaises(ValueError):
            blur(self.image, 4)

    def test_wrap_detector(self):
        def detector(image):
            self.assertTrue(np.all(image == 120))
            return [[1, 1, 5, 5, 0.9]]

        wrapped = wrap_detector(
            detector, lambda img: dim(img, 0.6)
        )
        result = wrapped(self.image)

        self.assertEqual(result, [[1, 1, 5, 5, 0.9]])
        self.assertTrue(np.all(self.image == 200))


if __name__ == "__main__":
    unittest.main()
