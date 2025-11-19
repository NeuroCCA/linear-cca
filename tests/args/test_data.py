import numpy as np
import unittest

from tests.printer import print_wrapper
from pyecf import filter

class DataTest(unittest.TestCase):

    @print_wrapper
    def test_invalid_type(self):
        self.assertRaises(TypeError, filter, "")

    @print_wrapper
    def test_invalid_shape(self):
        for dim in range(10):
            print(f" - Running dim = {dim}.")
            size = [5] * dim
            data = np.random.normal(size=size)

            if dim != 3:
                self.assertRaises(ValueError, filter, data)

if __name__ == "__main__":
    unittest.main()