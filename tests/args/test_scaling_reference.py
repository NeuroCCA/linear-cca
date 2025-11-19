import numpy as np
import unittest

from tests.printer import print_wrapper
from pyecf import filter

class ScalingReferenceTest(unittest.TestCase):

    def gen_data(self):
        size = [5] * 3
        test_data = np.random.normal(size=size)
        return test_data
    
    @print_wrapper
    def test_invalid_type(self):
        self.assertRaises(TypeError, filter, self.gen_data(), 1)

    @print_wrapper
    def test_invalid_option(self):
        self.assertRaises(ValueError, filter, self.gen_data(), "magic")

if __name__ == "__main__":
    unittest.main()