import numpy as np
import unittest

from tests.printer import print_wrapper
from pyecf import filter

class ScalingMethodTest(unittest.TestCase):

    def gen_data(self):
        size = [5] * 3
        test_data = np.random.normal(size=size)
        return test_data
    
    @print_wrapper
    def test_invalid_type_str(self):
        self.assertRaises(TypeError, filter, self.gen_data(), n_components="lol")

    @print_wrapper
    def test_invalid_type_float(self):
        self.assertRaises(TypeError, filter, self.gen_data(), n_components=1.0)

    @print_wrapper
    def test_invalid_value_negative(self):
        self.assertRaises(ValueError, filter, self.gen_data(), n_components=-1)

    @print_wrapper
    def test_invalid_value_zero(self):
        self.assertRaises(ValueError, filter, self.gen_data(), n_components=0)

if __name__ == "__main__":
    unittest.main()