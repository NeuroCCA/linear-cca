import numpy as np
import unittest

from itertools import product
from parameterized import parameterized
from typing import Optional
from tests.printer import print_wrapper
from pyecf import filter, SCALING_METHOD_OPTIONS, SCALING_REFERENCE_OPTIONS

class PermutationTest(unittest.TestCase):

    def gen_data(self):
        size = [50,5,10]
        test_data = np.random.normal(size=size)
        return test_data
        
    
    @parameterized.expand(list(product(SCALING_METHOD_OPTIONS, SCALING_REFERENCE_OPTIONS)))
    @print_wrapper
    def test_options_grid(self, scaling_method: str, scaling_reference: str):
        data = self.gen_data()
        print(f"Testing scaling_method: {scaling_method} with scaling_reference {scaling_reference}.")        
        result = filter(data,
                        scaling_method=scaling_method,
                        scaling_reference=scaling_reference)
        assert type(result) is np.ndarray
        assert result.shape == data.shape[1:]

if __name__ == "__main__":
    unittest.main()