import numpy as np

from pyecf import filter

data = np.random.normal(size=[5] * 3)
filtered_result = filter(data,
                         n_components=6)

print(filtered_result)

