import os
import numpy as np

from pymatreader import read_mat

def load_erf(path: str) -> np.ndarray:
    n_components = 10
    # ------------- Get and prep data ------------- #
    assr_data = read_mat(os.path.join(path))

    # Extract data from structure
    erf_data = np.stack(assr_data['data']['trial']) * 1e15 # Shape: (n_trials, n_channels, n_times)
    
    # Get trial info and take only active condition (2)
    trialinfo = assr_data['data']['trialinfo']
    erf_act_data = erf_data[trialinfo[:,5] == 2, :,:]

    # Crop data to time window of interest (750 to 1000 ms)
    erf_act_data_cropped = erf_act_data[:,:,750:1001]

    return erf_act_data_cropped