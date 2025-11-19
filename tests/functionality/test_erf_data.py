import numpy as np
import os
import unittest

from tests.printer import print_wrapper
from pathlib import Path
from pymatreader import read_mat
from sklearn.cross_decomposition import CCA
from pyecf import filter

class ErfDataTest(unittest.TestCase):

    def cca_mean_stdev_rescale(self, data: np.ndarray, n_components: int):
        n_trials, n_channels, n_times = data.shape        

        # Reshape data for CCA
        # Matrix X: concatenate all trials (channels x (trials*timepoints))
        X = np.transpose(data, (1,0,2)).reshape((n_channels, n_trials*n_times))

        # Matrix Y: repeat average signal for each trial (channels x (trials*timepoints))
        Y = np.transpose(np.repeat(data.mean(0, keepdims=True),n_trials,0), (1,0,2)).reshape((n_channels, n_trials*n_times))

        X_mean = X.mean(axis=0).reshape((n_trials, n_times)).mean(0)
        mu_mean = X_mean.mean()
        sigma_mean = X_mean.std()

        # ------------- Perform manual CCA filtering ------------- #
        cca = CCA(n_components=n_components)

        # Fit CCA (note: scikit-learn expects samples x features, so we transpose)
        cca.fit(X.T, Y.T)

        # Transform the trial data
        erf_act_data_cca = cca.transform(X.T)
        X_cca = erf_act_data_cca.T.reshape((n_components, n_trials, n_times)).mean(axis=1) # pyright: ignore[reportAttributeAccessIssue]

        sigma_cca = X_cca.std(axis=1, keepdims=True)
        X_cca_centred = X_cca - X_cca.mean(axis=1, keepdims=True)
        X_cca_scaled = X_cca_centred * (sigma_mean / sigma_cca) + mu_mean
        return X_cca_scaled
    
    @print_wrapper
    def test_erf_data(self):

        n_components = 10
        # ------------- Get and prep data ------------- #
        data_path = Path.cwd() / "data"
        data_dir = str(data_path)
        assr_data = read_mat(os.path.join(data_dir,"P1_ASSR_final.mat"))

        # Extract data from structure
        erf_data = np.stack(assr_data['data']['trial']) * 1e15 # Shape: (n_trials, n_channels, n_times)
        # Get trial info and take only active condition (2)
        trialinfo = assr_data['data']['trialinfo']
        erf_act_data = erf_data[trialinfo[:,5] == 2, :,:]

        # Crop data to time window of interest (750 to 1000 ms)
        erf_act_data_cropped = erf_act_data[:,:,750:1001]

        X_cca_scaled = self.cca_mean_stdev_rescale(erf_act_data_cropped, n_components)

        # ------------- Use package's filtering ------------- #
        other_X_cca_scaled = filter(erf_act_data_cropped,
                                    scaling_reference="mean",
                                    scaling_method="stdev",
                                    n_components=n_components)

        # ------------- Test ------------- #
        is_different = np.any(np.round(X_cca_scaled, 4) != np.round(other_X_cca_scaled,4))
        assert not is_different

if __name__ == "__main__":
    unittest.main()