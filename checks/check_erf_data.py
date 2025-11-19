import numpy as np
import os
import plotext as plt

from pathlib import Path
from pymatreader import read_mat
from sklearn.cross_decomposition import CCA
from pyecf import filter

data_path = Path.cwd() / "data"
print(data_path.absolute())

data_dir = str(data_path)
cca_data = read_mat(os.path.join(data_dir,"P1_CCA.mat"))
assr_data = read_mat(os.path.join(data_dir,"P1_ASSR_final.mat"))

# Extract data from structure
erf_data = np.stack(assr_data['data']['trial']) * 1e15 # Shape: (n_trials, n_channels, n_times)
# Get trial info and take only active condition (2)
trialinfo = assr_data['data']['trialinfo']
erf_act_data = erf_data[trialinfo[:,5] == 2, :,:]

# Crop data to time window of interest (750 to 1000 ms)
erf_act_data_cropped = erf_act_data[:,:,750:1001]

n_trials, n_channels, n_times = erf_act_data_cropped.shape

# Reshape data for CCA
# Matrix X: concatenate all trials (channels x (trials*timepoints))
X = np.transpose(erf_act_data_cropped, (1,0,2)).reshape((n_channels, n_trials*n_times))

# Matrix Y: repeat average signal for each trial (channels x (trials*timepoints))
Y = np.transpose(np.repeat(erf_act_data_cropped.mean(0, keepdims=True),n_trials,0), (1,0,2)).reshape((n_channels, n_trials*n_times))

#-------------------------------------------------------------%
#--------------- canonical correlation ---------------%
# Initialize CCA
cca = CCA(n_components=1)

# Fit CCA (note: scikit-learn expects samples x features, so we transpose)
cca.fit(X.T, Y.T)

# Get canonical weights
A = cca.x_weights_  # Equivalent to A in MATLAB
B = cca.y_weights_  # Equivalent to B in MATLAB

# Transform the trial data
erf_act_data_cca = cca.transform(X.T)
X_mean = X.mean(axis=0).reshape((n_trials, n_times)).mean(0)
X_cca = erf_act_data_cca.reshape((n_trials, n_times)).mean(0) # pyright: ignore[reportAttributeAccessIssue]
mu_mean = X_mean.mean()
sigma_mean = X_mean.std()    
sigma_cca = X_cca.std()
X_cca_centred = X_cca - X_cca.mean()
X_cca_scaled = X_cca_centred * (sigma_mean / sigma_cca) + mu_mean

other_X_cca_scaled = filter(erf_act_data_cropped,
                            scaling_reference="mean",
                            scaling_method="stdev",
                            n_components=1)

differences = np.flatnonzero(np.round(X_cca_scaled, 4) == np.round(other_X_cca_scaled,4))
print(np.transpose(differences))