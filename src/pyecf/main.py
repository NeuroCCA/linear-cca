import numpy as np
import warnings

from sklearn.cross_decomposition import CCA
from typing import Optional

SCALING_REFERENCE_OPTIONS = ["mean", "median", "channels", None]
SCALING_METHOD_OPTIONS = ["stdev", "minmax", None]

def filter(data: np.ndarray,
           scaling_reference: Optional[str] = "mean",
           scaling_method: Optional[str] = "stdev",
           n_components: int = 5):
    
    if type(data) is not np.ndarray:
        raise TypeError("data must be a numpy ndarray.")
    
    if data.ndim != 3:
        raise ValueError("data must be three-dimensional array of (trials, channels, times).")
    
    if type(scaling_reference) is not str and scaling_reference is not None:
        raise TypeError("scaling_reference must be a string or None type.")
    
    if scaling_reference not in SCALING_REFERENCE_OPTIONS:
        raise ValueError(f"scaling_reference must be one of {SCALING_REFERENCE_OPTIONS}.")

    if type(scaling_method) is not str and scaling_method is not None:
        raise TypeError("scaling_method must be a string or None type.")
    
    if scaling_method not in SCALING_METHOD_OPTIONS:
        raise ValueError(f"scaling_method must be one of {SCALING_METHOD_OPTIONS}.")
    
    if scaling_method is not None and scaling_reference is None:
        warnings.warn(f"Setting a scaling_method without a scaling_reference will result in no scaling.")
    
    if type(n_components) is not int:
        raise TypeError("n_components must be an integer.")
    
    if n_components <= 0:
        raise ValueError("n_components must be a positive integer.")

    n_trials, n_channels, n_times = data.shape

    if n_components > n_channels:
        warnings.warn(f"n_components specifies is greater than the number of channels. Clipping n_components to channels (n_components = {n_channels}).")
        n_components = n_channels

    new_shape = (n_channels, n_trials * n_times)    
    X = np.transpose(data,(1,0,2)).reshape(new_shape)
    Y = (np.transpose(
            np.repeat(data.mean(0, keepdims=True), n_trials, 0),
            (1,0,2))
        .reshape(new_shape))
    cca = CCA(n_components = n_components)
    cca.fit(X.T, Y.T)
    X_cca = cca.transform(X.T)
    cca_mean = X_cca.T.reshape((n_components, n_trials, n_times)).mean(axis=1) # pyright: ignore[reportAttributeAccessIssue]

    if scaling_method is None or scaling_reference is None:
        return cca_mean

    scaled_cca_data = __apply_scaling(data=data,
                                      cca_data=cca_mean,
                                      scaling_method=scaling_method,
                                      scaling_reference=scaling_reference)
    return scaled_cca_data

def __apply_scaling(data: np.ndarray,
                    cca_data: np.ndarray,
                    scaling_method: Optional[str],
                    scaling_reference: Optional[str]) -> np.ndarray:

    new_scaling_factor = 1
    cca_scaling_factors = np.full(shape=cca_data.shape[0], fill_value=1)
    reference_data = None
    new_centre = 0

    match scaling_reference:
        case "mean":
            reference_data = data.mean(axis=(1,0))
            new_centre = reference_data.mean()
        case "median":
            reference_data = np.median(data, axis=(1,0))
            new_centre = np.median(reference_data)
        case "channels":
            new_centre = data.mean()
        
    if reference_data is None:    
        match scaling_method:
            case "stdev":            
                new_scaling_factor = data.std(axis=(0,2)).mean()
                cca_scaling_factors = cca_data.std(axis=1, keepdims=True)

            case "minmax":                
                new_scaling_factor = data.max(axis=(0,2)).mean() - data.min(axis=(0,2)).mean()
                cca_scaling_factors = __get_minmax(cca_data)
            
    else:
        match scaling_method:
            case "stdev":
                new_scaling_factor = reference_data.std()
                cca_scaling_factors = cca_data.std(axis=1, keepdims=True)

            case "minmax":
                new_scaling_factor = reference_data.max() - reference_data.min()
                cca_scaling_factors = __get_minmax(cca_data)

    cca_centred = cca_data - cca_data.mean(axis=1, keepdims=True)
    cca_scaled = cca_centred * (new_scaling_factor / cca_scaling_factors) + new_centre
    return cca_scaled
                                
def __get_minmax(data: np.ndarray) -> np.ndarray:
    mean_channel_max = data.max(axis=1, keepdims=True)
    mean_channel_min = data.min(axis=1, keepdims=True)
    scaling_factors = mean_channel_max - mean_channel_min
    return scaling_factors