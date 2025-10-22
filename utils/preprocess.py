import numpy as np

def normalize_features(X):
    """Simple mean-variance normalization."""
    X = np.array(X)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    return (X - mean) / std
