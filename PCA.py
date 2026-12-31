
import numpy as np


class MyPCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit_transform(self, X):

        self.mean = np.mean(X, axis=0)
        translated_X = X - self.mean
        e_values, e_vectors = np.linalg.eigh(np.cov(translated_X.T))
        e_ind_order = np.flip(e_values.argsort())
        e_values = e_values[e_ind_order]
        e_vectors = e_vectors.T[e_ind_order]
        principal_components = np.take(e_vectors, np.arange(self.n_components), axis=0)
        self.components = principal_components
        return np.matmul(translated_X, principal_components.T)
