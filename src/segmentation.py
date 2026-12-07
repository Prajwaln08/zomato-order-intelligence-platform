"""Customer segmentation: K-Means sweep with WCSS and the Dunn index."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans

from src.cleaning import SEED


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Minimum distance between points of different clusters / maximum distance between points of the same cluster."""
    d = squareform(pdist(X))
    same = labels[:, None] == labels[None, :]
    return d[~same].min() / d[same].max()


def kmeans_sweep(X: np.ndarray, ks=range(2, 8)) -> tuple[pd.DataFrame, dict]:
    """WCSS (inertia) and Dunn index for every K; returns the table and the fitted models."""
    models = {k: KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X) for k in ks}
    table = pd.DataFrame([{"K": k, "wcss": m.inertia_, "dunn_index": dunn_index(X, m.labels_)} for k, m in models.items()])
    return table, models
