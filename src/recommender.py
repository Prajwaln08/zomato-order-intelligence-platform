"""Item-based collaborative filtering with user-mean centring and cosine similarity."""
import numpy as np
import pandas as pd


class ItemCF:
    """Neighbours of (u, i): restaurants u rated with positive similarity to i, top-k by similarity (ties -> smaller id).
    Prediction = u's mean + sum(sim * centred rating) / sum(|sim|); fallbacks: u's mean, then the global mean."""

    def __init__(self, n_users: int, n_items: int, k: int = 10):
        self.n_users, self.n_items, self.k = n_users, n_items, k

    def fit(self, ratings: pd.DataFrame) -> "ItemCF":
        u, i, r = ratings.user_id.to_numpy() - 1, ratings.restaurant_id.to_numpy() - 1, ratings.rating.to_numpy(float)
        self.rated = np.zeros((self.n_users, self.n_items), bool)
        self.rated[u, i] = True
        sums = np.bincount(u, weights=r, minlength=self.n_users)
        counts = np.bincount(u, minlength=self.n_users)
        self.user_mean = np.divide(sums, counts, out=np.full(self.n_users, np.nan), where=counts > 0)
        self.global_mean = r.mean()
        self.centred = np.zeros((self.n_users, self.n_items))
        self.centred[u, i] = r - self.user_mean[u]                     # unrated entries stay 0
        norms = np.linalg.norm(self.centred, axis=0)
        self.sim = (self.centred.T @ self.centred) / np.where(np.outer(norms, norms) > 0, np.outer(norms, norms), 1)
        np.fill_diagonal(self.sim, 0)
        return self

    def predict_user(self, user: int, items: np.ndarray) -> np.ndarray:
        """Predictions for one user (1-based id) and an array of 1-based restaurant ids."""
        u = user - 1
        if np.isnan(self.user_mean[u]):
            return np.full(len(items), self.global_mean)
        rated = np.flatnonzero(self.rated[u])                            # ascending ids, so a stable sort breaks ties by id
        s = self.sim[np.asarray(items)[:, None] - 1, rated[None, :]]
        s = np.where(s > 0, s, 0.0)
        order = np.argsort(-s, axis=1, kind="stable")[:, :self.k]
        top = np.take_along_axis(s, order, axis=1)                     # zero similarity contributes nothing
        dev = self.centred[u, rated][order]
        denom = np.abs(top).sum(axis=1)
        return self.user_mean[u] + np.divide((top * dev).sum(axis=1), denom, out=np.zeros(len(items)), where=denom > 0)

    def top_n(self, user: int, n: int = 5) -> pd.DataFrame:
        items = np.flatnonzero(~self.rated[user - 1]) + 1
        pred = self.predict_user(user, items)
        df = pd.DataFrame({"restaurant_id": items, "predicted_rating": pred, "key": np.round(pred, 6)})
        return df.sort_values(["key", "restaurant_id"], ascending=[False, True]).head(n).drop(columns="key").reset_index(drop=True)
