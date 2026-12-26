"""Phase 4: Unsupervised, Sequence, and Supervised Comparison models."""
from __future__ import annotations

import numpy as np
import polars as pl
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except (ImportError, OSError):
    torch = None
    nn = None
    HAS_TORCH = False

from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from uba.features import BASE_FEATURE_COLS


def get_feature_matrix(df: pl.DataFrame, cols: list[str] | None = None) -> np.ndarray:
    use_cols = cols or BASE_FEATURE_COLS
    return df.select(use_cols).to_numpy().astype(np.float32)


def split_time_and_unseen_users(
    df_eval: pl.DataFrame,
    train_day_frac: float = 0.55,
    unseen_user_frac: float = 0.2,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split into train (seen users, early days), test_time (seen users, later days),
    and test_unseen (unseen users, later days).
    """
    days = sorted(df_eval["day"].unique().to_list())
    split_idx = max(1, int(len(days) * train_day_frac))
    split_day = days[split_idx]

    users = sorted(df_eval["user"].unique().to_list())
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    n_unseen = max(1, int(len(users) * unseen_user_frac))
    unseen_users = set(users[:n_unseen])
    seen_users = set(users[n_unseen:])

    train_df = df_eval.filter(pl.col("user").is_in(seen_users) & (pl.col("day") <= split_day))
    test_time_df = df_eval.filter(pl.col("user").is_in(seen_users) & (pl.col("day") > split_day))
    test_unseen_df = df_eval.filter(pl.col("user").is_in(unseen_users) & (pl.col("day") > split_day))
    return train_df, test_time_df, test_unseen_df


class IsolationForestDetector:
    def __init__(self, contamination: float = 0.02, random_state: int = 42):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        # Negate decision_function so higher = more anomalous
        return -self.model.decision_function(Xs)


if HAS_TORCH:
    class _AE(nn.Module):
        def __init__(self, in_dim: int):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, 16),
                nn.ReLU(),
                nn.Linear(16, 4),
                nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(4, 16),
                nn.ReLU(),
                nn.Linear(16, in_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoder(self.encoder(x))


class AutoencoderDetector:
    def __init__(self, in_dim: int, epochs: int = 20, lr: float = 1e-3, seed: int = 42):
        self.scaler = StandardScaler()
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        if HAS_TORCH:
            torch.manual_seed(seed)
            self.net = _AE(in_dim)
        else:
            self.net = MLPRegressor(
                hidden_layer_sizes=(16, 4, 16),
                max_iter=max(50, epochs * 5),
                random_state=seed,
            )

    def fit(self, X: np.ndarray) -> "AutoencoderDetector":
        Xs_np = self.scaler.fit_transform(X)
        if HAS_TORCH:
            Xs = torch.tensor(Xs_np, dtype=torch.float32)
            opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
            loss_fn = nn.MSELoss()
            self.net.train()
            for _ in range(self.epochs):
                opt.zero_grad()
                recon = self.net(Xs)
                loss = loss_fn(recon, Xs)
                loss.backward()
                opt.step()
        else:
            self.net.fit(Xs_np, Xs_np)
        return self

    def per_feature_error(self, X: np.ndarray) -> np.ndarray:
        Xs_np = self.scaler.transform(X)
        if HAS_TORCH:
            self.net.eval()
            Xs = torch.tensor(Xs_np, dtype=torch.float32)
            with torch.no_grad():
                recon = self.net(Xs)
                return ((recon - Xs) ** 2).numpy()
        recon = self.net.predict(Xs_np)
        return (recon - Xs_np) ** 2

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.per_feature_error(X).mean(axis=1)


if HAS_TORCH:
    class _LSTMNet(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int = 16):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden_dim, batch_first=True)
            self.head = nn.Linear(hidden_dim, in_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])


class LSTMSequenceDetector:
    """Sequence model over sliding daily activity windows per user."""

    def __init__(self, in_dim: int, seq_len: int = 7, epochs: int = 12, lr: float = 1e-3, seed: int = 42):
        self.seq_len = seq_len
        self.scaler = StandardScaler()
        self.epochs = epochs
        self.lr = lr
        if HAS_TORCH:
            torch.manual_seed(seed)
            self.net = _LSTMNet(in_dim)
        else:
            self.net = MLPRegressor(
                hidden_layer_sizes=(32, 16),
                max_iter=max(50, epochs * 5),
                random_state=seed,
            )

    def _build_windows(self, df: pl.DataFrame, fit_scaler: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_raw = get_feature_matrix(df)
        Xs = self.scaler.fit_transform(X_raw) if fit_scaler else self.scaler.transform(X_raw)
        users = df["user"].to_numpy()
        seqs, targets, row_indices = [], [], []
        for u in np.unique(users):
            idx = np.where(users == u)[0]
            if len(idx) < 2:
                continue
            for pos in range(len(idx)):
                start = max(0, pos - self.seq_len)
                hist = Xs[idx[start:pos]]
                if len(hist) == 0:
                    hist = np.zeros((1, Xs.shape[1]), dtype=np.float32)
                if len(hist) < self.seq_len:
                    pad = np.zeros((self.seq_len - len(hist), Xs.shape[1]), dtype=np.float32)
                    hist = np.vstack([pad, hist])
                seqs.append(hist)
                targets.append(Xs[idx[pos]])
                row_indices.append(idx[pos])
        return np.array(seqs, dtype=np.float32), np.array(targets, dtype=np.float32), np.array(row_indices, dtype=np.int64)

    def fit(self, df: pl.DataFrame) -> "LSTMSequenceDetector":
        seqs, targets, _ = self._build_windows(df, fit_scaler=True)
        if len(seqs) == 0:
            return self
        if HAS_TORCH:
            X_t = torch.tensor(seqs)
            y_t = torch.tensor(targets)
            opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
            loss_fn = nn.MSELoss()
            self.net.train()
            for _ in range(self.epochs):
                opt.zero_grad()
                pred = self.net(X_t)
                loss = loss_fn(pred, y_t)
                loss.backward()
                opt.step()
        else:
            self.net.fit(seqs.reshape(len(seqs), -1), targets)
        return self

    def score(self, df: pl.DataFrame) -> np.ndarray:
        scores = np.zeros(df.height, dtype=np.float64)
        seqs, targets, row_indices = self._build_windows(df, fit_scaler=False)
        if len(seqs) == 0:
            return scores
        if HAS_TORCH:
            self.net.eval()
            with torch.no_grad():
                pred = self.net(torch.tensor(seqs)).numpy()
        else:
            pred = self.net.predict(seqs.reshape(len(seqs), -1))
        errs = ((pred - targets) ** 2).mean(axis=1)
        scores[row_indices] = errs
        return scores


class LightGBMComparison:
    """Supervised LightGBM model kept strictly as a separate comparison."""

    def __init__(self, random_state: int = 42):
        self.model = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightGBMComparison":
        self.model.fit(X, y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]
