"""
Amoeba Classifiers
===================
Wraps all six censoring classifiers from the repo's discriminator.py
with a unified interface for use in the co-training pipeline.

Classifiers:
    'dt'    — Decision Tree          (sklearn, 166-dim stats features)
    'rf'    — Random Forest          (sklearn, 166-dim stats features)
    'cumul' — CUMUL / SVM-RBF        (sklearn, raw padded flow flattened)
    'df'    — Deep Fingerprinting    (CNN, raw padded flow)
    'lstm'  — LSTM                   (RNN, variable-length flow)
    'sdae'  — Stacked DAE            (MLP autoencoder, raw padded flow)

Usage:
    clf = build_classifier('dt', device, stats_scaler_path, MAX_UNIT, MAX_DELAY)
    clf.fit(train_X, train_y)          # train_X: list of (T,2) tensors
    score = clf.score(flow_tensor)     # flow_tensor: (1, T, 2) — returns float in [0,1]
    decision = clf.decide(flow_tensor) # returns int 0 or 1
"""

import pickle
import warnings  # Uhhh claude wants me to suppress some precision loss warnings since that's flooding the terminal
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

# ── import Amoeba's 166-dim feature extractor ───────────────────────────────
# This lives in Amoeba/src/utils.py as generate_statistics()
# We import it at runtime so this file works even without the Amoeba on PYTHONPATH
def _get_generate_statistics():
    try:
        from utils import generate_statistics
        return generate_statistics
    except ImportError:
        raise ImportError(
            "Could not import generate_statistics from utils.py.\n"
            "Make sure Amoeba/src is on your PYTHONPATH:\n"
            "    export PYTHONPATH=Amoeba/src:$PYTHONPATH"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────────

def _compute_statistics(X: torch.Tensor, x_len: int,
                        MAX_UNIT: float, MAX_DELAY: float) -> np.ndarray:
    """
    Denormalise flow → compute 166-dim stats vector.
    Mirrors SkDiscriminator.forward() exactly.
    X: (1, T, 2) normalised
    """
    generate_statistics = _get_generate_statistics()
    x = X[0, :x_len].cpu().numpy().copy()
    x = x.reshape(-1, 2)   # guard against T=1 numpy squeeze
    x[:, 0] *= MAX_UNIT    # denormalise sizes back to bytes
    x[:, 1] *= MAX_DELAY   # denormalise delays back to seconds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return generate_statistics(x).reshape(1, -1)   # (1, 166)


def _flows_to_stats(train_X: list, train_y: list,
                    MAX_UNIT: float, MAX_DELAY: float,
                    scaler_mean: np.ndarray, scaler_std: np.ndarray):
    """
    Convert list of variable-length normalised flows → (N, 166) stats matrix.
    Mirrors convert_records_to_stat() from discriminator.py.
    """
    generate_statistics = _get_generate_statistics()
    stats, labels = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for xi, yi in zip(train_X, train_y):
            x = xi.cpu().numpy().copy()
            x = x.reshape(-1, 2)   # guard against T=1 numpy squeeze to (2,)
            x[:, 0] *= MAX_UNIT
            x[:, 1] *= MAX_DELAY
            stats.append(generate_statistics(x).reshape(1, -1))
            labels.append(float(yi))
    stats  = np.concatenate(stats, axis=0)           # (N, 166)
    labels = np.array(labels)
    normed = (stats - scaler_mean) / (scaler_std + 1e-8)
    return normed, labels


# ──────────────────────────────────────────────────────────────────────────────
# Base interface
# ──────────────────────────────────────────────────────────────────────────────

class BaseClassifier:
    """
    Unified interface for all six classifiers.

    All methods expect flows in the repo's normalised format:
        sizes  in [-1, 1]  (divided by MAX_UNIT)
        delays in [0,  1]  (clamped and divided by MAX_DELAY)
    """

    def fit(self, train_X: list, train_y: list):
        """train_X: list of (T, 2) tensors; train_y: list of scalar tensors"""
        raise NotImplementedError

    def score(self, flow: torch.Tensor) -> float:
        """flow: (1, T, 2). Returns continuous score in [0, 1]. 1 = benign."""
        raise NotImplementedError

    def decide(self, flow: torch.Tensor) -> int:
        """Hard decision: 1 = benign (allow), 0 = sensitive (block)."""
        return int(self.score(flow) >= 0.5)

    def save(self, path: str):
        raise NotImplementedError

    def load(self, path: str):
        raise NotImplementedError


# ──────────────────────────────────────────────────────────────────────────────
# sklearn-based classifiers (DT, RF, CUMUL)
# ──────────────────────────────────────────────────────────────────────────────

class SklearnClassifier(BaseClassifier):
    """Base for DT and RF — uses 166-dim statistics + stats_scaler normalisation."""

    def __init__(self, model, MAX_UNIT: float, MAX_DELAY: float,
                 stats_scaler_path: str):
        self.model      = model
        self.MAX_UNIT   = MAX_UNIT
        self.MAX_DELAY  = MAX_DELAY
        scaler          = np.load(stats_scaler_path)  # (2, 166): [mean, std]
        self.scaler_mean = scaler[0]
        self.scaler_std  = scaler[1]

    def fit(self, train_X, train_y):
        def ensure_2d(x):
            x = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            return x.reshape(-1, 2) if x.dim() == 1 else x
        train_X = [ensure_2d(x) for x in train_X]
        normed, labels = _flows_to_stats(
            train_X, train_y, self.MAX_UNIT, self.MAX_DELAY,
            self.scaler_mean, self.scaler_std
        )
        self.model.fit(normed, labels)
        pred   = self.model.predict(normed)
        f1     = f1_score(labels, pred, zero_division=0)
        acc    = accuracy_score(labels, pred)
        print(f"  [{self.__class__.__name__}] train F1={f1:.4f}  acc={acc:.4f}")
        return f1, acc

    def score(self, flow: torch.Tensor) -> float:
        if flow.dim() == 1:
            flow = flow.reshape(-1, 2).unsqueeze(0)  # (2T,) → (1, T, 2)
        elif flow.dim() == 2:
            flow = flow.unsqueeze(0)                 # (T, 2) → (1, T, 2)
        # flow is now (1, T, 2)
        x_len  = int((flow[0, :, 0].abs() > 1e-6).sum())
        stats  = _compute_statistics(flow, x_len, self.MAX_UNIT, self.MAX_DELAY)
        normed = (stats - self.scaler_mean) / (self.scaler_std + 1e-8)
        if hasattr(self.model, "predict_proba"):
            return float(self.model.predict_proba(normed)[0, 1])
        else:
            return float(self.model.predict(normed)[0])

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            self.model = pickle.load(f)


class DecisionTreeClassifierWrapper(SklearnClassifier):
    def __init__(self, MAX_UNIT, MAX_DELAY, stats_scaler_path):
        super().__init__(DecisionTreeClassifier(), MAX_UNIT, MAX_DELAY, stats_scaler_path)


class RandomForestClassifierWrapper(SklearnClassifier):
    def __init__(self, MAX_UNIT, MAX_DELAY, stats_scaler_path):
        super().__init__(RandomForestClassifier(), MAX_UNIT, MAX_DELAY, stats_scaler_path)


class CUMULClassifier(BaseClassifier):
    """
    SVM-RBF on flattened padded flow (max_seq_len=100, 2 features → 200-dim).
    Mirrors CUMULDisciminator exactly.
    """

    def __init__(self, max_seq_len: int = 100):
        self.model       = SVC(kernel="rbf", probability=True)
        self.max_seq_len = max_seq_len
        self.input_size  = 2

    def _to_flat(self, flows: list) -> np.ndarray:
        N = len(flows)
        out = np.zeros((N, self.max_seq_len * self.input_size), dtype=np.float32)
        for i, xi in enumerate(flows):
            x = xi.cpu().numpy() if isinstance(xi, torch.Tensor) else xi
            T = min(len(x), self.max_seq_len)
            out[i, :T * self.input_size] = x[:T, :self.input_size].flatten()
        return out

    def fit(self, train_X, train_y):
        def ensure_2d(x):
            x = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            return x.reshape(-1, 2) if x.dim() == 1 else x
        train_X = [ensure_2d(x) for x in train_X]
        X_flat = self._to_flat(train_X)
        labels = np.array([float(y) for y in train_y])
        self.model.fit(X_flat, labels)
        pred = self.model.predict(X_flat)
        f1   = f1_score(labels, pred, zero_division=0)
        acc  = accuracy_score(labels, pred)
        print(f"  [CUMUL] train F1={f1:.4f}  acc={acc:.4f}")
        return f1, acc

    def score(self, flow: torch.Tensor) -> float:
        if flow.dim() == 1:
            flow = flow.reshape(-1, 2).unsqueeze(0)  # (2T,) → (1, T, 2)
        elif flow.dim() == 2:
            flow = flow.unsqueeze(0)                 # (T, 2) → (1, T, 2)
        x = flow[0].cpu().numpy()
        T = min(len(x), self.max_seq_len)
        flat = np.zeros((1, self.max_seq_len * self.input_size), dtype=np.float32)
        flat[0, :T * self.input_size] = x[:T, :self.input_size].flatten()
        return float(self.model.predict_proba(flat)[0, 1])

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            self.model = pickle.load(f)


# ──────────────────────────────────────────────────────────────────────────────
# Neural network classifiers (DF, LSTM, SDAE)
# ──────────────────────────────────────────────────────────────────────────────

class DFClassifier(BaseClassifier):
    """
    Deep Fingerprinting CNN. Mirrors DFDiscriminator exactly.
    Input: (1, T, 2) normalised flow, padded/truncated to max_seq_len=60.
    """

    def __init__(self, device: torch.device, max_seq_len: int = 60):
        self.device      = device
        self.max_seq_len = max_seq_len
        self.model       = self._build().to(device)
        self.optimizer   = optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)

    def _build(self) -> nn.Module:
        input_size   = 2
        channel_num  = [16, 32, 64, 128]
        kernel_sizes = [8, 8, 8, 8]
        blocks = []
        for i in range(4):
            in_c  = input_size if i == 0 else channel_num[i - 1]
            out_c = channel_num[i]
            blocks.append(nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_sizes[i], padding="same"),
                nn.BatchNorm1d(out_c), nn.ReLU(),
                nn.Conv1d(out_c, out_c, kernel_sizes[i], padding="same"),
                nn.BatchNorm1d(out_c), nn.ReLU(),
                nn.Dropout(0.1),
            ))

        class DFNet(nn.Module):
            def __init__(self, blocks, max_seq_len):
                super().__init__()
                self.blocks = nn.ModuleList(blocks)
                self.fc = nn.Sequential(
                    nn.Linear(128 * max_seq_len, 512), nn.BatchNorm1d(512), nn.Dropout(0.5),
                    nn.Linear(512, 512),               nn.BatchNorm1d(512), nn.Dropout(0.5),
                    nn.Linear(512, 1),
                )
            def forward(self, x):   # x: (B, 2, T)
                for block in self.blocks:
                    x = block(x)
                return torch.sigmoid(self.fc(x.flatten(1))).view(-1)

        return DFNet(blocks, self.max_seq_len)

    def _pad(self, flow: torch.Tensor) -> torch.Tensor:
        """(1, T, 2) → (1, 2, max_seq_len) for Conv1d"""
        T = min(flow.size(1), self.max_seq_len)
        out = torch.zeros(1, self.max_seq_len, 2, device=self.device)
        out[0, :T] = flow[0, :T]
        return out.permute(0, 2, 1)   # (1, 2, max_seq_len)

    def fit(self, train_X, train_y, epochs: int = 10, batch_size: int = 32):
        self.model.train()
        def ensure_2d(x):
            x = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            return x.reshape(-1, 2) if x.dim() == 1 else x
        Xs = torch.stack([self._pad(ensure_2d(x).unsqueeze(0)).squeeze(0)
                          for x in train_X])   # (N, 2, max_seq_len)
        ys = torch.tensor([float(y) for y in train_y], dtype=torch.float32)
        dl = DataLoader(TensorDataset(Xs, ys), batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            total_loss, correct, total = 0.0, 0, 0
            for xb, yb in dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                pred = self.model(xb)
                loss = F.binary_cross_entropy(pred, yb, reduction="sum")
                self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
                total_loss += loss.item()
                correct    += ((pred >= 0.5).float() == yb).sum().item()
                total      += len(yb)
            print(f"  [DF] epoch {epoch+1}/{epochs}  "
                  f"loss={total_loss/total:.4f}  acc={correct/total:.4f}")
        self.model.eval()

    def score(self, flow: torch.Tensor) -> float:
        self.model.eval()
        if flow.dim() == 1:
            flow = flow.reshape(-1, 2).unsqueeze(0)  # (2T,) → (1, T, 2)
        elif flow.dim() == 2:
            flow = flow.unsqueeze(0)                 # (T, 2) → (1, T, 2)
        with torch.no_grad():
            return float(self.model(self._pad(flow).to(self.device)).item())

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()


class LSTMClassifier(BaseClassifier):
    """
    2-layer LSTM. Mirrors LSTMDiscriminator exactly.
    Accepts variable-length flows via pack_padded_sequence when batch > 1,
    or direct forward for single flows during Amoeba interaction.
    """

    def __init__(self, device: torch.device, hidden_size: int = 256, num_layers: int = 2):
        self.device     = device
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.model       = self._build().to(device)
        self.optimizer   = optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)

    def _build(self) -> nn.Module:
        hs, nl = self.hidden_size, self.num_layers

        class LSTMNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(2, hs, num_layers=nl, batch_first=True)
                self.fc   = nn.Sequential(
                    nn.Linear(hs, hs * 2), nn.LeakyReLU(),
                    nn.Linear(hs * 2, 1),
                )
            def forward(self, x):   # x: (1, T, 2)
                h0 = torch.zeros(nl, x.size(0), hs, device=x.device)
                c0 = torch.zeros(nl, x.size(0), hs, device=x.device)
                out, _ = self.lstm(x, (h0, c0))
                last   = out[:, -1]   # (B, hidden)
                return torch.sigmoid(self.fc(last)).view(-1)

        return LSTMNet()

    def fit(self, train_X, train_y, epochs: int = 10, batch_size: int = 32):
        self.model.train()
        # Normalise all flows to (T, 2) — guard against 1D or flat entries
        def ensure_2d(x):
            x = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            if x.dim() == 1:
                x = x.reshape(-1, 2)
            return x
        # Variable lengths — sort descending for packing
        pairs = sorted([(ensure_2d(x), y) for x, y in zip(train_X, train_y)],
                       key=lambda p: len(p[0]), reverse=True)

        for epoch in range(epochs):
            total_loss, correct, total = 0.0, 0, 0
            # Mini-batch by grouping
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start:start + batch_size]
                xs, ys = zip(*batch)
                lengths = [min(len(x), 512) for x in xs]
                max_len = max(lengths)
                xb = torch.zeros(len(xs), max_len, 2, device=self.device)
                for i, (x, l) in enumerate(zip(xs, lengths)):
                    xb[i, :l] = x[:l].to(self.device)
                yb = torch.tensor([float(y) for y in ys],
                                  dtype=torch.float32, device=self.device)
                pred = self.model(xb)
                loss = F.binary_cross_entropy(pred, yb, reduction="sum")
                self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
                total_loss += loss.item()
                correct    += ((pred >= 0.5).float() == yb).sum().item()
                total      += len(yb)
            print(f"  [LSTM] epoch {epoch+1}/{epochs}  "
                  f"loss={total_loss/total:.4f}  acc={correct/total:.4f}")
        self.model.eval()

    def score(self, flow: torch.Tensor) -> float:
        self.model.eval()
        if flow.dim() == 1:
            flow = flow.reshape(-1, 2).unsqueeze(0)  # (2T,) → (1, T, 2)
        elif flow.dim() == 2:
            flow = flow.unsqueeze(0)                 # (T, 2) → (1, T, 2)
        with torch.no_grad():
            return float(self.model(flow.to(self.device)).item())

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()


class SDAEClassifier(BaseClassifier):
    """
    Stacked Denoising Autoencoder. Mirrors SDAE exactly.
    Loss = BCE(classification) + MSE(reconstruction).
    """

    def __init__(self, device: torch.device, max_seq_len: int = 60):
        self.device      = device
        self.max_seq_len = max_seq_len
        self.model       = self._build().to(device)
        self.optimizer   = optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)

    def _build(self) -> nn.Module:
        msl = self.max_seq_len

        class SDAENet(nn.Module):
            def __init__(self):
                super().__init__()
                flat = 2 * msl
                self.encoder    = nn.Sequential(
                    nn.Linear(flat, 100), nn.Tanh(),
                    nn.Linear(100, 50),  nn.Tanh(),
                    nn.Linear(50, 30),   nn.Tanh(),
                )
                self.classifier = nn.Linear(30, 1)
                self.decoder    = nn.Sequential(
                    nn.Linear(30, 50),   nn.ReLU(),
                    nn.Linear(50, 100),  nn.ReLU(),
                    nn.Linear(100, flat),
                )
            def forward(self, x):   # x: (B, 2*max_seq_len) flattened
                latent = self.encoder(x)
                pred   = torch.sigmoid(self.classifier(latent)).view(-1)
                recon  = self.decoder(latent)
                return pred, recon, x

        return SDAENet()

    def _pad_and_flatten(self, flow: torch.Tensor) -> torch.Tensor:
        """(1, T, 2) → (1, 2*max_seq_len) matching SDAE.forward()"""
        T   = min(flow.size(1), self.max_seq_len)
        out = torch.zeros(1, self.max_seq_len, 2, device=self.device)
        out[0, :T] = flow[0, :T].to(self.device)
        return out.permute(0, 2, 1).reshape(1, -1)   # (1, 2*max_seq_len)

    def fit(self, train_X, train_y, epochs: int = 10, batch_size: int = 32):
        self.model.train()
        def ensure_2d(x):
            x = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            return x.reshape(-1, 2) if x.dim() == 1 else x
        Xs = torch.stack([self._pad_and_flatten(ensure_2d(x).unsqueeze(0)).squeeze(0)
                          for x in train_X])
        ys = torch.tensor([float(y) for y in train_y], dtype=torch.float32)
        dl = DataLoader(TensorDataset(Xs, ys), batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            total_loss, correct, total = 0.0, 0, 0
            for xb, yb in dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                pred, recon, x_orig = self.model(xb)
                loss = (F.binary_cross_entropy(pred, yb, reduction="sum")
                        + F.mse_loss(recon, x_orig, reduction="sum"))
                self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
                total_loss += loss.item()
                correct    += ((pred >= 0.5).float() == yb).sum().item()
                total      += len(yb)
            print(f"  [SDAE] epoch {epoch+1}/{epochs}  "
                  f"loss={total_loss/total:.4f}  acc={correct/total:.4f}")
        self.model.eval()

    def score(self, flow: torch.Tensor) -> float:
        self.model.eval()
        if flow.dim() == 1:
            flow = flow.reshape(-1, 2).unsqueeze(0)  # (2T,) → (1, T, 2)
        elif flow.dim() == 2:
            flow = flow.unsqueeze(0)                 # (T, 2) → (1, T, 2)
        with torch.no_grad():
            pred, _, _ = self.model(self._pad_and_flatten(flow))
            return float(pred.item())

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()


# ──────────────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────────────

def build_classifier(
    name:               str,
    device:             torch.device,
    stats_scaler_path:  str   = None,   # required for dt, rf
    MAX_UNIT:           float = 1448.0,
    MAX_DELAY:          float = 1.0,
) -> BaseClassifier:
    """
    Factory matching train_amoeba.py's init_discriminator_optimizer().

    Args:
        name:              one of 'dt', 'rf', 'cumul', 'df', 'lstm', 'sdae'
        device:            torch.device
        stats_scaler_path: path to stats_scaler.npy (required for dt, rf)
        MAX_UNIT:          1448 for Tor, 16500 for V2Ray
        MAX_DELAY:         1.0 (seconds)
    """
    name = name.lower()
    if name == "dt":
        assert stats_scaler_path, "stats_scaler_path required for dt"
        return DecisionTreeClassifierWrapper(MAX_UNIT, MAX_DELAY, stats_scaler_path)
    elif name == "rf":
        assert stats_scaler_path, "stats_scaler_path required for rf"
        return RandomForestClassifierWrapper(MAX_UNIT, MAX_DELAY, stats_scaler_path)
    elif name == "cumul":
        return CUMULClassifier()
    elif name == "df":
        return DFClassifier(device)
    elif name == "lstm":
        return LSTMClassifier(device)
    elif name == "sdae":
        return SDAEClassifier(device)
    else:
        raise ValueError(f"Unknown classifier '{name}'. "
                         f"Choose from: dt, rf, cumul, df, lstm, sdae")


# ──────────────────────────────────────────────────────────────────────────────
# Unified training helper
# ──────────────────────────────────────────────────────────────────────────────

def train_classifier(
    clf:       BaseClassifier,
    train_X:   list,   # list of (T, 2) tensors (normalised)
    train_y:   list,   # list of scalar tensors
    epochs:    int = 10,
) -> BaseClassifier:
    """
    Train any classifier. Sklearn models ignore epochs (single fit call).
    NN models train for the given number of epochs.
    """
    if isinstance(clf, (DFClassifier, LSTMClassifier, SDAEClassifier)):
        clf.fit(train_X, train_y, epochs=epochs)
    else:
        clf.fit(train_X, train_y)
    return clf


def evaluate_classifier(
    clf:    BaseClassifier,
    test_X: list,
    test_y: list,
) -> dict:
    """Evaluate F1 and accuracy on a list of flows."""
    preds, labels = [], []
    for xi, yi in zip(test_X, test_y):
        flow = xi.reshape(-1, 2).unsqueeze(0) if xi.dim() == 1 else (xi.unsqueeze(0) if xi.dim() == 2 else xi)
        preds.append(clf.decide(flow))
        labels.append(int(float(yi)))
    preds  = np.array(preds)
    labels = np.array(labels)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1":       f1_score(labels, preds, zero_division=0),
        "detection_rate": (preds[labels == 0] == 0).mean(),  # sensitivity
    }