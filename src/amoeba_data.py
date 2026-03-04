import json
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import TensorDataset


def _normalize_flow(xi: np.ndarray, MAX_UNIT: float, MAX_DELAY: float) -> np.ndarray:
    """
    Mirrors VariableRecordDataset and AgentTrainSet preprocessing exactly.
    xi: (T, 2) — raw [pkt_size_bytes, timestamp_seconds]
    returns: (T, 2) normalised to [-1,1] / [0,1]
    """
    xi = np.array(xi, dtype=np.float32)
    pkt_sizes = xi[:, 0]
    timestamps = xi[:, 1]

    pkt_sizes = (pkt_sizes / MAX_UNIT).reshape(-1, 1)  # [-1, 1] for Tor

    timestamps = np.clip(timestamps, 0, MAX_DELAY)
    timestamps = (timestamps / MAX_DELAY).reshape(-1, 1)  # [0, 1]

    return np.concatenate([pkt_sizes, timestamps], axis=1)  # (T, 2)


def _to_padded_tensor(raw_arr: np.ndarray, MAX_UNIT: float, MAX_DELAY: float, max_T: int) -> torch.Tensor:
    """
    Normalise each variable-length flow and pad to max_T.
    raw_arr: numpy object array of (T_i, 2) flows
    returns: (N, max_T, 2) float32 tensor
    """
    padded = []
    for xi in raw_arr:
        norm = _normalize_flow(xi, MAX_UNIT, MAX_DELAY)
        T = min(len(norm), max_T)
        buf = np.zeros((max_T, 2), dtype=np.float32)
        buf[:T] = norm[:T]
        padded.append(buf)
    return torch.tensor(np.stack(padded), dtype=torch.float32)


def load_amoeba_dataset(
        data_config_path: str,
        repo_root: str = ".",
        max_T: int = 60,
        MAX_UNIT: float = 1448.0,  # 1448 for Tor, 16500 for V2Ray
        MAX_DELAY: float = 1.0,
        feature_fn = None  # callable (T,2)->tensor; uses extract_features if None
):
    """
    Load and normalise Tor or V2Ray dataset matching the repo's dataset.py exactly.

    Returns:
        clean_dataset  : TensorDataset(features, labels) for classifier training
        agent_X        : (N, max_T, 2) sensitive flows for Amoeba's environment
        test_flows     : (N, max_T, 2) sensitive test flows
        test_labels    : (N,) all zeros (sensitive)
    """
    from amoeba_cotrain import extract_features
    feat_fn = feature_fn if feature_fn is not None else extract_features

    root = Path(repo_root)
    with open(data_config_path) as f:
        cfg = json.load(f)
    
    def npy(rel):
        return np.load(root / rel, allow_pickle=True)
    
    # Classifier training set
    clf_raw = npy(cfg["train_dataset"]["X"])
    clf_y = torch.tensor(npy(cfg["train_dataset"]["y"]).astype(np.float32))
    clf_X = _to_padded_tensor(clf_raw, MAX_UNIT, MAX_DELAY, max_T)

    # Sanity check: sensitive and benign sizes should look different after scaling
    sens_mask = clf_y == 0
    benign_mask = clf_y == 1
    sens_mean = clf_X[sens_mask, :, 0][clf_X[sens_mask,  :, 0].abs() > 1e-6].mean().item()
    benign_mean = clf_X[benign_mask, :, 0][clf_X[benign_mask,  :, 0].abs() > 1e-6].mean().item()
    print(f"[load] clf_X  sensitive size mean: {sens_mean:.4f}   "
          f"benign size mean: {benign_mean:.4f}"
          f"(should differ)")
    print(f"[load] clf_X  size range: [{clf_X[:,:,0].min():.3f}, {clf_X[:,:,0].max():.3f}]  "
          f"delay range: [{clf_X[:,:,1].min():.3f}, {clf_X[:,:,1].max():.3f}]")
    
    clf_feats = torch.stack([feat_fn(clf_X[i]) for i in range(len(clf_X))])
    clean_dataset = TensorDataset(clf_feats, clf_y)

    # Agent training set (Sensitive only, no labels)
    agent_raw = npy(cfg["agent_train_dataset"]["X"])
    agent_X = _to_padded_tensor(agent_raw, MAX_UNIT, MAX_DELAY, max_T)
    print(f"[load] agent_X size mean: "
          f"{agent_X[:,:,0][agent_X[:,:,0].abs()>1e-6].mean().item():.4f}  "
          f"(should match clf_X sensitive mean above)")
    
    # Test set
    test_raw = npy(cfg["test_dataset"]["X"])
    test_y   = torch.tensor(npy(cfg["test_dataset"]["y"]).astype(np.float32))
    test_X   = _to_padded_tensor(test_raw, MAX_UNIT, MAX_DELAY, max_T)

    sensitive_mask = test_y == 0
    test_flows  = test_X[sensitive_mask]
    test_labels = test_y[sensitive_mask]

    print(f"[load] Loaded — clf_train: {len(clf_X)}  "
          f"agent_train: {len(agent_X)}  "
          f"test_sensitive: {len(test_flows)}")

    return clean_dataset, agent_X, test_flows, test_labels