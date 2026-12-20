"""Fit a shared-space 66D readout on visual pairs and apply it to EEG.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RIDGE_ALPHAS = np.logspace(-2, 5, 16)

def load_matrix(path: Path, columns: int | None = None) -> np.ndarray:
    matrix = np.load(path).astype(np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"expected a matrix, got {matrix.shape}")
    if columns is not None and matrix.shape[1] != columns:
        raise ValueError(f"expected {columns} columns, got {matrix.shape[1]}")
    if not np.isfinite(matrix).all():
        raise ValueError("input contains NaN or infinite values")
    return matrix

def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-8)).astype(np.float32)

def fit_shared_readout(aligned_visual: np.ndarray, target_66d: np.ndarray,
                       seed: int) -> Pipeline:
    if len(aligned_visual) != len(target_66d):
        raise ValueError("aligned visual and 66D targets must have matched rows")
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    readout = Pipeline([
        ("standardize", StandardScaler()),
        ("ridge", RidgeCV(alphas=RIDGE_ALPHAS, cv=folds, scoring="neg_mean_squared_error")),
    ])
    readout.fit(l2_normalize(aligned_visual), target_66d)
    return readout

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-aligned", type=Path, required=True)
    parser.add_argument("--target-66d", type=Path, required=True)
    parser.add_argument("--eeg-aligned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--readout", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    aligned_visual = load_matrix(args.visual_aligned)
    target = load_matrix(args.target_66d, columns=66)
    aligned_eeg = load_matrix(args.eeg_aligned, columns=aligned_visual.shape[1])
    readout = fit_shared_readout(aligned_visual, target, args.seed)
    predicted = readout.predict(l2_normalize(aligned_eeg)).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, predicted)
    if args.readout is not None:
        args.readout.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(readout, args.readout)

if __name__ == "__main__":
    main()
