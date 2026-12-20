"""Fit the image-side DINOv2 layer-16 to 66D mapping."""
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

def fit_mapper(visual: np.ndarray, target_66d: np.ndarray, seed: int) -> Pipeline:
    if len(visual) != len(target_66d):
        raise ValueError("visual and 66D targets must have matched rows")
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    mapper = Pipeline([
        ("standardize", StandardScaler()),
        ("ridge", RidgeCV(alphas=RIDGE_ALPHAS, cv=folds, scoring="neg_mean_squared_error")),
    ])
    mapper.fit(visual, target_66d)
    return mapper

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--target-66d", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    visual = load_matrix(args.visual, columns=1024)
    target = load_matrix(args.target_66d, columns=66)
    mapper = fit_mapper(visual, target, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(mapper, args.output)

if __name__ == "__main__":
    main()
