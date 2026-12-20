"""EEG preprocessing used before EEG–visual representation alignment.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import mne
import numpy as np
from sklearn.covariance import LedoitWolf

CHANNEL_ORDER = (
    "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3",
    "F1", "F2", "F4", "F6", "F8", "FT9", "FT7", "FC5", "FC3", "FC1",
    "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "T7", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5", "CP3", "CP1",
    "CPz", "CP2", "CP4", "CP6", "TP8", "TP10", "P7", "P5", "P3", "P1",
    "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2",
)

@dataclass(frozen=True)
class EpochConfig:
    target_sampling_rate: float = 250.0
    epoch_start: float = -0.2
    epoch_end: float = 1.0
    analysis_start: float = 0.0
    baseline_start: float | None = None
    baseline_end: float = 0.0
    excluded_event_id: int = 99999

def load_session(path: Path) -> tuple[mne.io.RawArray, np.ndarray]:
    """Load a portable session archive and construct an MNE Raw object."""
    with np.load(path, allow_pickle=False) as payload:
        signal = payload["data"].astype(np.float64, copy=False)
        names = payload["channel_names"].astype(str).tolist()
        types = payload["channel_types"].astype(str).tolist()
        sampling_rate = float(np.asarray(payload["sampling_rate"]).item())
        events = payload["events"].astype(np.int64, copy=False)
    if signal.ndim != 2 or signal.shape[0] != len(names):
        raise ValueError("data must have shape [channels, samples]")
    if events.ndim != 2 or events.shape[1] != 3:
        raise ValueError("events must have shape [n_events, 3]")
    return mne.io.RawArray(signal, mne.create_info(names, sampling_rate, types), verbose=False), events

def epoch_session(path: Path, config: EpochConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return epochs, condition IDs, and time points for one session."""
    raw, events = load_session(path)
    missing = sorted(set(CHANNEL_ORDER) - set(raw.ch_names))
    if missing:
        raise ValueError(f"required EEG channels are missing: {missing}")
    raw.pick(list(CHANNEL_ORDER), ordered=True)
    events = events[events[:, 2] != config.excluded_event_id]
    event_ids = {str(value): int(value) for value in np.unique(events[:, 2])}
    epochs = mne.Epochs(raw, events, event_id=event_ids, tmin=config.epoch_start,
        tmax=config.epoch_end, baseline=(config.baseline_start, config.baseline_end),
        preload=True, verbose=False)
    epochs.resample(config.target_sampling_rate)
    epochs.crop(tmin=config.analysis_start, tmax=config.epoch_end, include_tmax=False)
    return epochs.get_data(copy=True).astype(np.float32), epochs.events[:, 2].astype(np.int64), epochs.times.astype(np.float32)

def fit_mvnn(training_epochs: np.ndarray) -> np.ndarray:
    """Estimate a shrinkage covariance inverse square root from training data."""
    if training_epochs.ndim != 3:
        raise ValueError("training_epochs must have shape [trials, channels, time]")
    observations = training_epochs.transpose(0, 2, 1).reshape(-1, training_epochs.shape[1])
    covariance = LedoitWolf(assume_centered=False).fit(observations).covariance_
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    floor = max(float(eigenvalues.max()) * 1e-8, 1e-12)
    return (eigenvectors @ np.diag(np.maximum(eigenvalues, floor) ** -0.5) @ eigenvectors.T).astype(np.float32)

def apply_mvnn(epochs: np.ndarray, inv_sqrt: np.ndarray) -> np.ndarray:
    return np.einsum("ij,njt->nit", inv_sqrt, epochs, optimize=True).astype(np.float32)

def group_by_condition(epochs: np.ndarray, event_ids: np.ndarray, repetitions: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    conditions = np.unique(event_ids)
    grouped = np.empty((len(conditions), repetitions, epochs.shape[1], epochs.shape[2]), dtype=np.float32)
    for row, condition in enumerate(conditions):
        indices = np.flatnonzero(event_ids == condition)
        if len(indices) < repetitions:
            raise ValueError(f"condition {condition} has {len(indices)} trials; {repetitions} required")
        grouped[row] = epochs[rng.choice(indices, repetitions, replace=False)]
    return grouped, conditions

def concatenate_sessions(grouped_sessions: Iterable[np.ndarray], condition_sessions: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    groups, conditions = list(grouped_sessions), list(condition_sessions)
    if not groups:
        raise ValueError("at least one session is required")
    if any(not np.array_equal(conditions[0], other) for other in conditions[1:]):
        raise ValueError("condition ordering differs between sessions")
    return np.concatenate(groups, axis=1), conditions[0]

def preprocess_partition(session_paths: list[Path], config: EpochConfig,
                         repetitions_per_session: int, inv_sqrt: np.ndarray,
                         seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grouped, condition_ids, times = [], [], None
    rng = np.random.default_rng(seed)
    for path in session_paths:
        epochs, events, current_times = epoch_session(path, config)
        if times is not None and not np.allclose(times, current_times):
            raise ValueError("time grids differ between sessions")
        times = current_times
        current, current_ids = group_by_condition(apply_mvnn(epochs, inv_sqrt), events, repetitions_per_session, rng)
        grouped.append(current)
        condition_ids.append(current_ids)
    merged, merged_ids = concatenate_sessions(grouped, condition_ids)
    assert times is not None
    return merged, merged_ids, times

def save_partition(path: Path, eeg: np.ndarray, condition_ids: np.ndarray, times: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, eeg=eeg, condition_ids=condition_ids,
                        channel_names=np.asarray(CHANNEL_ORDER), times=times)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-session", type=Path, action="append", required=True)
    parser.add_argument("--test-session", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-repetitions", type=int, default=2)
    parser.add_argument("--test-repetitions", type=int, default=20)
    parser.add_argument("--sampling-rate", type=float, default=250.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = EpochConfig(target_sampling_rate=args.sampling_rate)
    train_epoch_sets = [epoch_session(path, config)[0] for path in args.train_session]
    inv_sqrt = fit_mvnn(np.concatenate(train_epoch_sets, axis=0))
    train, train_ids, times = preprocess_partition(args.train_session, config, args.train_repetitions, inv_sqrt, args.seed)
    test, test_ids, test_times = preprocess_partition(args.test_session, config, args.test_repetitions, inv_sqrt, args.seed)
    if not np.allclose(times, test_times):
        raise ValueError("train and test time grids differ")
    save_partition(args.output_dir / "train.npz", train, train_ids, times)
    save_partition(args.output_dir / "test.npz", test, test_ids, times)
    np.save(args.output_dir / "mvnn_inverse_sqrt.npy", inv_sqrt)

if __name__ == "__main__":
    main()
