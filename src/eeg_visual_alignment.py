"""Contrastively align EEG trials with DINOv2 layer-16 visual embeddings."""
from __future__ import annotations
import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

@dataclass(frozen=True)
class TrainConfig:
    visual_dim: int = 1024
    shared_dim: int = 1024
    eeg_width: int = 40
    batch_size: int = 256
    epochs: int = 100
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    temperature: float = 0.07
    validation_fraction: float = 0.05
    seed: int = 0

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class EEGEncoder(nn.Module):
    """Temporal-spatial EEG encoder for [batch, 1, 63, time]."""
    def __init__(self, channels: int = 63, width: int = 40) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, width, kernel_size=(1, 25), bias=False),
            nn.AvgPool2d(kernel_size=(1, 51), stride=(1, 5)),
            nn.BatchNorm2d(width), nn.ELU(),
            nn.Conv2d(width, width, kernel_size=(channels, 1), bias=False),
            nn.BatchNorm2d(width), nn.ELU(), nn.Dropout(0.5),
            nn.AdaptiveAvgPool2d((1, 36)), nn.Flatten(),
        )
        self.output_dim = width * 36
    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        return self.features(eeg)

class ResidualProjector(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.residual = nn.Sequential(nn.GELU(), nn.Linear(output_dim, output_dim), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(output_dim)
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        base = self.input(values)
        return self.norm(base + self.residual(base))

class EEGVisualAligner(nn.Module):
    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self.eeg_encoder = EEGEncoder(width=config.eeg_width)
        self.eeg_projector = ResidualProjector(self.eeg_encoder.output_dim, config.shared_dim, 0.5)
        self.visual_projector = ResidualProjector(config.visual_dim, config.shared_dim, 0.3)
    def encode_eeg(self, eeg: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.eeg_projector(self.eeg_encoder(eeg)), dim=-1)
    def encode_visual(self, visual: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.visual_projector(visual), dim=-1)
    def forward(self, eeg: torch.Tensor, visual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_eeg(eeg), self.encode_visual(visual)

def symmetric_contrastive_loss(eeg: torch.Tensor, visual: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = eeg @ visual.T / temperature
    labels = torch.arange(len(eeg), device=eeg.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

def load_pairs(eeg_path: Path, visual_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(eeg_path, allow_pickle=False) as payload:
        eeg = payload["eeg"].astype(np.float32)
    if eeg.ndim == 4:
        eeg = eeg.mean(axis=1)
    if eeg.ndim != 3 or eeg.shape[1] != 63:
        raise ValueError("EEG must resolve to [samples, 63, time]")
    visual = np.load(visual_path).astype(np.float32)
    if len(eeg) != len(visual):
        raise ValueError("EEG and visual arrays must have the same number of rows")
    return torch.from_numpy(eeg[:, None]), torch.from_numpy(visual)

def run_epoch(model: EEGVisualAligner, loader: DataLoader, device: torch.device,
              temperature: float, optimizer: torch.optim.Optimizer | None) -> float:
    model.train(optimizer is not None)
    total_loss, total_rows = 0.0, 0
    context = torch.enable_grad() if optimizer is not None else torch.inference_mode()
    with context:
        for eeg, visual in loader:
            eeg, visual = eeg.to(device), visual.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            eeg_z, visual_z = model(eeg, visual)
            loss = symmetric_contrastive_loss(eeg_z, visual_z, temperature)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * len(eeg)
            total_rows += len(eeg)
    return total_loss / max(total_rows, 1)

def train(eeg: torch.Tensor, visual: torch.Tensor, config: TrainConfig,
          device: torch.device) -> tuple[EEGVisualAligner, list[dict[str, float]]]:
    set_seed(config.seed)
    dataset = TensorDataset(eeg, visual)
    n_val = max(1, round(len(dataset) * config.validation_fraction))
    train_set, val_set = random_split(dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(config.seed))
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False)
    model = EEGVisualAligner(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    history, best_loss, best_state = [], float("inf"), None
    for epoch in range(config.epochs):
        train_loss = run_epoch(model, train_loader, device, config.temperature, optimizer)
        val_loss = run_epoch(model, val_loader, device, config.temperature, None)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    return model, history

def export_aligned(model: EEGVisualAligner, eeg: torch.Tensor, visual: torch.Tensor,
                   device: torch.device, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode paired arrays with the selected alignment checkpoint."""
    loader = DataLoader(TensorDataset(eeg, visual), batch_size=batch_size, shuffle=False)
    eeg_batches, visual_batches = [], []
    model.eval()
    with torch.inference_mode():
        for eeg_batch, visual_batch in loader:
            eeg_z, visual_z = model(eeg_batch.to(device), visual_batch.to(device))
            eeg_batches.append(eeg_z.cpu().numpy().astype(np.float32))
            visual_batches.append(visual_z.cpu().numpy().astype(np.float32))
    return np.concatenate(eeg_batches), np.concatenate(visual_batches)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg", type=Path, required=True)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    eeg, visual = load_pairs(args.eeg, args.visual)
    model, history = train(eeg, visual, config, torch.device(args.device))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(config)},
               args.output_dir / "alignment_model.pt")
    eeg_aligned, visual_aligned = export_aligned(
        model, eeg, visual, torch.device(args.device), args.batch_size
    )
    np.save(args.output_dir / "eeg_aligned.npy", eeg_aligned)
    np.save(args.output_dir / "visual_aligned.npy", visual_aligned)
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
