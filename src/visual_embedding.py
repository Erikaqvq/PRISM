"""Extract DINOv2 layer-16 embeddings from an image list."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, Dinov2Model

MODEL_NAME = "facebook/dinov2-large"
BLOCK_NUMBER = 16
BLOCK_INDEX = BLOCK_NUMBER - 1
FEATURE_DIM = 1024

class ImageListDataset(Dataset):
    def __init__(self, manifest: Path) -> None:
        self.base = manifest.parent
        self.paths = [self.base / line.strip() for line in manifest.read_text(encoding="utf-8").splitlines()
                      if line.strip() and not line.lstrip().startswith("#")]
        if not self.paths:
            raise ValueError("image manifest is empty")
    def __len__(self) -> int:
        return len(self.paths)
    def __getitem__(self, index: int) -> Image.Image:
        with Image.open(self.paths[index]) as image:
            return image.convert("RGB")

def extract_layer16(manifest: Path, batch_size: int, device: torch.device,
                    model_name: str = MODEL_NAME) -> np.ndarray:
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = Dinov2Model.from_pretrained(model_name).eval().to(device)
    dataset = ImageListDataset(manifest)
    def collate(images: list[Image.Image]) -> dict[str, torch.Tensor]:
        return processor(images=images, return_tensors="pt")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    batches = []
    with torch.inference_mode():
        for inputs in tqdm(loader, desc="dinov2_layer16"):
            outputs = model(**{key: value.to(device) for key, value in inputs.items()},
                            output_hidden_states=True, return_dict=True)
            features = outputs.hidden_states[BLOCK_INDEX + 1][:, 0, :]
            batches.append(features.float().cpu().numpy())
    result = np.concatenate(batches, axis=0).astype(np.float32)
    if result.shape != (len(dataset), FEATURE_DIM):
        raise RuntimeError(f"unexpected embedding shape: {result.shape}")
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()
    features = extract_layer16(args.image_list, args.batch_size, torch.device(args.device), args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, features)

if __name__ == "__main__":
    main()
