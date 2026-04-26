import os
import torch
import torch.nn as nn
import rasterio
import numpy as np
from torch.utils.data import DataLoader, Dataset
from terratorch import BACKBONE_REGISTRY
from src.model_defs import TriageHead
from src.config import (
    S1_DIR, LABEL_DIR, TRIAGE_CKPT, 
    S1_CLIP_MIN, S1_CLIP_MAX, 
    S1_SCALE_OFFSET, S1_SCALE_DIVISOR
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Sen1TriageDataset(Dataset):
    def __init__(self, s1_files):
        self.s1_files = s1_files

    def __len__(self):
        return len(self.s1_files)

    def __getitem__(self, idx):
        s1_path = self.s1_files[idx]
        base_name = os.path.basename(s1_path).replace("_S1Hand.tif", "_LabelHand.tif")
        label_path = os.path.join(LABEL_DIR, base_name)
        
        if not os.path.exists(label_path):
            return None

        with rasterio.open(s1_path) as src:
            img = src.read([1, 2]).astype(np.float32)
            # Clean NaN/Inf BEFORE clipping — Sen1Floods11 has nodata pixels
            img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
            img = np.clip(img, S1_CLIP_MIN, S1_CLIP_MAX)
            img = (img + S1_SCALE_OFFSET) / S1_SCALE_DIVISOR

        with rasterio.open(label_path) as src:
            label_mask = src.read(1)
            label_mask = np.nan_to_num(label_mask, nan=0.0)
            is_flood = 1 if (label_mask == 1).sum() > (0.01 * label_mask.size) else 0
            
        return torch.tensor(img), torch.tensor(is_flood)


def collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)


def train():
    print(f"🛰️  Starting Orbital Triage Training on {DEVICE}...")
    
    if not os.path.exists(S1_DIR):
        print(f"❌ Error: Could not find S1 data at {S1_DIR}")
        return

    all_files = [os.path.join(S1_DIR, f) for f in os.listdir(S1_DIR) if f.endswith('.tif')]

    # HACKATHON TIP: If your laptop is slow, uncomment the line below
    # all_files = all_files[:100]

    if len(all_files) == 0:
        print("❌ Error: No .tif files found in S1 directory.")
        return

    print(f"📂 Found {len(all_files)} tiles.")

    dataset = Sen1TriageDataset(all_files)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    print("📥 Loading TerraMind-Small via BACKBONE_REGISTRY...")
    backbone = BACKBONE_REGISTRY.build(
        "terramind_v1_small",
        pretrained=True,
        modalities=["S1GRD"]
    ).to(DEVICE)
    
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False

    model = TriageHead().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(5):
        model.train()
        total_loss = 0
        skipped = 0
        valid_batches = 0

        for batch_idx, batch in enumerate(loader):
            # collate_fn returns None if all items in batch were None
            if batch is None:
                skipped += 1
                continue

            imgs, labels = batch
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            # Guard: skip any batch that still has NaN (corrupted tiles)
            if torch.isnan(imgs).any():
                skipped += 1
                continue

            with torch.no_grad():
                features = backbone({"S1GRD": imgs})

                # backbone returns list of [B, tokens, embed_dim]
                if isinstance(features, (list, tuple)):
                    features = features[-1]

                # [B, 1024, 384] → mean over tokens → [B, 384]
                if len(features.shape) == 4:
                    features = features.mean(dim=[2, 3])
                elif len(features.shape) == 3:
                    features = features.mean(dim=1)

            # Guard: skip if backbone somehow produced NaN
            if torch.isnan(features).any():
                skipped += 1
                continue

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            valid_batches += 1

        if valid_batches > 0:
            print(f"Epoch {epoch+1}/5 | Avg Loss: {total_loss/valid_batches:.4f} | Skipped batches: {skipped}")
        else:
            print(f"Epoch {epoch+1}/5 | ❌ No valid batches — all were skipped. Check your data paths.")

    os.makedirs(os.path.dirname(TRIAGE_CKPT), exist_ok=True)
    torch.save(model.state_dict(), TRIAGE_CKPT)
    print(f"✅ Triage head saved to {TRIAGE_CKPT}")


if __name__ == "__main__":
    train()