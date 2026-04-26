import os
import json
import torch
from terratorch.tasks import SemanticSegmentationTask
from src.config import (
    SEG_CKPT, TRIAGE_CKPT, SAMPLE_DIR, OUTPUT_DIR,
    TRIAGE_THRESHOLD, FLOOD_AREA_MIN_SQM
)
from src.model_defs import TriageHead
from src.utils import preprocess_sar, calculate_area


def load_orbital_system():
    print("\n🚀 Booting TM2Space Orbital Compute System...")

    # 1. Load the full segmentation model from checkpoint
    # The checkpoint contains: backbone + neck + UNet decoder + seg head
    # No need to train a separate segmentation head — it's all in the ckpt
    seg_task = SemanticSegmentationTask.load_from_checkpoint(
        SEG_CKPT,
        model_factory="EncoderDecoderFactory",
        model_args={
            "backbone": "terramind_v1_small",
            "backbone_pretrained": False,       # weights are already in the ckpt
            "backbone_modalities": ["S1GRD"],   # S1GRD only — matches your training
            "necks": [
                {"name": "SelectIndices", "indices": [2, 5, 8, 11]},
                {"name": "ReshapeTokensToImage", "remove_cls_token": False},
                {"name": "LearnedInterpolateToPyramidal"}
            ],
            "decoder": "UNetDecoder",
            "decoder_channels": [256, 128, 64, 32],
            "num_classes": 2,
        },
        map_location="cpu",
        strict=False  # allows mismatched S2L1C keys from pretraining — safe to ignore
    )
    seg_task.eval()

    # 2. Extract the backbone encoder from PixelWiseModel
    # PixelWiseModel stores the backbone as .encoder, not .backbone
    backbone = seg_task.model.encoder

    # 3. Load the trained triage gatekeeper head
    triage = TriageHead()
    triage.load_state_dict(torch.load(TRIAGE_CKPT, map_location="cpu"))
    triage.eval()

    print("✅ Orbital system online.\n")
    return seg_task, backbone, triage


def run_mission():
    seg_task, backbone, triage = load_orbital_system()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tiles = [f for f in os.listdir(SAMPLE_DIR) if f.endswith('.tif')]

    if len(tiles) == 0:
        print(f"❌ No .tif files found in {SAMPLE_DIR}")
        return

    payload = {"mission": "MOI-1", "alerts": []}

    total_raw_mb = len(tiles) * 500  # ~500MB per raw SAR capture
    downlink_kb = 0

    print(f"📡 Processing {len(tiles)} raw SAR captures on-orbit...")
    print("=" * 55)

    for tile in tiles:
        tile_path = os.path.join(SAMPLE_DIR, tile)
        img_tensor, coords = preprocess_sar(tile_path)

        # --- STAGE 1: TRIAGE GATEKEEPER ---
        with torch.no_grad():
            # backbone is the TerraMind encoder
            # returns list of [B, tokens, embed_dim] — take last (most semantic)
            features = backbone({"S1GRD": img_tensor})
            if isinstance(features, (list, tuple)):
                features = features[-1]

            # [1, 1024, 384] → mean over tokens → [1, 384]
            if len(features.shape) == 3:
                features = features.mean(dim=1)
            elif len(features.shape) == 4:
                features = features.mean(dim=[2, 3])

            triage_prob = torch.softmax(triage(features), dim=1)[0, 1].item()

        if triage_prob < TRIAGE_THRESHOLD:
            print(f"[-] {tile[:30]:30s} | TRIAGE: CLEAR  (p={triage_prob:.2f}) — discarding.")
            continue

        print(f"[~] {tile[:30]:30s} | TRIAGE: FLAGGED (p={triage_prob:.2f}) — running segmentation...")

        # --- STAGE 2: SEGMENTATION ---
        with torch.no_grad():
            # seg_task.model() runs the full pipeline: encoder → neck → decoder → head
            model_output = seg_task.model({"S1GRD": img_tensor})

            # ModelOutput is a dataclass — logits live in .output
            if hasattr(model_output, 'output'):
                logits = model_output.output
            else:
                logits = model_output  # fallback if already a tensor

            # logits: [1, 2, H, W] → argmax over classes → [H, W]
            mask = torch.argmax(logits, dim=1).squeeze().numpy()

        area_sqm = calculate_area(mask)
        severity = "HIGH" if area_sqm > FLOOD_AREA_MIN_SQM else "LOW"

        payload["alerts"].append({
            "target": tile,
            "lat": round(coords[0], 5),
            "lon": round(coords[1], 5),
            "triage_confidence": round(triage_prob, 4),
            "damage_area_sqm": area_sqm,
            "severity": severity
        })

        print(f"[!] {tile[:30]:30s} | ALERT: {severity} — {area_sqm:,.0f} sqm flooded.")
        downlink_kb += 0.5  # ~500 bytes per alert entry

    # --- SAVE DOWNLINK PAYLOAD ---
    payload_path = os.path.join(OUTPUT_DIR, "orbital_downlink.json")
    with open(payload_path, "w") as f:
        json.dump(payload, f, indent=4)

    downlink_kb += os.path.getsize(payload_path) / 1024

    print("\n" + "=" * 55)
    print("✅ MISSION COMPLETE — ORBITAL PIPELINE METRICS")
    print(f"   Tiles processed:         {len(tiles)}")
    print(f"   Alerts generated:        {len(payload['alerts'])}")
    print(f"   Raw Data (avoided):      {total_raw_mb} MB")
    print(f"   Actual Downlink:         {downlink_kb:.2f} KB")
    saved_pct = (1 - (downlink_kb / 1024) / total_raw_mb) * 100
    print(f"   Bandwidth Saved:         {saved_pct:.6f}%")
    print("=" * 55)
    print(f"\n📦 Downlink payload saved to: {payload_path}\n")


if __name__ == "__main__":
    run_mission()