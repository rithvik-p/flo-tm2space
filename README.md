# flo — On-Orbit Flood Intelligence System

Built for the TM2Space X 418 Hackathon. flo runs directly
on satellite hardware and detects flooding from Sentinel-1 SAR imagery
before the data ever reaches the ground.

The core idea is simple: most satellite tiles captured during a pass are
useless — clouds, open ocean, dry land. Instead of downlinking everything
and processing it on the ground hours later, why not decide on the satellite
itself what's worth sending? That's what this system does.

---

## What it does

flo runs a two-stage pipeline on every incoming SAR tile:

**Stage 1 — Scene Triage**
A lightweight classifier sits on top of TerraMind's frozen encoder and
decides within milliseconds whether a tile is worth processing at all.
Tiles with no flood signal are discarded instantly. Only flagged tiles
proceed to Stage 2.

**Stage 2 — Flood Segmentation**
TerraMind-small runs full pixel-level flood segmentation on the flagged
tile and produces a binary flood mask. The mask (~50 KB) is what gets
downlinked — not the raw SAR tile (~500 MB).

The result: disaster response teams receive georeferenced flood maps
minutes after a satellite pass, instead of hours. And the satellite only
transmits a fraction of what it would otherwise send.

---

## Results

| Metric | Value |
|---|---|
| Otsu baseline mIoU | 0.43 |
| TerraMind mIoU | 0.71 |
| Triage recall at 15% budget | 81.3% |
| Bandwidth reduction | ~98.23% |

---

## How to run it

**Install dependencies**
```bash
pip install terratorch==1.1 diffusers==0.30.0
pip install streamlit streamlit-folium folium rasterio torch numpy groq
```

**Run the demo**
```bash
streamlit run app.py
```

**Run inference only (no UI)**
```bash
python infer.py --tile sample_input/your_tile.tif
```

Drop any Sentinel-1 GRD `.tif` files into `sample_input/` and the
pipeline handles the rest. If you have a WorldPop population density
raster, place it in `data/` and it will automatically be picked up for
population impact estimates.

---

## Training

If you want to retrain from scratch:

1. Run `notebooks/sen1floods11_training.ipynb` to fine-tune the
   segmentation head on Sen1Floods11. This uses IBM's TerraTorch
   framework and takes around 1-2 hours on a T4 GPU.

2. Run `notebooks/triage.ipynb` to train the triage classifier on top
   of the encoder embeddings from step 1. This takes under 10 minutes.

Both notebooks are self-contained and include dataset download steps.

---

## Dataset

- **Sen1Floods11** — Hand-labeled flood event chips from 11 global
  flood events. Sentinel-1 SAR input (VV + VH bands), binary flood
  masks as ground truth. [cloudtostreet/Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11)

- **Population data** — Any WorldPop 1km resolution population density
  raster. Drop it in `data/` and the system uses it automatically for
  impact estimation.

---

## Why SAR only

Optical satellites go blind during cloud cover — exactly when floods
are most severe. Sentinel-1 SAR sees through clouds, at night, in any
weather. The segmentation model is trained exclusively on SAR input
so it works in real operational conditions, not just on clear days.

---

## Built with

- [IBM TerraMind](https://github.com/IBM/terramind) — foundation model for Earth observation
- [TerraTorch](https://github.com/IBM/terratorch) — fine-tuning framework
- Sen1Floods11 — flood segmentation dataset
- Streamlit + Folium — demo interface
- Groq / LLaMA 3.3 70B — operational damage brief generation

---

## Limitations

The segmentation model was trained on the Sen1Floods11 hand-labeled
subset which covers global flood events. Performance on specific regional
SAR signatures (e.g. dense tropical vegetation, mountainous terrain) has
not been independently validated. Triage and segmentation share the same
training distribution — in a production system these should be trained
on separate datasets.

The population impact estimate uses a single point sample from the
population density raster at the tile center. It is a rough approximation,
not a precise measurement.

---

## Acknowledgements

This project was built during the TM2Space Orbital AI Hackathon using
IBM's TerraMind foundation model and the Sen1Floods11 dataset. The
orbital compute framing was inspired by TM2Space's OrbitLab platform.
