# FLO — TM2Space × TerraMind

**Hackathon:** TM2SxAeon418 — AI/ML in Space Track  
**Team:** Nova

---

## 1. Problem Statement

MOI-1 captures tens of gigabytes of SAR imagery per monsoon pass. Downlinking all of it, processing it on the ground, and handing it to an analyst takes 3–6 hours. Flooding doesn't wait that long. This system runs the entire pipeline on-orbit and downlinks a 13 KB damage brief instead of 26 GB of raw imagery — delivering priority dispatch zones and population estimates within 15 minutes of a satellite pass, at 99.9999% bandwidth reduction.

---

## 2. Orbital Feasibility

| Metric | Value |
|---|---|
| TerraMind-small weights (FP16) | ~200 MB |
| Triage head weights | ~0.4 MB |
| Total model footprint | ~200.4 MB |
| Peak VRAM at batch 1 | < 2 GB |
| Inference latency per tile (T4 GPU) | ~1.4 s |
| Estimated latency on Jetson Orin Nano | ~3–5 s (based on TOPS ratio: T4 ~65 TOPS INT8 vs. Jetson Orin Nano ~40 TOPS INT8) |
| Full 53-tile pass latency estimate (Jetson) | ~4–5 min total |

The two-stage design means 65–70% of tiles never reach the segmentation model, keeping total pass time under 5 minutes on Jetson hardware. One raw Sentinel-1 scene ≈ 500 MB — our downlink payload ≈ 13 KB. That's 99.9999% bandwidth saved per pass.

---

## How to Run This

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Groq API key (for the LLM damage brief)
export GROQ_API_KEY=your_key_here

# 3. Run the CLI inference pipeline on sample tiles
python infer.py --input sample_input/ --output outputs/orbital_downlink.json

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

## 🧠 Model Weights (External Assets)

Due to GitHub's file size limitations, the trained model weights are hosted externally. Please download these files and place them in the `/checkpoints` directory before launching the mission.

| Component | File Name | Description | Download Link |
| :--- | :--- | :--- | :--- |
| **Stage 1 (Triage)** | `triagehead.pth` | Lightweight Binary Classifier for Orbital Triage | [Download Here](https://drive.google.com/file/d/1Vk2COtNmEfNA23CiNblg7Chz7YqlpMLd/view?usp=sharing) |
| **Stage 2 (Segmentation)** | `best-mlu.ckpt` | IBM TerraTorch model for high-fidelity flood masking | [Download Here](https://drive.google.com/file/d/1hVbNIATYyDRwoMrTXXporKwdWE7U1Ynz/view?usp=sharing) |

### Installation via CLI
```bash
mkdir -p checkpoints
# Move downloaded files into checkpoints/

A Groq API key is optional. Without one, the LLM damage brief shows a placeholder — everything else (triage, segmentation, FSI score, map, JSON export) runs fully. To enable the brief:

```bash
export GROQ_API_KEY=your_key_here
```

---

## Repo Structure
```
.
├── README.md                   # this file
├── requirements.txt            # pinned dependencies
├── app.py                      # Streamlit dashboard
├── infer.py                    # CLI pipeline entry point
├── triage_training.py          # Stage 1 training script (for reproducibility)
├── src/
│   ├── config.py               # paths and constants
│   ├── model_defs.py           # TriageHead architecture
│   └── utils.py                # preprocess_sar, calculate_area, population_at_risk, fsi_score
├── model/
│   ├── triage_head.pth         # trained triage classifier (~0.4 MB)
│   └── best-mIoU.ckpt          # IBM Sen1Floods11 segmentation checkpoint (linked below)
├── sample_input/               # Ghana test tiles for demo (≤ 10 MB)
├── data/
│   └── worldpop_ghana_2020.tif # population raster (linked below if > 200 MB)
├── outputs/
│   └── orbital_downlink.json   # sample output from a full pass
└── slides.pdf                  # 5-minute presentation
```