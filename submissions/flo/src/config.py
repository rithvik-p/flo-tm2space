import os
from pathlib import Path

# --- PATH LOGIC ---
# Since this file is in 'src/', we go up one level to reach the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Folders
# This points to the Sen1Floods11 folder you just created in the project root
DATA_DIR = BASE_DIR / "Sen1Floods11"
S1_DIR = DATA_DIR / "S1"
LABEL_DIR = DATA_DIR / "Labels"

# Pipeline Folders
MODEL_DIR = BASE_DIR / "model"
SAMPLE_DIR = BASE_DIR / "sample_input"
OUTPUT_DIR = BASE_DIR / "outputs"

# --- CHECKPOINTS ---
# Ensure your IBM weights are named exactly this in the model folder
SEG_CKPT = MODEL_DIR / "best-mIoU.ckpt"
TRIAGE_CKPT = MODEL_DIR / "triage_head.pth"

# --- SAR NORMALIZATION (IBM SPECIFIC) ---
# The IBM notebook uses a clip-and-scale method for Sentinel-1:
# 1. Clip values between -30 and 0
# 2. Scale: (val + 15) / 15
S1_CLIP_MIN = -30.0
S1_CLIP_MAX = 0.0
S1_SCALE_OFFSET = 15.0
S1_SCALE_DIVISOR = 15.0
_raw_mb = 150  # Approximate size of each raw SAR tile in MB

# --- LOGIC THRESHOLDS ---
# Probability (0.0 to 1.0) above which the tile is flagged for full segmentation
TRIAGE_THRESHOLD = 0.5  

# Area threshold (sq meters) used to label an alert as "HIGH" severity in the JSON
FLOOD_AREA_MIN_SQM = 50000 

# Ensure output directory exists when this config is loaded
os.makedirs(OUTPUT_DIR, exist_ok=True)