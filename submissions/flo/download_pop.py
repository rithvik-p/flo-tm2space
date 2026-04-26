import requests
import os

# Correct URL from WorldPop constrained dataset for Ghana 2020
url = "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/GHA/gha_ppp_2020_constrained.tif"
out_path = r"D:\dev\flo\data\worldpop_ghana_2020.tif"

os.makedirs(os.path.dirname(out_path), exist_ok=True)

print("Downloading WorldPop Ghana 2020...")
r = requests.get(url, stream=True)

if r.status_code != 200:
    # fallback to 1km unconstrained version
    print(f"Status {r.status_code} — trying fallback URL...")
    url = "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/GHA/gha_ppp_2020_1km_Aggregated.tif"
    r = requests.get(url, stream=True)

print(f"Status: {r.status_code}")
total = int(r.headers.get('content-length', 0))
downloaded = 0

with open(out_path, 'wb') as f:
    for chunk in r.iter_content(chunk_size=8192):
        f.write(chunk)
        downloaded += len(chunk)
        pct = (downloaded / total * 100) if total else 0
        print(f"\r  {pct:.1f}% — {downloaded//1024//1024} MB", end="", flush=True)

print(f"\n✅ Saved to {out_path} — size: {os.path.getsize(out_path)//1024//1024} MB")