import os
import json
import time
import glob
import rasterio
import torch
import numpy as np
import streamlit as st
import folium
from streamlit_folium import st_folium
from terratorch.tasks import SemanticSegmentationTask
from src.config import (
    SEG_CKPT, TRIAGE_CKPT, SAMPLE_DIR, OUTPUT_DIR,
    TRIAGE_THRESHOLD, FLOOD_AREA_MIN_SQM
)
from src.model_defs import TriageHead
from src.utils import preprocess_sar, calculate_area

# ─────────────────────────────────────────────
#  POPULATION DENSITY HELPER (AUTO-DETECT)
# ─────────────────────────────────────────────
def get_affected_population(lat, lon, area_sqm):
    """
    Estimate affected population using WorldPop density raster.
    Auto-detects any .tif file in data/ directory.
    Returns: integer estimate of people in the flooded area
    """
    # Auto-detect population density file
    pd_files = glob.glob("data/*_pd_*.tif") + glob.glob("data/population*.tif")
    if not pd_files:
        return 0
    
    pd_path = pd_files[0]  # Use first found
    
    try:
        with rasterio.open(pd_path) as src:
            # Sample population density at flood center
            coords_list = [(lon, lat)]
            samples = list(src.sample(coords_list))
            density_per_sqkm = float(samples[0][0])
            
            # Ignore negative/nodata values
            if density_per_sqkm < 0 or np.isnan(density_per_sqkm):
                return 0
            
            # Convert flooded area to sq km and multiply by density
            area_sqkm = area_sqm / 1_000_000.0
            affected_pop = density_per_sqkm * area_sqkm
            
            return int(round(affected_pop))
    except Exception:
        return 0

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TM2Space · Flo",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;600;700&family=Barlow+Condensed:wght@700;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Barlow', sans-serif;
    background-color: #080C10;
    color: #C8D6E0;
}
.stApp { background-color: #080C10; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem 2rem 2rem; max-width: 1600px; }

.tm2-header {
    border-bottom: 1px solid #1E3A4A;
    padding-bottom: 1rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: baseline;
    gap: 1.2rem;
}
.tm2-title {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 2.4rem;
    font-weight: 900;
    letter-spacing: 0.04em;
    color: #FFFFFF;
    text-transform: uppercase;
    line-height: 1;
}
.tm2-subtitle {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #3B9EBF;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}
.tm2-badge {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    background: #0D2233;
    border: 1px solid #1A4A6A;
    color: #3B9EBF;
    padding: 0.2rem 0.6rem;
    border-radius: 2px;
    letter-spacing: 0.1em;
    margin-left: auto;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 1px;
    background: #1E3A4A;
    border: 1px solid #1E3A4A;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: #080C10;
    padding: 1.2rem 1.5rem;
    position: relative;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
}
.metric-card.blue::before   { background: #3B9EBF; }
.metric-card.green::before  { background: #2ECC71; }
.metric-card.red::before    { background: #E74C3C; }
.metric-card.amber::before  { background: #F39C12; }
.metric-card.purple::before { background: #9B59B6; }

.metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #4A7A8A;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1;
}
.metric-unit {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #3B9EBF;
    margin-top: 0.2rem;
}

.section-header {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #3B9EBF;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    border-left: 3px solid #3B9EBF;
    padding-left: 0.6rem;
    margin-bottom: 0.8rem;
    margin-top: 1.2rem;
}

.alert-row {
    display: grid;
    grid-template-columns: 2fr 60px 100px 90px 100px 80px;
    gap: 0;
    border-bottom: 1px solid #0D2233;
    padding: 0.5rem 0.8rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem;
    align-items: center;
    transition: background 0.15s;
}
.alert-row:hover { background: #0D1A24; }
.alert-row.header {
    color: #4A7A8A;
    font-size: 0.62rem;
    letter-spacing: 0.1em;
    border-bottom: 1px solid #1E3A4A;
    padding-bottom: 0.4rem;
}
.severity-high {
    color: #E74C3C;
    font-weight: bold;
    letter-spacing: 0.1em;
}
.severity-low {
    color: #F39C12;
    letter-spacing: 0.1em;
}
.confidence-bar-wrap {
    background: #0D2233;
    height: 4px;
    border-radius: 2px;
    overflow: hidden;
    width: 100%;
}
.confidence-bar {
    height: 100%;
    background: #3B9EBF;
    border-radius: 2px;
}
.pop-high { color: #E74C3C; font-weight: bold; }
.pop-med  { color: #F39C12; }
.pop-low  { color: #2ECC71; }

.log-terminal {
    background: #040608;
    border: 1px solid #1E3A4A;
    border-radius: 2px;
    padding: 1rem 1.2rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem;
    max-height: 320px;
    overflow-y: auto;
    line-height: 1.8;
}
.log-terminal.brief-terminal {
    border-color: #2ECC71;
    background: #06110a;
    max-height: 500px;
}
.log-clear  { color: #4A7A8A; }
.log-flag   { color: #3B9EBF; }
.log-alert  { color: #E74C3C; }
.log-info   { color: #2ECC71; }

.stButton > button {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    background: #0D2233 !important;
    color: #3B9EBF !important;
    border: 1px solid #1E3A4A !important;
    border-radius: 2px !important;
    padding: 0.6rem 2rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #3B9EBF !important;
    color: #080C10 !important;
    border-color: #3B9EBF !important;
}

::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: #080C10; }
::-webkit-scrollbar-thumb { background: #1E3A4A; border-radius: 2px; }

.status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #2ECC71;
    box-shadow: 0 0 6px #2ECC71;
    margin-right: 6px;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  MODEL LOADER (cached)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    seg_task = SemanticSegmentationTask.load_from_checkpoint(
        SEG_CKPT,
        model_factory="EncoderDecoderFactory",
        model_args={
            "backbone": "terramind_v1_small",
            "backbone_pretrained": False,
            "backbone_modalities": ["S1GRD"],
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
        strict=False
    )
    seg_task.eval()
    backbone = seg_task.model.encoder

    triage = TriageHead()
    triage.load_state_dict(torch.load(TRIAGE_CKPT, map_location="cpu"))
    triage.eval()

    return seg_task, backbone, triage


# ─────────────────────────────────────────────
#  PIPELINE RUNNER
# ─────────────────────────────────────────────
def run_pipeline(seg_task, backbone, triage, tiles, log_placeholder, progress_placeholder):
    alerts = []
    log_lines = []
    
    total_raw_mb = float(len(tiles) * 150.0) 
    current_downlink_kb = 0.0

    def render_log():
        log_html = "<div class='log-terminal'>"
        for line in log_lines[-40:]:  
            log_html += line + "<br>"
        log_html += "</div>"
        log_placeholder.markdown(log_html, unsafe_allow_html=True)

    log_lines.append("<span class='log-info'>► SYSTEM BOOT COMPLETE. MISSION MOI-1 INITIATED.</span>")
    log_lines.append(f"<span class='log-info'>► {len(tiles)} TILES QUEUED FOR ORBITAL PROCESSING.</span>")
    log_lines.append("<span class='log-clear'>─────────────────────────────────────────</span>")
    render_log()

    for i, tile in enumerate(tiles):
        tile_path = os.path.join(SAMPLE_DIR, tile)
        progress_placeholder.progress((i + 1) / len(tiles), text=f"Processing tile {i+1}/{len(tiles)}")

        try:
            img_tensor, coords = preprocess_sar(tile_path)
        except Exception as e:
            log_lines.append(f"<span class='log-clear'>[-] {tile[:28]} | READ ERROR — skipping.</span>")
            render_log()
            continue

        # Stage 1: Triage
        with torch.no_grad():
            features = backbone({"S1GRD": img_tensor})
            if isinstance(features, (list, tuple)):
                features = features[-1]
            if len(features.shape) == 3:
                features = features.mean(dim=1)
            elif len(features.shape) == 4:
                features = features.mean(dim=[2, 3])
            triage_prob = torch.softmax(triage(features), dim=1)[0, 1].item()

        if triage_prob < TRIAGE_THRESHOLD:
            log_lines.append(
                f"<span class='log-clear'>[-] {tile[:28]:28s} | CLEAR  p={triage_prob:.2f} — discarded. [UL: {current_downlink_kb:.2f} KB]</span>"
            )
            render_log()
            continue

        log_lines.append(
            f"<span class='log-flag'>[~] {tile[:28]:28s} | FLAGGED p={triage_prob:.2f} — segmenting...</span>"
        )
        render_log()

        # Stage 2: Segmentation
        with torch.no_grad():
            model_output = seg_task.model({"S1GRD": img_tensor})
            logits = model_output.output if hasattr(model_output, 'output') else model_output
            mask = torch.argmax(logits, dim=1).squeeze().numpy()

        area_sqm = calculate_area(mask)
        severity = "HIGH" if area_sqm > FLOOD_AREA_MIN_SQM else "LOW"
        
        # Population impact
        pop_impact = get_affected_population(coords[0], coords[1], area_sqm)

        # Append alert
        alerts.append({
            "target": tile,
            "lat": round(coords[0], 5),
            "lon": round(coords[1], 5),
            "triage_confidence": round(triage_prob, 4),
            "damage_area_sqm": area_sqm,
            "severity": severity,
            "affected_pop": pop_impact
        })

        current_downlink_kb += 0.5
        sev_class = "log-alert" if severity == "HIGH" else "log-flag"
        
        pop_str = f"{pop_impact:,} est." if pop_impact > 0 else "0 est."
        log_lines.append(
            f"<span class='{sev_class}'>[!] {tile[:28]:28s} | {severity:4s} — "
            f"{area_sqm:>10,.0f} sqm | Pop: {pop_str:>12s} [UL: {current_downlink_kb:.2f} KB]</span>"
        )
        render_log()
        time.sleep(0.05)

    # Save payload
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    payload = {"mission": "MOI-1", "alerts": alerts}
    payload_path = os.path.join(OUTPUT_DIR, "orbital_downlink.json")
    with open(payload_path, "w") as f:
        json.dump(payload, f, indent=4)
    
    final_downlink_kb = current_downlink_kb + (os.path.getsize(payload_path) / 1024.0)

    log_lines.append("<span class='log-clear'>─────────────────────────────────────────</span>")
    log_lines.append(f"<span class='log-info'>► MISSION COMPLETE. {len(alerts)} ALERTS GENERATED.</span>")
    log_lines.append(f"<span class='log-info'>► DOWNLINK PAYLOAD SAVED. [FINAL UL: {final_downlink_kb:.4f} KB]</span>")
    render_log()

    progress_placeholder.empty()

    return alerts, total_raw_mb, final_downlink_kb, payload


# ─────────────────────────────────────────────
#  BUILD MAP (auto-center from data)
# ─────────────────────────────────────────────
def build_map(alerts):
    # Auto-calculate center from alerts if available
    if alerts:
        avg_lat = sum(a["lat"] for a in alerts) / len(alerts)
        avg_lon = sum(a["lon"] for a in alerts) / len(alerts)
        center = [avg_lat, avg_lon]
    else:
        center = [0, 0]  # World center if no data

    m = folium.Map(
        location=center,
        zoom_start=7 if alerts else 2,
        tiles="CartoDB dark_matter",
        prefer_canvas=True
    )

    for alert in alerts:
        color = "#E74C3C" if alert["severity"] == "HIGH" else "#F39C12"
        
        pop = alert.get("affected_pop", 0)
        if pop > 0:
            radius = max(3000, min(20000, pop * 50))
        else:
            radius = max(3000, min(15000, alert["damage_area_sqm"] / 500))

        folium.Circle(
            location=[alert["lat"], alert["lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.25,
            weight=1.5,
            popup=folium.Popup(
                f"""
                <div style='font-family:monospace;font-size:11px;color:#111;min-width:200px'>
                <b>{alert['target']}</b><br>
                Severity: <b style='color:{"#c0392b" if alert["severity"]=="HIGH" else "#e67e22"}'>{alert['severity']}</b><br>
                Area: <b>{alert['damage_area_sqm']:,.0f} sqm</b><br>
                Affected Pop: <b style='color:#9B59B6'>{alert.get('affected_pop', 0):,}</b><br>
                Confidence: <b>{alert['triage_confidence']:.0%}</b><br>
                Coords: {alert['lat']}, {alert['lon']}
                </div>
                """,
                max_width=240
            )
        ).add_to(m)

        folium.CircleMarker(
            location=[alert["lat"], alert["lon"]],
            radius=4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=1.0,
            weight=0
        ).add_to(m)

    return m


# ─────────────────────────────────────────────
#  MAIN UI
# ─────────────────────────────────────────────
def main():
    st.markdown("""
    <div class='tm2-header'>
        <div>
            <div class='tm2-title'>🛰️ TM2Space · Flo</div>
            <div class='tm2-subtitle'>MOI-1 · Flood Detection & Triage System · Powered by TerraMind</div>
        </div>
        <div class='tm2-badge'><span class='status-dot'></span>SYSTEM ONLINE</div>
    </div>
    """, unsafe_allow_html=True)

    # Initialize session state
    if "results" not in st.session_state:
        st.session_state.results = None

    with st.spinner("Loading orbital compute models..."):
        try:
            seg_task, backbone, triage = load_models()
        except Exception as e:
            st.error(f"❌ Failed to load models: {e}")
            return

    tiles = sorted([f for f in os.listdir(SAMPLE_DIR) if f.endswith('.tif')]) if os.path.exists(SAMPLE_DIR) else []

    # Metrics
    if st.session_state.results:
        r = st.session_state.results
        _n_alerts  = len(r["alerts"])
        _raw_mb    = float(r["total_raw_mb"])
        _dl_mb     = float(r["downlink_kb"]) / 1024.0
        _total_pop = sum(a.get('affected_pop', 0) for a in r['alerts'])
        
        if _raw_mb > 0:
            _saved_pct = (1.0 - (_dl_mb / _raw_mb)) * 100.0
        else:
            _saved_pct = 0.0
    else:
        _n_alerts  = 0
        _raw_mb    = float(len(tiles) * 150.0)
        _dl_mb     = 0.0
        _saved_pct = 0.0
        _total_pop = 0

    st.markdown(f"""
    <div class='metric-grid'>
        <div class='metric-card blue'>
            <div class='metric-label'>Tiles Processed</div>
            <div class='metric-value'>{len(tiles)}</div>
            <div class='metric-unit'>SAR CAPTURES</div>
        </div>
        <div class='metric-card red'>
            <div class='metric-label'>Flood Alerts</div>
            <div class='metric-value'>{_n_alerts}</div>
            <div class='metric-unit'>ACTIVE INCIDENTS</div>
        </div>
        <div class='metric-card amber'>
            <div class='metric-label'>Raw Data Avoided</div>
            <div class='metric-value'>{_raw_mb if st.session_state.results else 0:,.2f}</div>
            <div class='metric-unit'>MEGABYTES</div>
        </div>
        <div class='metric-card green'>
            <div class='metric-label'>Bandwidth Saved</div>
            <div class='metric-value'>{_saved_pct:.5f}</div>
            <div class='metric-unit'>PERCENT (%)</div>
        </div>
        <div class='metric-card purple'>
            <div class='metric-label'>Population at Risk</div>
            <div class='metric-value'>{_total_pop:,}</div>
            <div class='metric-unit'>ESTIMATED</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Run button
    col_btn, col_info = st.columns([1, 4])
    with col_btn:
        run_clicked = st.button("▶  LAUNCH MISSION", use_container_width=True)
    with col_info:
        pop_file = glob.glob("data/*_pd_*.tif") + glob.glob("data/population*.tif")
        pop_status = f"Population: {os.path.basename(pop_file[0])}" if pop_file else "Population: None"
        st.markdown(
            f"<div style='font-family:Share Tech Mono,monospace;font-size:0.7rem;color:#4A7A8A;"
            f"padding-top:0.7rem'>{len(tiles)} tiles · TerraMind-Small · S1GRD · Sen1Floods11 · {pop_status}</div>",
            unsafe_allow_html=True
        )

    # Pipeline execution
    if run_clicked and tiles:
        st.markdown("<div class='section-header'>Mission Log — Live Feed</div>", unsafe_allow_html=True)
        log_placeholder = st.empty()
        progress_placeholder = st.empty()

        alerts, total_raw_mb, downlink_kb, payload = run_pipeline(
            seg_task, backbone, triage, tiles,
            log_placeholder, progress_placeholder
        )

        st.session_state.results = {
            "alerts": alerts,
            "total_raw_mb": total_raw_mb,
            "downlink_kb": downlink_kb,
            "payload": payload
        }
        st.rerun()

    elif run_clicked and not tiles:
        st.warning("⚠️ No .tif files found in sample_input/. Add SAR tiles to proceed.")

    # Results rendering
    if st.session_state.results:
        r = st.session_state.results
        alerts = r["alerts"]

        col_map, col_alerts = st.columns([3, 2], gap="medium")

        with col_map:
            st.markdown("<div class='section-header'>Flood Detection Map</div>", unsafe_allow_html=True)
            flood_map = build_map(alerts)
            st_folium(flood_map, width=None, height=480, returned_objects=[])

        with col_alerts:
            st.markdown("<div class='section-header'>Alert Register</div>", unsafe_allow_html=True)

            if alerts:
                st.markdown("""
                <div class='alert-row header'>
                    <span>TARGET</span>
                    <span>SEV</span>
                    <span>AREA (SQM)</span>
                    <span>POP EST</span>
                    <span>CONFIDENCE</span>
                    <span>COORDS</span>
                </div>
                """, unsafe_allow_html=True)

                sorted_alerts = sorted(alerts, key=lambda x: x.get("affected_pop", 0), reverse=True)
                rows_html = ""
                for a in sorted_alerts:
                    sev_class = "severity-high" if a["severity"] == "HIGH" else "severity-low"
                    conf_pct = int(a["triage_confidence"] * 100)
                    name = a["target"].replace("_S1Hand.tif", "")[:20]
                    
                    pop = a.get("affected_pop", 0)
                    if pop > 1000:
                        pop_class = "pop-high"
                    elif pop > 100:
                        pop_class = "pop-med"
                    else:
                        pop_class = "pop-low"
                    
                    rows_html += f"""
                    <div class='alert-row'>
                        <span style='color:#8AB4C8;overflow:hidden;text-overflow:ellipsis;white-space:nowrap'>{name}</span>
                        <span class='{sev_class}'>{a['severity']}</span>
                        <span style='color:#C8D6E0'>{a['damage_area_sqm']:,.0f}</span>
                        <span class='{pop_class}'>{pop:,}</span>
                        <span>
                            <div class='confidence-bar-wrap'>
                                <div class='confidence-bar' style='width:{conf_pct}%'></div>
                            </div>
                            <span style='color:#4A7A8A;font-size:0.6rem'>{conf_pct}%</span>
                        </span>
                        <span style='color:#4A7A8A'>{a['lat']:.2f},{a['lon']:.2f}</span>
                    </div>
                    """
                st.markdown(rows_html, unsafe_allow_html=True)
            else:
                st.markdown(
                    "<div style='font-family:Share Tech Mono,monospace;font-size:0.75rem;"
                    "color:#4A7A8A;padding:1rem'>NO ALERTS GENERATED</div>",
                    unsafe_allow_html=True
                )

        # Downlink payload
        st.markdown("<div class='section-header'>Orbital Downlink Payload</div>", unsafe_allow_html=True)
        col_json, col_dl = st.columns([3, 1])
        with col_json:
            st.json(r["payload"], expanded=False)
        with col_dl:
            payload_str = json.dumps(r["payload"], indent=4)
            st.download_button(
                label="⬇  DOWNLOAD PAYLOAD",
                data=payload_str,
                file_name="orbital_downlink.json",
                mime="application/json",
                use_container_width=True
            )
            st.markdown(
                f"<div style='font-family:Share Tech Mono,monospace;font-size:0.65rem;"
                f"color:#4A7A8A;margin-top:0.5rem'>"
                f"SIZE: {r['downlink_kb']:.2f} KB<br>"
                f"VS RAW: {r['total_raw_mb']:,} MB<br>"
                f"RATIO: 1 : {int(max((r['total_raw_mb']*1024)/max(r['downlink_kb'], 0.001), 1)):,}"
                f"</div>",
                unsafe_allow_html=True
            )

        # LLM Brief (GENERIC VERSION)
        st.markdown("<div class='section-header'>AI Damage Brief — Operational Summary</div>", unsafe_allow_html=True)
        
        if "brief" not in st.session_state.results:
            brief_placeholder = st.empty()
            
            if not alerts:
                st.session_state.results["brief"] = "NO ALERTS TO SUMMARIZE."
                st.rerun()
            else:
                total_area = sum(a["damage_area_sqm"] for a in alerts)
                total_pop  = sum(a.get("affected_pop", 0) for a in alerts)
                high_alerts = [a for a in alerts if a["severity"] == "HIGH"]
                low_alerts  = [a for a in alerts if a["severity"] == "LOW"]
                sorted_by_pop = sorted(alerts, key=lambda x: x.get("affected_pop", 0), reverse=True)
                top3 = sorted_by_pop[:3]

                alert_lines = "\n".join([
                    f"- Tile {a['target'].replace('_S1Hand.tif','')} | "
                    f"Severity: {a['severity']} | "
                    f"Area: {a['damage_area_sqm']:,.0f} sqm | "
                    f"Pop Est: {a.get('affected_pop', 0):,} | "
                    f"Confidence: {a['triage_confidence']:.0%} | "
                    f"Coords: {a['lat']}, {a['lon']}"
                    for a in sorted_by_pop
                ])

                # GENERIC PROMPT - NO LOCATION ASSUMPTIONS
                prompt = f"""You are an orbital intelligence system onboard TM2Space's MOI-1 satellite.
You have just completed a flood detection pass using Sentinel-1 SAR imagery analyzed by the TerraMind foundation model.

MISSION DATA:
- Total tiles scanned: {len(tiles)}  
- Flood alerts generated: {len(alerts)}
- HIGH severity incidents: {len(high_alerts)}
- LOW severity incidents: {len(low_alerts)}
- Total estimated flooded area: {total_area:,.0f} sqm ({total_area/1_000_000:.2f} sq km)
- Estimated affected population: {total_pop:,} people (if population data available)
- Top 3 most impacted zones by population: {', '.join([a['target'].replace('_S1Hand.tif','') for a in top3])}

FULL ALERT REGISTER (sorted by population impact):
{alert_lines}

Write a concise operational damage brief for disaster response authorities.
Structure it as:
1. SITUATION SUMMARY (2-3 sentences, severity and scale with population impact if available)
2. PRIORITY DISPATCH ZONES (top 3 areas needing immediate response, with coordinates and estimated people affected)
3. RECOMMENDED ACTIONS (3 bullet points, specific and actionable based on flood extent and population density)
4. CONFIDENCE ASSESSMENT (1 sentence on model reliability and data limitations)

Tone: professional, direct, no fluff. Write as if lives depend on reading this fast.
Do not use markdown headers. Use the numbered structure above exactly.
Do not assume any specific country, region, or organization. Keep it generic and adaptable."""

                full_brief = ""
                try:
                    from groq import Groq
                    client = Groq()

                    brief_placeholder.markdown(
                        "<div class='log-terminal brief-terminal'><span class='log-info'>► AUTO-GENERATING DAMAGE BRIEF...</span></div>",
                        unsafe_allow_html=True
                    )

                    stream = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        max_tokens=600,
                        stream=True,
                        messages=[{"role": "user", "content": prompt}]
                    )

                    for chunk in stream:
                        delta = chunk.choices[0].delta.content
                        if delta:
                            full_brief += delta
                            escaped = full_brief.replace("\n", "<br>")
                            brief_placeholder.markdown(
                                f"<div class='log-terminal brief-terminal' style='color:#C8D6E0;'>"
                                f"<strong style='color:#2ECC71'>[INTELLIGENCE SECURED]</strong><br><br>"
                                f"{escaped}<span style='color:#3B9EBF'>▋</span></div>",
                                unsafe_allow_html=True
                            )

                    st.session_state.results["brief"] = full_brief
                    st.rerun()

                except ImportError:
                    st.session_state.results["brief"] = "ERROR: groq package not installed. Run: pip install groq"
                    st.rerun()
                except Exception as e:
                    st.session_state.results["brief"] = f"Brief generation failed: {e}"
                    st.rerun()

        else:
            escaped = st.session_state.results["brief"].replace("\n", "<br>")
            st.markdown(
                f"<div class='log-terminal brief-terminal' style='color:#C8D6E0;'>"
                f"<strong style='color:#2ECC71'>[INTELLIGENCE SECURED]</strong><br><br>{escaped}</div>",
                unsafe_allow_html=True
            )
            st.download_button(
                label="⬇  DOWNLOAD BRIEF",
                data=st.session_state.results["brief"],
                file_name="damage_brief.txt",
                mime="text/plain"
            )

if __name__ == "__main__":
    main()