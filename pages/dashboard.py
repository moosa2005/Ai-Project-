import streamlit as st
import json
import os
import torch
import pandas as pd
from pathlib import Path
from shared import inject_custom_css, get_config, load_models

# Apply CSS injection
inject_custom_css()

# Header Section
st.markdown('<div class="gradient-text">ANPR Platform Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Automatic Number Plate Recognition & DeepSORT Vehicle Tracking</div>', unsafe_allow_html=True)

# Main Stats Layout
cfg = get_config()
records_path = Path(cfg.get("output", {}).get("json_file", "output/records.json"))

total_records = 0
total_sessions = 0
unique_plates = set()

if records_path.exists():
    try:
        with open(records_path, "r", encoding="utf-8") as f:
            records = json.load(f)
            if isinstance(records, list):
                total_records = len(records)
                # Count sessions and unique plates
                for rec in records:
                    track_id = rec.get("track_id")
                    if track_id is not None:
                        total_sessions += 1
                    plate = rec.get("best_plate_number") or rec.get("tier1_text")
                    if plate:
                        unique_plates.add(plate.strip().upper())
    except Exception:
        pass

# Quick Statistics Cards
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-value">{total_records}</div><div class="metric-label">Total Records</div></div>',
        unsafe_allow_html=True
    )
with col2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-value">{len(unique_plates)}</div><div class="metric-label">Unique Vehicles</div></div>',
        unsafe_allow_html=True
    )
with col3:
    device_label = "GPU" if torch.cuda.is_available() else "CPU"
    st.markdown(
        f'<div class="metric-card"><div class="metric-value">{device_label}</div><div class="metric-label">Hardware Device</div></div>',
        unsafe_allow_html=True
    )
with col4:
    yolo_conf = cfg.get("yolo", {}).get("confidence", 0.45)
    st.markdown(
        f'<div class="metric-card"><div class="metric-value">{yolo_conf:.2f}</div><div class="metric-label">YOLO Confidence</div></div>',
        unsafe_allow_html=True
    )

st.markdown('<hr class="custom-hr"/>', unsafe_allow_html=True)

# Left Column: Configuration Settings, Right Column: System overview
col_left, col_right = st.columns([1, 1.2])

with col_left:
    st.markdown("### ⚙️ Pipeline Configuration")
    st.write("Tune model hyper-parameters dynamically for inference:")
    
    # Confidence Slider
    conf_val = st.slider("YOLO Detection Confidence", 0.1, 1.0, float(yolo_conf), 0.05)
    
    # IoU Slider
    yolo_iou = cfg.get("yolo", {}).get("iou_threshold", 0.5)
    iou_val = st.slider("YOLO IoU Threshold", 0.1, 1.0, float(yolo_iou), 0.05)
    
    # OCR Settings
    ocr_t1 = cfg.get("ocr", {}).get("tier1_min_pct", 80.0)
    ocr_t2 = cfg.get("ocr", {}).get("tier2_min_pct", 50.0)
    
    t1_val = st.slider("OCR Tier 1 Min Height % (Main Plate Number)", 10.0, 100.0, float(ocr_t1), 5.0)
    t2_val = st.slider("OCR Tier 2 Min Height % (Mfg Year / City)", 10.0, 100.0, float(ocr_t2), 5.0)
    
    # Save parameters to config.json
    if st.button("Apply & Save Configurations", type="primary"):
        cfg["yolo"]["confidence"] = conf_val
        cfg["yolo"]["iou_threshold"] = iou_val
        cfg["ocr"]["tier1_min_pct"] = t1_val
        cfg["ocr"]["tier2_min_pct"] = t2_val
        
        try:
            config_path = Path(__file__).parent.parent / "config.json"
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
            st.success("Configuration updated and models re-initializing!")
            # Clear caches to force reload
            st.cache_resource.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Failed to update config.json: {e}")

with col_right:
    st.markdown("### 🔍 System Architecture Overview")
    st.markdown("""
    This platform pipelines multiple deep learning and algorithmic layers:
    
    1. **Object Detection (YOLOv8)**:
       Locates the license plate boundaries on every frame. Trained to recognize multiple plate types.
       
    2. **Character Recognition (RapidOCR)**:
       Processes the plate crop image, performing text detection and recognition. Uses ONNX Runtime.
       
    3. **Height-based Tier Sorting**:
       Automatically segregates the characters into three hierarchy tiers (Main Plate Text, Secondary/Mfg Location/Year, and Extra Details).
       
    4. **DeepSORT Session Tracker**:
       Correlates detected license plates frame-by-frame using Kalman filters and deep appearance features, maintaining distinct tracking IDs.
       
    5. **Levenshtein String Fusion**:
       Intelligently merges tracks that yield highly similar plate strings (handling typical OCR fluctuation/noise).
    """)
    
    st.info("💡 **Getting Started:** Select **Single Image ANPR** or **Video Batch ANPR** from the sidebar menu to run plate recognition.")
