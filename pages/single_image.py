import streamlit as st
import cv2
import numpy as np
import json
import time
from pathlib import Path
from shared import inject_custom_css, load_models, get_config

# Apply CSS injection
inject_custom_css()

# Header
st.markdown('<div class="gradient-text">Single Image ANPR</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Upload a vehicle image to locate plates and extract character tiers.</div>', unsafe_allow_html=True)

# Load Models
detector, ocr, visualizer, device, is_cuda = load_models()

# File Uploader
uploaded_file = st.file_uploader("Choose a vehicle image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read Image
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if image is None:
        st.error("Failed to decode image. Please upload a valid image file.")
    else:
        st.markdown('<hr class="custom-hr"/>', unsafe_allow_html=True)
        
        # UI Columns
        col_img_left, col_img_right = st.columns(2)
        
        # Run Pipeline
        with st.spinner("Processing image through AI pipeline..."):
            t_start = time.time()
            detections = detector.detect(image, use_tracker=False)
            
            ocr_results = []
            for det in detections:
                ocr_res = ocr.read_plate(det.crop_bgr)
                ocr_results.append(ocr_res)
                
            annotated_image = visualizer.draw_frame(image, detections, ocr_results)
            t_elapsed = time.time() - t_start
            
        with col_img_left:
            st.markdown("### 📷 Original Image")
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
            
        with col_img_right:
            st.markdown("### 🎯 Processed Detection")
            st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Inference complete in {t_elapsed:.3f}s. Found {len(detections)} plate(s).")
            
        st.markdown('<hr class="custom-hr"/>', unsafe_allow_html=True)
        
        # Details display
        if not detections:
            st.warning("No license plates detected in the image.")
        else:
            st.markdown("### 🔍 Extracted License Plate Details")
            
            # Display each crop + text tiers
            for i, (det, ocr_res) in enumerate(zip(detections, ocr_results)):
                st.markdown(f"#### 🏷️ Plate Detection #{i+1}")
                
                col_crop, col_tiers = st.columns([1, 3])
                
                with col_crop:
                    # Show Crop
                    st.image(cv2.cvtColor(det.crop_bgr, cv2.COLOR_BGR2RGB), caption=f"Crop (Conf: {det.confidence:.2%})", use_container_width=True)
                    
                with col_tiers:
                    if ocr_res.get("success"):
                        st.markdown(f"""
                        <div class="ocr-card">
                            <span style="font-weight: 800; font-size: 1.2rem; color: #00C853;">Tier 1 (Main Plate):</span>
                            <span style="font-size: 1.3rem; font-weight: 700; margin-left: 10px;">{ocr_res.get('tier1_text') or 'N/A'}</span>
                            <br/><br/>
                            <span style="font-weight: 600; color: #FF8F00;">Tier 2 (City / Year):</span>
                            <span style="font-size: 1.1rem; margin-left: 10px;">{ocr_res.get('tier2_text') or 'N/A'}</span>
                            <br/><br/>
                            <span style="font-weight: 600; color: #888888;">Tier 3 (Fine Print):</span>
                            <span style="font-size: 1.0rem; margin-left: 10px;">{ocr_res.get('tier3_text') or 'N/A'}</span>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.info("Plate localized, but no characters resolved by OCR.")
                
            # Option to save results
            if st.button("💾 Log Detection Results to Session History", type="secondary"):
                cfg = get_config()
                records_path = Path(cfg.get("output", {}).get("json_file", "output/records.json"))
                records_path.parent.mkdir(parents=True, exist_ok=True)
                
                new_records = []
                for det, ocr_res in zip(detections, ocr_results):
                    new_records.append({
                        "source": uploaded_file.name,
                        "frame_idx": 0,
                        "bbox": det.bbox_xyxy,
                        "confidence": det.confidence,
                        "track_id": None,
                        "raw_text": ocr_res.get("raw_text", ""),
                        "tier1_text": ocr_res.get("tier1_text", ""),
                        "tier2_text": ocr_res.get("tier2_text", ""),
                        "tier3_text": ocr_res.get("tier3_text", ""),
                        "ocr_success": ocr_res.get("success", False),
                        "last_updated": time.time()
                    })
                
                # Read existing
                existing = []
                if records_path.exists():
                    try:
                        with open(records_path, "r", encoding="utf-8") as f:
                            existing = json.load(f)
                            if not isinstance(existing, list):
                                existing = []
                    except Exception:
                        existing = []
                
                with open(records_path, "w", encoding="utf-8") as f:
                    json.dump(existing + new_records, f, indent=2, ensure_ascii=False)
                    
                st.success(f"Successfully appended {len(new_records)} plate record(s) to records.json!")
