import streamlit as st
import cv2
import time
import numpy as np
from shared import inject_custom_css, load_models, get_config
from tracker import PlateTracker
from main import resolve_best_texts

# Apply CSS injection
inject_custom_css()

# Header
st.markdown('<div class="gradient-text">Real-Time ANPR Stream</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Stream frames live from webcam or simulate a real-time tracking camera feed.</div>', unsafe_allow_html=True)

# Load Models
detector, ocr, visualizer, device, is_cuda = load_models()
cfg = get_config()

# Select mode
stream_source = st.radio("Select Stream Source", ["💻 Local Webcam (Device 0)", "📁 Simulated Video File"])

# Live Control Button
run_stream = st.toggle("🔴 Start Live Inference Feed")

if run_stream:
    cap = None
    if stream_source == "💻 Local Webcam (Device 0)":
        cap = cv2.VideoCapture(0)
        st.info("Attempting to connect to Local Camera...")
    else:
        # Check if we have a default demo file
        demo_path = cfg.get("source", {}).get("path", "ANPR_Video.mp4")
        cap = cv2.VideoCapture(demo_path)
        if not cap.isOpened():
            st.warning(f"Could not open default video file: {demo_path}. Please upload a short video clip below to simulate.")
            uploaded_sim = st.file_uploader("Upload simulator clip...", type=["mp4", "avi"])
            if uploaded_sim:
                temp_path = "output/simulated_clip.mp4"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_sim.read())
                cap = cv2.VideoCapture(temp_path)
    
    if cap is not None and cap.isOpened():
        # Setup display placeholders
        col_feed, col_side = st.columns([2.2, 1])
        
        with col_feed:
            st.markdown("### 📽️ Camera Viewfinder")
            image_placeholder = st.empty()
            
        with col_side:
            st.markdown("### 📊 Active Tracking Sessions")
            metrics_placeholder = st.empty()
            merge_log_placeholder = st.empty()
            
        # Initialize Tracker
        tracker = PlateTracker(max_age=60)
        frame_idx = 0
        
        # Simulated/Stream FPS control
        fps_to_process = 5.0
        frame_interval = 1
        
        last_detections = []
        last_ocr_results = []
        last_processed_idx = -1
        
        t0 = time.time()
        
        # Simple loop
        while run_stream:
            ret, frame = cap.read()
            if not ret:
                # If video file, wrap around
                if stream_source == "📁 Simulated Video File":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    st.error("Camera disconnected.")
                    break
                    
            should_process = (frame_idx % frame_interval == 0)
            
            if should_process:
                detections = detector.detect(frame, use_tracker=False)
                detections = tracker.update(detections, frame_idx, frame)
                
                ocr_results = []
                for det in detections:
                    ocr_res = ocr.read_plate(det.crop_bgr)
                    ocr_results.append(ocr_res)
                    tracker.add_ocr_result(det.track_id, frame_idx, ocr_res)
                    
                display_ocr_results = resolve_best_texts(detections, ocr_results, tracker)
                annotated = visualizer.draw_frame(frame, detections, display_ocr_results)
                
                last_detections = detections
                last_ocr_results = ocr_results
                last_processed_idx = frame_idx
            else:
                # Carry tracks
                if last_processed_idx != -1:
                    tracker.duplicate_last_frame(last_processed_idx, frame_idx)
                detections = last_detections
                ocr_results = last_ocr_results
                display_ocr_results = resolve_best_texts(detections, ocr_results, tracker)
                annotated = visualizer.draw_frame(frame, detections, display_ocr_results)
                
            # Render to streamlit placeholder
            image_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Show live session metrics in side column
            active_tracks = []
            for track_id, track in tracker.tracks.items():
                best_t1 = track.get_best_text("tier1_text")
                if best_t1:
                    active_tracks.append(f"🆔 **Track #{track_id}**: `{best_t1}` (Detections: {len(track.detections_history)})")
            
            if active_tracks:
                metrics_placeholder.markdown("\n\n".join(active_tracks))
            else:
                metrics_placeholder.info("Tracking vehicles...")
                
            # Display any merge tracking events
            merges = []
            for src, dest in tracker.canonical_ids.items():
                merges.append(f"🔗 Merged track #{src} into canonical track #{dest}")
            if merges:
                merge_log_placeholder.markdown("#### Merge Log:\n" + "\n".join([f"- {m}" for m in merges]))
                
            frame_idx += 1
            # Add a small sleep to simulate target FPS
            time.sleep(0.01)
            
        cap.release()
    else:
        st.error("Failed to connect to media source. Verify device connections.")
else:
    st.info("Toggle 'Start Live Inference Feed' above to capture camera frames.")
