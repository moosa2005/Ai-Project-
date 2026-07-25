import streamlit as st
import cv2
import numpy as np
import time
import os
import subprocess
import json
from pathlib import Path
from shared import inject_custom_css, load_models, get_config
from tracker import PlateTracker, clean_plate_text
from main import resolve_best_texts, save_session_json

# Apply CSS injection
inject_custom_css()

# Header
st.markdown('<div class="gradient-text">Video Batch ANPR</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Process full video clips frame-by-frame, run DeepSORT tracking, and compile records.</div>', unsafe_allow_html=True)

# Load Models
detector, ocr, visualizer, device, is_cuda = load_models()
cfg = get_config()

# File Uploader
uploaded_video = st.file_uploader("Upload a vehicle video...", type=["mp4", "avi", "mov", "mkv"])

if uploaded_video is not None:
    st.markdown('<hr class="custom-hr"/>', unsafe_allow_html=True)
    
    # Save uploaded file temporarily
    output_dir = Path(__file__).parent.parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    temp_in_path = output_dir / f"temp_in_{uploaded_video.name}"
    with open(temp_in_path, "wb") as f:
        f.write(uploaded_video.read())
        
    # Options
    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        fps_to_process = st.slider("Target Process FPS (Higher = more accurate tracking, Lower = faster)", 1, 30, 5)
    with col_opt2:
        max_age_sec = st.slider("Tracker Max Hold Time (Seconds to remember a lost plate)", 1.0, 5.0, 2.0, 0.5)
        
    if st.button("🚀 Start Pipeline Processing", type="primary"):
        # Setup Video Capturer
        cap = cv2.VideoCapture(str(temp_in_path))
        if not cap.isOpened():
            st.error("Error opening uploaded video file.")
        else:
            fps_orig = cap.get(cv2.CAP_PROP_FPS) or 25.0
            fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Setup Output paths
            video_name_clean = Path(uploaded_video.name).stem
            avi_out_path = output_dir / f"{video_name_clean}_processed.avi"
            mp4_out_path = output_dir / f"{video_name_clean}_processed.mp4"
            records_json_path = output_dir / f"{video_name_clean}_records.json"
            
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(str(avi_out_path), fourcc, fps_orig, (fw, fh))
            
            # Tracker setup
            max_age_frames = int(fps_orig * max_age_sec)
            tracker = PlateTracker(max_age=max_age_frames)
            
            frame_interval = max(1, int(round(fps_orig / fps_to_process)))
            
            # Processing UI
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            
            frame_idx = 0
            last_detections = []
            last_ocr_results = []
            last_processed_idx = -1
            t_start = time.time()
            
            while True:
                ret, frame = cap.read()
                if not ret:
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
                    # Skipped frame: Carry forward tracks
                    if last_processed_idx != -1:
                        tracker.duplicate_last_frame(last_processed_idx, frame_idx)
                        
                    detections = last_detections
                    ocr_results = last_ocr_results
                    display_ocr_results = resolve_best_texts(detections, ocr_results, tracker)
                    annotated = visualizer.draw_frame(frame, detections, display_ocr_results)
                    
                writer.write(annotated)
                frame_idx += 1
                
                # Update progress
                pct = frame_idx / total_frames if total_frames > 0 else 0.0
                progress_bar.progress(min(pct, 1.0))
                status_text.text(f"Processed frame {frame_idx}/{total_frames} ({pct:.1%}) | Processing FPS: {frame_idx / (time.time() - t_start):.1f}...")
                
            cap.release()
            writer.release()
            
            elapsed_time = time.time() - t_start
            st.success(f"Processing complete! Processed {frame_idx} frames in {elapsed_time:.1f}s.")
            
            # Save Session records
            save_session_json(tracker, str(records_json_path))
            
            # Append records to global records.json
            global_records_path = output_dir / "records.json"
            session_data = []
            for track_id, track in sorted(tracker.tracks.items()):
                best_t1 = track.get_best_text("tier1_text")
                best_t2 = track.get_best_text("tier2_text")
                best_t3 = track.get_best_text("tier3_text")
                session_data.append({
                    "source": uploaded_video.name,
                    "track_id": track_id,
                    "best_plate_number": best_t1,
                    "best_tier1_text": best_t1,
                    "best_tier2_text": best_t2,
                    "best_tier3_text": best_t3,
                    "first_frame": track.first_frame,
                    "last_frame": track.last_seen_frame,
                    "total_detections": len(track.detections_history),
                    "last_updated": time.time(),
                    "history": track.detections_history
                })
                
            existing_global = []
            if global_records_path.exists():
                try:
                    with open(global_records_path, "r", encoding="utf-8") as f:
                        existing_global = json.load(f)
                        if not isinstance(existing_global, list):
                            existing_global = []
                except Exception:
                    existing_global = []
            with open(global_records_path, "w", encoding="utf-8") as f:
                json.dump(existing_global + session_data, f, indent=2, ensure_ascii=False)
            
            # Convert AVI to MP4 for HTML5 Video rendering
            with st.spinner("Converting processed video to browser-playable MP4 format..."):
                try:
                    subprocess.run([
                        "ffmpeg", "-y", "-i", str(avi_out_path),
                        "-vcodec", "libx264", "-acodec", "aac",
                        "-pix_fmt", "yuv420p", str(mp4_out_path)
                    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    has_mp4 = True
                except Exception as e:
                    has_mp4 = False
                    st.warning(f"Browser playback conversion failed: {e}. You can still download the AVI video below.")
            
            # Video Playback or download
            st.markdown('<hr class="custom-hr"/>', unsafe_allow_html=True)
            col_v1, col_v2 = st.columns(2)
            
            with col_v1:
                st.markdown("### 🎥 Annotated Video Preview")
                if has_mp4 and mp4_out_path.exists():
                    st.video(str(mp4_out_path))
                else:
                    st.info("Browser playback preview not available. Download the processed AVI video file on the right.")
                    
            with col_v2:
                st.markdown("### ⬇️ Download Outputs")
                # Download buttons
                with open(avi_out_path, "rb") as file:
                    st.download_button(
                        label="🎬 Download Processed Video (AVI)",
                        data=file,
                        file_name=f"processed_{video_name_clean}.avi",
                        mime="video/x-msvideo"
                    )
                if has_mp4 and mp4_out_path.exists():
                    with open(mp4_out_path, "rb") as file:
                        st.download_button(
                            label="📱 Download Processed Video (MP4)",
                            data=file,
                            file_name=f"processed_{video_name_clean}.mp4",
                            mime="video/mp4"
                        )
                with open(records_json_path, "rb") as file:
                    st.download_button(
                        label="📄 Download Track Records (JSON)",
                        data=file,
                        file_name=f"records_{video_name_clean}.json",
                        mime="application/json"
                    )
            
            # Processed Sessions summary table
            st.markdown('<hr class="custom-hr"/>', unsafe_allow_html=True)
            st.markdown("### 🗂️ Resolved License Plates Summary")
            
            if not session_data:
                st.info("No vehicles/license plates tracked during this video session.")
            else:
                records_list = []
                for entry in session_data:
                    records_list.append({
                        "Vehicle Track ID": entry["track_id"],
                        "Resolved License Plate": entry["best_plate_number"],
                        "Secondary details (T2)": entry["best_tier2_text"],
                        "Fine Print (T3)": entry["best_tier3_text"],
                        "First Seen (Frame)": entry["first_frame"],
                        "Last Seen (Frame)": entry["last_frame"],
                        "Detections Count": entry["total_detections"]
                    })
                st.dataframe(records_list, use_container_width=True)
                
            # Clean up temporary uploads
            if temp_in_path.exists():
                temp_in_path.unlink()
