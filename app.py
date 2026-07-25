import streamlit as st
import os
import sys
from pathlib import Path

# Ensure backend/src directory is in the Python path
backend_root = Path(__file__).parent
if str(backend_root / "src") not in sys.path:
    sys.path.append(str(backend_root / "src"))

from shared import inject_custom_css, load_models

# Page configurations
st.set_page_config(
    page_title="ANPR Pipeline AI Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS styles
inject_custom_css()

# Pre-load models globally so that they are cached in the resource pool
with st.sidebar:
    st.markdown("### AI Engine Status")
    status_placeholder = st.empty()
    status_placeholder.info("Initializing models...")

try:
    detector, ocr, visualizer, device, is_cuda = load_models()
    with st.sidebar:
        if is_cuda:
            status_placeholder.success(f"Running on GPU ({device})")
        else:
            status_placeholder.warning(f"Running on CPU ({device})")
except Exception as e:
    with st.sidebar:
        status_placeholder.error(f"Error loading models: {e}")

# Create pages
dashboard_page = st.Page("pages/dashboard.py", title="System Dashboard", icon="📊", default=True)
single_image_page = st.Page("pages/single_image.py", title="Single Image ANPR", icon="🖼️")
video_processing_page = st.Page("pages/video_processing.py", title="Video Batch ANPR", icon="🎥")
live_camera_page = st.Page("pages/live_camera.py", title="Real-Time Tracking", icon="📷")
records_page = st.Page("pages/records.py", title="Session Records", icon="🗄️")

# Build navigation
pg = st.navigation({
    "ANPR Platform": [dashboard_page],
    "Core Capabilities": [single_image_page, video_processing_page, live_camera_page],
    "Logs & Records": [records_page]
})

# Run navigation
pg.run()
