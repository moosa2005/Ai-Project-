import streamlit as st
import json
import torch
import sys
from pathlib import Path

# Ensure backend/src directory is in the Python path
backend_root = Path(__file__).parent.parent
if str(backend_root / "src") not in sys.path:
    sys.path.append(str(backend_root / "src"))

from detector import PlateDetector
from ocr import PlateOCR
from visualizer import PlateVisualizer

@st.cache_resource
def get_config():
    config_path = backend_root / "config.json"
    cfg = {}
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as e:
            print(f"[WARN] Error loading config.json: {e}")
    return cfg

@st.cache_resource
def load_models():
    cfg = get_config()
    yolo_cfg = cfg.get("yolo", {})
    weights_rel = yolo_cfg.get("model_path", "weights/license_plate_detector.pt")
    weights_abs = str(backend_root / weights_rel)
    
    # Determine CPU/GPU device dynamically
    is_cuda = torch.cuda.is_available()
    device = "cuda" if is_cuda else "cpu"
    
    # Pre-configure torch.load monkey-patch for Ultralytics YOLO compatibility
    try:
        _original_torch_load = torch.load
        def _patched_torch_load(*args, **kwargs):
            if 'weights_only' not in kwargs:
                kwargs['weights_only'] = False
            return _original_torch_load(*args, **kwargs)
        torch.load = _patched_torch_load
    except Exception:
        pass
        
    detector = PlateDetector(
        model_path=weights_abs,
        confidence=yolo_cfg.get("confidence", 0.45),
        iou=yolo_cfg.get("iou_threshold", 0.5),
        device=device,
        classes=yolo_cfg.get("classes"),
        imgsz=yolo_cfg.get("imgsz", 640),
    )
    
    ocr = PlateOCR(
        tier1_min_pct=cfg.get("ocr", {}).get("tier1_min_pct", 80.0),
        tier2_min_pct=cfg.get("ocr", {}).get("tier2_min_pct", 50.0),
        resize_min_dim=cfg.get("ocr", {}).get("resize_min_dim", 1200),
        resize_max_dim=cfg.get("ocr", {}).get("resize_max_dim", 4000),
        use_cuda=is_cuda,
    )
    
    visualizer = PlateVisualizer(cfg.get("visualization", {}))
    
    return detector, ocr, visualizer, device, is_cuda

def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Main typography */
    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Title Gradient */
    .gradient-text {
        background: linear-gradient(90deg, #FF4B4B, #FF8F00, #00C853);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
        display: inline-block;
    }
    
    /* Subtitle styling */
    .subtitle-text {
        color: #888888;
        font-size: 1.1rem;
        margin-top: -0.5rem;
        margin-bottom: 2rem;
    }
    
    /* Glassmorphic Metrics Card */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease, border-color 0.3s ease;
        margin-bottom: 1rem;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: rgba(255, 255, 255, 0.25);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #FF4B4B;
        margin-bottom: 0.2rem;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #aaaaaa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* OCR Results Card */
    .ocr-card {
        background: rgba(255, 255, 255, 0.03);
        border-left: 5px solid #FF4B4B;
        border-radius: 4px 12px 12px 4px;
        padding: 1rem 1.5rem;
        margin-bottom: 1rem;
    }
    
    /* Custom divider */
    .custom-hr {
        height: 1px;
        background: linear-gradient(90deg, rgba(255, 75, 75, 0), rgba(255, 75, 75, 0.5), rgba(255, 75, 75, 0));
        border: none;
        margin: 2rem 0;
    }
    
    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .animate-fade-in {
        animation: fadeIn 0.6s ease-out forwards;
    }
    </style>
    """, unsafe_allow_html=True)
