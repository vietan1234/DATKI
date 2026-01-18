# -*- coding: utf-8 -*-
"""
UAV Detection & Tracking Dashboard

A comprehensive Streamlit dashboard for visualizing and analyzing
YOLOv8 detection and tracking results from UAV footage.

Usage:
    streamlit run app.py

Features:
    - Video playback (supports .avi and .mp4)
    - Real-time metrics display
    - Interactive charts (Plotly)
    - Run comparison (A vs B)
    - Tracking analysis (when available)
"""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Local imports
from src.device_utils import get_device_options_for_selectbox, parse_device_from_selection

# =============================================================================
# Configuration
# =============================================================================

st.set_page_config(
    page_title="UAV Detection Dashboard",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VIDEOS_DIR = PROJECT_ROOT / "videos"

# Color palette
COLORS = {
    "primary": "#667eea",
    "secondary": "#764ba2",
    "success": "#48bb78",
    "warning": "#ed8936",
    "danger": "#f56565",
    "info": "#4299e1",
    "dark": "#1a1a2e",
    "card_bg": "rgba(255,255,255,0.05)",
}

CLASS_COLORS = {
    "person": "#667eea",
    "car": "#48bb78",
    "truck": "#ed8936",
    "bus": "#f56565",
    "motorcycle": "#9f7aea",
    "bicycle": "#38b2ac",
}


# =============================================================================
# Custom CSS
# =============================================================================

def inject_custom_css():
    st.markdown("""
    <style>
    /* Dark theme base */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    /* ========== MAIN CONTENT TEXT - ALL WHITE ========== */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
        color: #ffffff !important;
    }
    .stApp p, .stApp span, .stApp label, .stApp div {
        color: #ffffff;
    }
    .stMarkdown, .stMarkdown p, .stMarkdown span {
        color: #ffffff !important;
    }
    
    /* Title styling - make it stand out */
    .stApp h1 {
        color: #ffffff !important;
        text-shadow: 0 2px 10px rgba(102, 126, 234, 0.5);
    }
    
    /* Selectbox, slider, checkbox labels */
    .stSelectbox label, .stSlider label, .stCheckbox label, 
    .stTextInput label, .stNumberInput label {
        color: #ffffff !important;
    }
    
    /* ========== INPUT FIELDS WITH WHITE BACKGROUND - BLACK TEXT ========== */
    /* Selectbox - force black text on all elements */
    .stSelectbox [data-baseweb="select"] {
        color: #000000 !important;
        background: #ffffff !important;
    }
    .stSelectbox [data-baseweb="select"] > div {
        color: #000000 !important;
        background: #ffffff !important;
    }
    .stSelectbox [data-baseweb="select"] div {
        color: #000000 !important;
    }
    .stSelectbox [data-baseweb="select"] span {
        color: #000000 !important;
    }
    /* Value container inside selectbox */
    [data-testid="stSelectbox"] [data-baseweb="select"] [class*="valueContainer"] {
        color: #000000 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] [class*="singleValue"] {
        color: #000000 !important;
    }
    /* Catch-all for selectbox internals */
    [data-testid="stSelectbox"] div[data-baseweb="select"] * {
        color: #000000 !important;
    }
    
    /* Text input - black text on white background */
    .stTextInput input {
        color: #000000 !important;
        background: #ffffff !important;
    }
    
    /* Number input - black text on white background */
    .stNumberInput input {
        color: #000000 !important;
        background: #ffffff !important;
    }
    
    /* Info, warning, success, error boxes */
    .stAlert p {
        color: inherit !important;
    }
    
    /* Caption text */
    .stCaption {
        color: rgba(255,255,255,0.7) !important;
    }
    
    /* Code blocks */
    .stCodeBlock {
        background: rgba(0,0,0,0.3) !important;
    }
    
    /* Expander */
    [data-testid="stExpander"] summary {
        color: #ffffff !important;
    }
    [data-testid="stExpander"] p {
        color: #ffffff !important;
    }
    
    /* ========== METRIC CARDS ========== */
    .metric-card {
        background: linear-gradient(135deg, rgba(102,126,234,0.2) 0%, rgba(118,75,162,0.2) 100%);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 40px rgba(102,126,234,0.3);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 10px 0;
    }
    .metric-label {
        font-size: 0.9rem;
        color: rgba(255,255,255,0.7);
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* ========== SECTION HEADERS ========== */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #fff !important;
        margin: 30px 0 20px 0;
        padding-bottom: 10px;
        border-bottom: 2px solid rgba(102,126,234,0.5);
    }
    
    /* ========== VIDEO CONTAINER ========== */
    .video-container {
        background: rgba(0,0,0,0.3);
        border-radius: 16px;
        padding: 10px;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    /* ========== SIDEBAR ========== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Sidebar text - ALL WHITE */
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown {
        color: #ffffff !important;
    }
    
    /* Sidebar section headers */
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #ffffff !important;
        font-weight: 600;
        margin-top: 20px;
    }
    
    /* Sidebar expander */
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 8px;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        color: #ffffff !important;
    }
    
    /* Sidebar radio buttons */
    [data-testid="stSidebar"] .stRadio label {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] .stRadio > div {
        background: rgba(255,255,255,0.05);
        border-radius: 8px;
        padding: 10px;
    }
    
    /* Sidebar selectbox */
    [data-testid="stSidebar"] .stSelectbox label {
        color: #ffffff !important;
    }
    
    /* Sidebar checkbox */
    [data-testid="stSidebar"] .stCheckbox label {
        color: #ffffff !important;
    }
    
    /* Sidebar caption/footer */
    [data-testid="stSidebar"] .stCaption {
        color: rgba(255,255,255,0.6) !important;
    }
    
    /* ========== MISC ========== */
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Table styling */
    .dataframe {
        font-size: 0.85rem;
    }
    .dataframe th, .dataframe td {
        color: #ffffff !important;
    }
    
    /* ========== DROPDOWN OPTIONS - BLACK TEXT ========== */
    /* Dropdown menu items should have dark text on light background */
    /* Target the popup menu container and all its children */
    div[data-baseweb="popover"] {
        color: #000000 !important;
    }
    div[data-baseweb="popover"] * {
        color: #000000 !important;
    }
    ul[role="listbox"] {
        color: #000000 !important;
    }
    ul[role="listbox"] li {
        color: #000000 !important;
    }
    ul[role="listbox"] li * {
        color: #000000 !important;
    }
    /* Streamlit selectbox dropdown items */
    [data-testid="stSelectbox"] ul li {
        color: #000000 !important;
    }
    [data-testid="stSelectbox"] ul li span {
        color: #000000 !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255,255,255,0.05);
        border-radius: 8px;
        padding: 10px 20px;
        color: #ffffff !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Progress bar text */
    .stProgress > div > div > div {
        color: #ffffff !important;
    }
    
    /* Button styling */
    .stButton button {
        color: #ffffff !important;
    }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# Data Loading Functions
# =============================================================================

@st.cache_data(ttl=60)
def get_available_runs() -> List[str]:
    """Get list of available runs from outputs directory."""
    if not OUTPUTS_DIR.exists():
        return []
    
    runs = []
    for item in OUTPUTS_DIR.iterdir():
        if item.is_dir() and item.name not in ["logs", "videos"]:
            # Check if it has any relevant files
            has_video = any(item.glob("*.avi")) or any(item.glob("*.mp4"))
            has_json = (item / "detections.json").exists() or (item / "summary.json").exists()
            if has_video or has_json:
                runs.append(item.name)
    
    return sorted(runs)


@st.cache_data(ttl=60)
def get_available_source_videos() -> List[str]:
    """Get list of available source videos."""
    if not VIDEOS_DIR.exists():
        return []
    
    videos = []
    for ext in ["*.mp4", "*.avi"]:
        videos.extend([v.name for v in VIDEOS_DIR.glob(ext)])
    
    return sorted(videos)


def find_run_video(run_name: str, prefer_slow: bool = True) -> Optional[Path]:
    """Find video for a run, preferring slow version if available."""
    run_dir = OUTPUTS_DIR / run_name
    if not run_dir.exists():
        return None
    
    videos = list(run_dir.glob("*.avi")) + list(run_dir.glob("*.mp4"))
    if not videos:
        return None
    
    if prefer_slow:
        slow_videos = [v for v in videos if "_slow" in v.stem]
        if slow_videos:
            return slow_videos[0]
    
    # Return first non-slow video
    normal_videos = [v for v in videos if "_slow" not in v.stem]
    return normal_videos[0] if normal_videos else videos[0]


@st.cache_data(ttl=60)
def load_summary(run_name: str) -> Optional[Dict[str, Any]]:
    """Load summary.json for a run."""
    summary_path = OUTPUTS_DIR / run_name / "summary.json"
    if not summary_path.exists():
        return None
    
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=60)
def load_metrics_df(run_name: str) -> Optional[pd.DataFrame]:
    """Load metrics.csv as DataFrame."""
    metrics_path = OUTPUTS_DIR / run_name / "metrics.csv"
    if not metrics_path.exists():
        return None
    
    return pd.read_csv(metrics_path)


@st.cache_data(ttl=60)
def load_detections(run_name: str) -> Optional[Dict[str, Any]]:
    """Load detections.json for a run."""
    det_path = OUTPUTS_DIR / run_name / "detections.json"
    if not det_path.exists():
        return None
    
    with det_path.open("r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# UI Components
# =============================================================================

def render_metric_card(label: str, value: str, icon: str = "📊"):
    """Render a styled metric card."""
    st.markdown(f"""
    <div class="metric-card">
        <div style="font-size: 2rem;">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_section_header(title: str):
    """Render a section header."""
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


def convert_to_browser_compatible(video_path: Path) -> Optional[Path]:
    """Convert any video to browser-compatible H.264 MP4.
    
    Browsers only support H.264 (avc1) codec reliably. Source videos using
    FMP4, MJPG, or other codecs need to be re-encoded.
    """
    import cv2
    
    # Create cache directory for web-compatible versions
    cache_dir = video_path.parent / "web_cache"
    cache_dir.mkdir(exist_ok=True)
    
    # Output path in cache dir
    output_path = cache_dir / f"{video_path.stem}_web.mp4"
    
    # Check if cached version exists and is newer than source
    if output_path.exists():
        if output_path.stat().st_mtime >= video_path.stat().st_mtime:
            return output_path
    
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Try H.264 codec first, fallback to mp4v
        for codec in ["avc1", "H264", "mp4v"]:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
            if writer.isOpened():
                break
        
        if not writer.isOpened():
            cap.release()
            return None
        
        # Convert frames
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
            frame_count += 1
        
        cap.release()
        writer.release()
        
        return output_path if output_path.exists() and frame_count > 0 else None
        
    except Exception as e:
        return None


def render_video_player(video_path: Path):
    """Render video player with automatic codec conversion for browser."""
    if not video_path.exists():
        st.warning(f"Video not found: {video_path}")
        return
    
    try:
        # Check if we need to convert (for browser compatibility)
        # Most videos from OpenCV/visdrone use non-H.264 codecs
        with st.spinner(f"Preparing video for playback..."):
            converted_path = convert_to_browser_compatible(video_path)
            
            if converted_path and converted_path.exists():
                video_path = converted_path
            else:
                # Try direct playback as fallback
                pass
        
        # Read video bytes
        video_bytes = video_path.read_bytes()
        
        st.markdown('<div class="video-container">', unsafe_allow_html=True)
        st.video(video_bytes, format="video/mp4")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.caption(f"📹 {video_path.name}")
    except Exception as e:
        st.error(f"Error loading video: {e}")


def render_metrics_overview(summary: Dict[str, Any]):
    """Render metrics overview cards."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        render_metric_card(
            "Total Frames",
            f"{summary.get('total_frames', 0):,}",
            "🎬"
        )
    
    with col2:
        render_metric_card(
            "Total Detections",
            f"{summary.get('total_detections', 0):,}",
            "🎯"
        )
    
    with col3:
        conf = summary.get('confidence', {})
        render_metric_card(
            "Avg Confidence",
            f"{conf.get('mean', 0):.1%}",
            "📈"
        )
    
    with col4:
        fps = summary.get('fps', 0)
        render_metric_card(
            "Video FPS",
            f"{fps:.1f}",
            "⚡"
        )


def render_class_distribution(summary: Dict[str, Any]):
    """Render class distribution pie chart."""
    class_counts = summary.get('class_counts', {})
    if not class_counts:
        st.info("No class distribution data available.")
        return
    
    df = pd.DataFrame([
        {"class": cls, "count": count}
        for cls, count in class_counts.items()
    ])
    
    colors = [CLASS_COLORS.get(cls, "#888") for cls in df["class"]]
    
    fig = px.pie(
        df,
        values="count",
        names="class",
        title="Class Distribution",
        color_discrete_sequence=colors,
        hole=0.4,
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        title_font_color="white",
        legend=dict(
            orientation="h", 
            yanchor="bottom", 
            y=-0.3,
            font=dict(color="white", size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_traces(textposition='inside', textinfo='percent+label', textfont=dict(color="white"))
    
    st.plotly_chart(fig, use_container_width=True)


def render_detections_timeline(metrics_df: pd.DataFrame):
    """Render detections over time chart."""
    if metrics_df is None or metrics_df.empty:
        st.info("No timeline data available.")
        return
    
    fig = go.Figure()
    
    # Total detections line
    fig.add_trace(go.Scatter(
        x=metrics_df["frame_index"],
        y=metrics_df["total_detections"],
        mode="lines",
        name="Total",
        line=dict(color=COLORS["primary"], width=2),
        fill="tozeroy",
        fillcolor="rgba(102,126,234,0.2)",
    ))
    
    # Add class-specific traces
    for cls in ["person", "car", "truck"]:
        if cls in metrics_df.columns:
            fig.add_trace(go.Scatter(
                x=metrics_df["frame_index"],
                y=metrics_df[cls],
                mode="lines",
                name=cls.capitalize(),
                line=dict(color=CLASS_COLORS.get(cls, "#888"), width=1.5),
            ))
    
    fig.update_layout(
        title="Detections Over Time",
        xaxis_title="Frame",
        yaxis_title="Count",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")
    
    st.plotly_chart(fig, use_container_width=True)


def render_confidence_histogram(detections_data: Dict[str, Any]):
    """Render confidence distribution histogram."""
    if not detections_data:
        st.info("No confidence data available.")
        return
    
    # Extract all confidences
    all_confs = []
    for frame in detections_data.get("frames", []):
        for det in frame.get("detections", []):
            all_confs.append(det.get("conf", 0))
    
    if not all_confs:
        st.info("No detections to analyze.")
        return
    
    fig = px.histogram(
        x=all_confs,
        nbins=50,
        title="Confidence Distribution",
        labels={"x": "Confidence", "y": "Count"},
        color_discrete_sequence=[COLORS["primary"]],
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")
    
    st.plotly_chart(fig, use_container_width=True)


def render_detections_table(detections_data: Dict[str, Any], max_rows: int = 500):
    """Render filterable detections table."""
    if not detections_data:
        st.info("No detections data available.")
        return
    
    # Build flat table
    rows = []
    for frame in detections_data.get("frames", []):
        frame_idx = frame.get("frame_index", 0)
        time_sec = frame.get("time_sec", 0)
        for det in frame.get("detections", []):
            bbox = det.get("bbox_xyxy", [0, 0, 0, 0])
            rows.append({
                "Frame": frame_idx,
                "Time (s)": round(time_sec, 2),
                "Class": det.get("class_name", "unknown"),
                "Confidence": round(det.get("conf", 0), 3),
                "X1": round(bbox[0], 1),
                "Y1": round(bbox[1], 1),
                "X2": round(bbox[2], 1),
                "Y2": round(bbox[3], 1),
            })
    
    if not rows:
        st.info("No detections found.")
        return
    
    df = pd.DataFrame(rows)
    
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        classes = ["All"] + sorted(df["Class"].unique().tolist())
        selected_class = st.selectbox("Filter by Class", classes)
    with col2:
        min_conf = st.slider("Min Confidence", 0.0, 1.0, 0.0, 0.05)
    with col3:
        frame_range = st.slider(
            "Frame Range",
            int(df["Frame"].min()),
            int(df["Frame"].max()),
            (int(df["Frame"].min()), int(df["Frame"].max()))
        )
    
    # Apply filters
    filtered_df = df.copy()
    if selected_class != "All":
        filtered_df = filtered_df[filtered_df["Class"] == selected_class]
    filtered_df = filtered_df[filtered_df["Confidence"] >= min_conf]
    filtered_df = filtered_df[
        (filtered_df["Frame"] >= frame_range[0]) &
        (filtered_df["Frame"] <= frame_range[1])
    ]
    
    st.dataframe(
        filtered_df.head(max_rows),
        use_container_width=True,
        hide_index=True,
    )
    
    if len(filtered_df) > max_rows:
        st.caption(f"Showing {max_rows} of {len(filtered_df)} rows")
    else:
        st.caption(f"Showing {len(filtered_df)} rows")


def render_comparison_metrics(summary_a: Dict, summary_b: Dict, name_a: str, name_b: str):
    """Render side-by-side comparison metrics."""
    
    # Build comparison table
    metrics = [
        ("Total Frames", summary_a.get("total_frames", 0), summary_b.get("total_frames", 0)),
        ("Total Detections", summary_a.get("total_detections", 0), summary_b.get("total_detections", 0)),
        ("Avg Detections/Frame", summary_a.get("avg_detections_per_frame", 0), summary_b.get("avg_detections_per_frame", 0)),
        ("Avg Confidence", summary_a.get("confidence", {}).get("mean", 0), summary_b.get("confidence", {}).get("mean", 0)),
        ("Duration (s)", summary_a.get("duration_sec", 0), summary_b.get("duration_sec", 0)),
    ]
    
    # Add class counts
    all_classes = set(summary_a.get("class_counts", {}).keys()) | set(summary_b.get("class_counts", {}).keys())
    for cls in sorted(all_classes):
        count_a = summary_a.get("class_counts", {}).get(cls, 0)
        count_b = summary_b.get("class_counts", {}).get(cls, 0)
        metrics.append((f"Count: {cls}", count_a, count_b))
    
    # Create DataFrame
    df = pd.DataFrame(metrics, columns=["Metric", name_a, name_b])
    
    # Add difference column
    df["Difference"] = df.apply(
        lambda row: f"{row[name_b] - row[name_a]:+.2f}" if isinstance(row[name_a], (int, float)) else "-",
        axis=1
    )
    
    st.dataframe(df, use_container_width=True, hide_index=True)
    
    # Auto insights
    render_section_header("📊 Auto Insights")
    
    insights = []
    
    det_a = summary_a.get("total_detections", 0)
    det_b = summary_b.get("total_detections", 0)
    if det_a != det_b:
        better = name_b if det_b > det_a else name_a
        diff = abs(det_b - det_a)
        pct = 100 * diff / max(det_a, det_b) if max(det_a, det_b) > 0 else 0
        insights.append(f"**{better}** has {diff:,} more detections ({pct:.1f}% difference)")
    
    conf_a = summary_a.get("confidence", {}).get("mean", 0)
    conf_b = summary_b.get("confidence", {}).get("mean", 0)
    if abs(conf_a - conf_b) > 0.01:
        better = name_b if conf_b > conf_a else name_a
        insights.append(f"**{better}** has higher average confidence ({max(conf_a, conf_b):.1%} vs {min(conf_a, conf_b):.1%})")
    
    if insights:
        for insight in insights:
            st.markdown(f"• {insight}")
    else:
        st.info("Runs have very similar metrics.")


# =============================================================================
# Page Renderers
# =============================================================================

def page_overview(run_name: str):
    """Render Overview page."""
    st.title(f"📊 Overview: {run_name}")
    
    summary = load_summary(run_name)
    metrics_df = load_metrics_df(run_name)
    
    if summary is None:
        st.warning(f"No summary.json found for run '{run_name}'. Please run build_metrics.py first.")
        st.code(f"python scripts/build_metrics.py --run {run_name}")
        return
    
    # Metrics cards
    render_metrics_overview(summary)
    
    st.markdown("---")
    
    # Video and charts
    col1, col2 = st.columns([3, 2])
    
    with col1:
        render_section_header("🎬 Video Result")
        video_path = find_run_video(run_name, prefer_slow=True)
        if video_path:
            # Video type selector
            prefer_slow = st.checkbox("Prefer slow version", value=True)
            video_path = find_run_video(run_name, prefer_slow=prefer_slow)
            render_video_player(video_path)
        else:
            st.info(f"No video found in outputs/{run_name}/")
    
    with col2:
        render_section_header("📈 Class Distribution")
        render_class_distribution(summary)
    
    # Timeline chart
    render_section_header("📉 Detections Over Time")
    render_detections_timeline(metrics_df)
    
    # Metrics CSV Table
    if metrics_df is not None and not metrics_df.empty:
        render_section_header("📋 Frame-by-Frame Metrics")
        
        # Show limited columns for cleaner view
        display_cols = ["frame_index", "total_detections", "avg_conf"]
        # Add class columns if they exist
        for cls in ["person", "car", "truck", "bus", "motorcycle", "bicycle"]:
            if cls in metrics_df.columns:
                display_cols.append(cls)
        
        available_cols = [c for c in display_cols if c in metrics_df.columns]
        
        st.dataframe(
            metrics_df[available_cols],
            use_container_width=True,
            height=300,
        )
        st.caption(f"Showing {len(metrics_df)} frames")


def page_detections(run_name: str):
    """Render Detections page."""
    st.title(f"🎯 Detections: {run_name}")
    
    summary = load_summary(run_name)
    detections_data = load_detections(run_name)
    
    if detections_data is None:
        st.warning(f"No detections.json found for run '{run_name}'. Please run export_detections.py first.")
        st.code(f"python scripts/export_detections.py --run {run_name}")
        return
    
    # Summary stats
    if summary:
        render_metrics_overview(summary)
        st.markdown("---")
    
    # Two columns: histogram and class breakdown
    col1, col2 = st.columns(2)
    
    with col1:
        render_section_header("📊 Confidence Distribution")
        render_confidence_histogram(detections_data)
    
    with col2:
        render_section_header("📈 Class Breakdown")
        if summary:
            render_class_distribution(summary)
    
    # Detections table
    render_section_header("📋 Detections Table")
    render_detections_table(detections_data)


def page_tracking(run_name: str):
    """Render Tracking page (for future tracking results)."""
    st.title(f"🔄 Tracking: {run_name}")
    
    # Check for tracks.json or similar
    tracks_path = OUTPUTS_DIR / run_name / "tracks.json"
    
    if not tracks_path.exists():
        st.info("🚧 Tracking analysis is available when you run the tracking pipeline.")
        st.markdown("""
        ### How to generate tracking data:
        
        1. Run the tracking script:
        ```powershell
        python src/run_track.py --source videos/your_video.mp4 --save-json
        ```
        
        2. The tracking results will be saved to `outputs/<run>/tracks.json`
        
        ### Tracking metrics that will be available:
        - Total tracks
        - Track length distribution
        - ID switches (if applicable)
        - Object trajectories over time
        """)
        return
    
    # Load and display tracking data
    with tracks_path.open("r", encoding="utf-8") as f:
        tracks_data = json.load(f)
    
    # TODO: Implement tracking visualization when tracks.json is available
    st.json(tracks_data)


def page_compare(run_a: str, run_b: str):
    """Render Compare Runs page."""
    st.title("⚖️ Compare Runs")
    
    if run_a == run_b:
        st.warning("Please select two different runs to compare.")
        return
    
    summary_a = load_summary(run_a)
    summary_b = load_summary(run_b)
    
    if summary_a is None:
        st.warning(f"No summary.json found for '{run_a}'")
        return
    if summary_b is None:
        st.warning(f"No summary.json found for '{run_b}'")
        return
    
    # Comparison header
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"📁 Run A: {run_a}")
    with col2:
        st.subheader(f"📁 Run B: {run_b}")
    
    st.markdown("---")
    
    # Metrics comparison
    render_section_header("📊 Metrics Comparison")
    render_comparison_metrics(summary_a, summary_b, run_a, run_b)
    
    # Side-by-side videos
    render_section_header("🎬 Video Comparison")
    col1, col2 = st.columns(2)
    
    with col1:
        video_a = find_run_video(run_a, prefer_slow=True)
        if video_a:
            render_video_player(video_a)
        else:
            st.info(f"No video for {run_a}")
    
    with col2:
        video_b = find_run_video(run_b, prefer_slow=True)
        if video_b:
            render_video_player(video_b)
        else:
            st.info(f"No video for {run_b}")
    
    # Timeline comparison
    render_section_header("📉 Timeline Comparison")
    metrics_a = load_metrics_df(run_a)
    metrics_b = load_metrics_df(run_b)
    
    if metrics_a is not None and metrics_b is not None:
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=metrics_a["frame_index"],
            y=metrics_a["total_detections"],
            mode="lines",
            name=run_a,
            line=dict(color=COLORS["primary"], width=2),
        ))
        
        fig.add_trace(go.Scatter(
            x=metrics_b["frame_index"],
            y=metrics_b["total_detections"],
            mode="lines",
            name=run_b,
            line=dict(color=COLORS["success"], width=2),
        ))
        
        fig.update_layout(
            title="Detections Over Time - Comparison",
            xaxis_title="Frame",
            yaxis_title="Detections",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            legend=dict(orientation="h", yanchor="bottom", y=-0.3),
        )
        fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")
        
        st.plotly_chart(fig, use_container_width=True)


def page_run_detection():
    """Render Run Detection page - select video and run YOLOv8."""
    st.title("🎯 Run Detection")
    
    st.markdown("""
    Select a source video and run YOLOv8 detection. Results will be saved 
    to a new run folder and can be viewed in the Overview page.
    """)
    
    render_section_header("📹 Select Source Video")
    
    source_videos = get_available_source_videos()
    
    if not source_videos:
        st.warning("No source videos found in videos/ folder.")
        st.info("Add .mp4 or .avi files to the videos/ folder to get started.")
        return
    
    # Initialize SEPARATE storage key (not linked to widget)
    # Widget keys get cleared when widget is not rendered
    if "_stored_source_video" not in st.session_state:
        st.session_state._stored_source_video = source_videos[0] if source_videos else None
    
    # Callback to update storage when selection changes
    def on_video_change():
        st.session_state._stored_source_video = st.session_state._widget_source_video
    
    # Video selector
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Calculate index from STORED value (not widget value)
        stored_video = st.session_state._stored_source_video
        default_idx = 0
        if stored_video in source_videos:
            default_idx = source_videos.index(stored_video)
        
        selected_video = st.selectbox(
            "Source Video",
            source_videos,
            index=default_idx,
            key="_widget_source_video",  # Widget key (may be cleared)
            on_change=on_video_change,   # Sync to storage key
            help="Select a video from the videos/ folder"
        )
        
        # Show video preview
        if selected_video:
            video_path = VIDEOS_DIR / selected_video
            if video_path.exists():
                render_video_player(video_path)
    
    with col2:
        st.markdown("**Video Info**")
        if selected_video:
            video_path = VIDEOS_DIR / selected_video
            size_mb = video_path.stat().st_size / (1024 * 1024)
            st.text(f"📁 Size: {size_mb:.1f} MB")
    
    render_section_header("⚙️ Detection Settings")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Model selection
        available_models = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
        
        # Check for custom trained models in weights/
        weights_dir = PROJECT_ROOT / "weights"
        if weights_dir.exists():
            custom_models = list(weights_dir.glob("*.pt"))
            for m in custom_models:
                if m.name not in available_models:
                    available_models.append(m.name)
        
        # Check runs/ for trained models
        runs_dir = PROJECT_ROOT / "runs"
        if runs_dir.exists():
            for train_run in runs_dir.rglob("weights/best.pt"):
                relative = train_run.relative_to(PROJECT_ROOT)
                available_models.append(str(relative))
        
        selected_model = st.selectbox(
            "Model",
            available_models,
            key="run_detection_model",
            help="Select YOLOv8 model (pretrained or custom trained)"
        )
    
    with col2:
        conf_threshold = st.slider(
            "Confidence Threshold",
            0.1, 0.9, 0.25, 0.05,
            key="run_detection_conf",
            help="Minimum confidence for detections"
        )
        
    with col3:
        iou_threshold = st.slider(
            "IoU Threshold",
            0.1, 0.9, 0.45, 0.05,
            key="run_detection_iou",
            help="IoU threshold for NMS"
        )
    
    col1, col2 = st.columns(2)
    with col1:
        # Initialize default run name from selected video if not set
        default_run_name = Path(selected_video).stem if selected_video else "run"
        if "run_detection_run_name" not in st.session_state:
            st.session_state.run_detection_run_name = default_run_name
        
        run_name = st.text_input(
            "Run Name",
            key="run_detection_run_name",
            help="Name for this detection run (used for output folder)"
        )
    
    with col2:
        device_options = get_device_options_for_selectbox()
        device = st.selectbox(
            "Device",
            device_options,
            key="run_detection_device",
            help="Select GPU or CPU for detection"
        )
    
    # Additional options
    col1, col2 = st.columns(2)
    with col1:
        save_slow = st.checkbox("Create slow version (4x)", value=True, 
                                key="run_detection_save_slow",
                                help="Create slowed-down video for easier viewing")
    with col2:
        auto_build_metrics = st.checkbox("Auto-build metrics", value=True,
                                         key="run_detection_auto_metrics",
                                         help="Automatically generate metrics after detection")
    
    st.markdown("---")
    
    # Run button
    if st.button("🚀 Run Detection", type="primary", use_container_width=True):
        if not selected_video:
            st.error("Please select a video first.")
            return
        
        run_name_clean = run_name.replace(" ", "_").lower()
        output_dir = OUTPUTS_DIR / run_name_clean
        
        # Create progress indicators
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            import subprocess
            import sys
            
            device_arg = parse_device_from_selection(device)
            
            # Step 1: Run YOLOv8 detection
            status_text.text("🔄 Running YOLOv8 detection...")
            progress_bar.progress(10)
            
            # Build command
            detect_cmd = [
                sys.executable, "-c",
                f'''
import sys
sys.path.insert(0, "src")
from ultralytics import YOLO
model = YOLO("{selected_model}")
results = model.predict(
    source="videos/{selected_video}",
    device="{device_arg}",
    conf={conf_threshold},
    iou={iou_threshold},
    save=True,
    project="outputs",
    name="{run_name_clean}",
    exist_ok=True,
    verbose=True,
)
print("Detection complete!")
'''
            ]
            
            result = subprocess.run(
                detect_cmd,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=600  # 10 min timeout
            )
            
            if result.returncode != 0:
                st.error(f"Detection failed: {result.stderr}")
                return
            
            progress_bar.progress(50)
            status_text.text("✅ Detection complete!")
            
            # Step 2: Export detections to JSON
            status_text.text("🔄 Exporting detections to JSON...")
            progress_bar.progress(60)
            
            export_cmd = [
                sys.executable, "scripts/export_detections.py",
                "--run", run_name_clean,
                "--source", f"videos/{selected_video}",
                "--model", selected_model,
                "--conf", str(conf_threshold),
                "--device", device_arg,
            ]
            
            result = subprocess.run(
                export_cmd,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=600
            )
            
            progress_bar.progress(80)
            
            # Step 3: Build metrics
            if auto_build_metrics:
                status_text.text("🔄 Building metrics...")
                
                metrics_cmd = [
                    sys.executable, "scripts/build_metrics.py",
                    "--run", run_name_clean,
                ]
                
                subprocess.run(
                    metrics_cmd,
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=120
                )
            
            progress_bar.progress(90)
            
            # Step 4: Create slow version
            if save_slow and output_dir.exists():
                status_text.text("🔄 Creating slow version...")
                
                # Find the result video
                result_videos = list(output_dir.glob("*.avi")) + list(output_dir.glob("*.mp4"))
                result_videos = [v for v in result_videos if "_slow" not in v.stem]
                
                if result_videos:
                    import cv2
                    
                    input_video = result_videos[0]
                    output_slow = input_video.with_name(input_video.stem + "_slowx4" + input_video.suffix)
                    
                    cap = cv2.VideoCapture(str(input_video))
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(output_slow), fourcc, fps, (w, h))
                    
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        for _ in range(4):  # Duplicate frames 4x
                            writer.write(frame)
                    
                    cap.release()
                    writer.release()
            
            progress_bar.progress(100)
            status_text.text("✅ All done!")
            
            # Clear cache to show new run
            st.cache_data.clear()
            
            # Save detection result to session state for persistence
            if "last_detection" not in st.session_state:
                st.session_state.last_detection = {}
            st.session_state.last_detection = {
                "run_name": run_name_clean,
                "output_dir": str(output_dir),
                "source_video": selected_video,
                "model": selected_model,
            }
            
            st.success(f"""
            🎉 Detection complete!
            
            - **Run name**: {run_name_clean}
            - **Output folder**: outputs/{run_name_clean}/
            - **Video**: {selected_video}
            - **Model**: {selected_model}
            """)
            
            # Show result video immediately
            render_section_header("🎬 Detection Result Video")
            
            # Find result videos
            result_videos = list(output_dir.glob("*.avi")) + list(output_dir.glob("*.mp4"))
            
            if result_videos:
                # Prefer slow version if exists
                slow_videos = [v for v in result_videos if "_slow" in v.stem]
                normal_videos = [v for v in result_videos if "_slow" not in v.stem]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**📹 Source Video**")
                    source_path = VIDEOS_DIR / selected_video
                    if source_path.exists():
                        render_video_player(source_path)
                
                with col2:
                    st.markdown("**🎯 Result Video (with detections)**")
                    # Show slow version if available, otherwise normal
                    result_vid = slow_videos[0] if slow_videos else normal_videos[0] if normal_videos else None
                    if result_vid:
                        render_video_player(result_vid)
            
            st.balloons()
            
        except subprocess.TimeoutExpired:
            st.error("Detection timed out after 10 minutes.")
        except Exception as e:
            st.error(f"Error during detection: {e}")
    
    # Show last detection results if exists (persisted across tab switches)
    elif "last_detection" in st.session_state and st.session_state.last_detection:
        last = st.session_state.last_detection
        output_dir = Path(last.get("output_dir", ""))
        
        if output_dir.exists():
            st.markdown("---")
            st.info(f"""
            **Last Detection Result:**
            - Run: {last.get('run_name')}
            - Video: {last.get('source_video')}
            - Model: {last.get('model')}
            """)
            
            render_section_header("🎬 Last Detection Result")
            
            # Find result videos
            result_videos = list(output_dir.glob("*.avi")) + list(output_dir.glob("*.mp4"))
            
            if result_videos:
                # Prefer slow version if exists
                slow_videos = [v for v in result_videos if "_slow" in v.stem]
                normal_videos = [v for v in result_videos if "_slow" not in v.stem]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**📹 Source Video**")
                    source_vid = last.get('source_video')
                    if source_vid:
                        source_path = VIDEOS_DIR / source_vid
                        if source_path.exists():
                            render_video_player(source_path)
                
                with col2:
                    st.markdown("**🎯 Result Video (with detections)**")
                    result_vid = slow_videos[0] if slow_videos else normal_videos[0] if normal_videos else None
                    if result_vid:
                        render_video_player(result_vid)


def page_training():
    """Render Training page - configure and run model fine-tuning."""
    st.title("🎓 Training")
    
    st.markdown("""
    Fine-tune YOLOv8 on custom data (e.g., VisDrone dataset) to improve detection 
    accuracy for UAV-specific scenarios.
    """)
    
    # Training status
    render_section_header("📊 Training Status")
    
    # Check for existing trained models
    runs_dir = PROJECT_ROOT / "runs" / "detect"
    trained_models = []
    
    if runs_dir.exists():
        for train_run in runs_dir.iterdir():
            if train_run.is_dir():
                best_pt = train_run / "weights" / "best.pt"
                if best_pt.exists():
                    trained_models.append({
                        "name": train_run.name,
                        "path": best_pt,
                        "size_mb": best_pt.stat().st_size / (1024 * 1024),
                    })
    
    if trained_models:
        st.success(f"Found {len(trained_models)} trained model(s)")
        
        for model in trained_models:
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.text(f"📦 {model['name']}")
            with col2:
                st.text(f"{model['size_mb']:.1f} MB")
            with col3:
                st.text(f"runs/detect/{model['name']}/weights/best.pt")
    else:
        st.info("No trained models found. Train a model below to get started.")
    
    render_section_header("⚙️ Training Configuration")
    
    # Dataset configuration
    st.markdown("### Dataset")
    
    col1, col2 = st.columns(2)
    
    with col1:
        dataset_options = [
            "VisDrone (auto-download)",
            "Custom YAML path",
        ]
        dataset_choice = st.selectbox("Dataset", dataset_options, index=0)
        
        if dataset_choice == "Custom YAML path":
            custom_yaml = st.text_input("YAML Path", "data/custom.yaml")
    
    with col2:
        # Check for VisDrone data
        visdrone_path = PROJECT_ROOT / "data" / "visdrone"
        if visdrone_path.exists():
            st.success("✅ VisDrone data found")
        else:
            st.warning("⚠️ VisDrone data not found (will download ~2GB)")
    
    st.markdown("### Model & Training Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        base_model = st.selectbox(
            "Base Model",
            ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"],
            index=0,
            help="Starting model for fine-tuning"
        )
        
        epochs = st.number_input("Epochs", 10, 300, 50, 10)
    
    with col2:
        batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=1)
        imgsz = st.selectbox("Image Size", [320, 416, 640, 800, 1280], index=2)
    
    with col3:
        device = st.selectbox(
            "Device",
            ["0 (GPU)", "cpu"],
            index=0,
        )
        project_name = st.text_input("Project Name", "finetune_visdrone")
    
    # Advanced options
    with st.expander("🔧 Advanced Options"):
        col1, col2 = st.columns(2)
        
        with col1:
            lr0 = st.number_input("Initial Learning Rate", 0.0001, 0.1, 0.01, format="%.4f")
            patience = st.number_input("Early Stopping Patience", 0, 100, 10)
        
        with col2:
            workers = st.number_input("Data Workers", 0, 16, 4)
            resume = st.checkbox("Resume from last checkpoint", value=False)
    
    st.markdown("---")
    
    # Training command preview
    device_arg = "0" if "GPU" in device else "cpu"
    dataset_arg = "VisDrone.yaml" if "VisDrone" in dataset_choice else custom_yaml if dataset_choice == "Custom YAML path" else "VisDrone.yaml"
    
    st.markdown("### 📋 Training Command Preview")
    
    cmd_preview = f"""yolo detect train \\
    model={base_model} \\
    data={dataset_arg} \\
    epochs={epochs} \\
    batch={batch_size} \\
    imgsz={imgsz} \\
    device={device_arg} \\
    project=runs/detect \\
    name={project_name}"""
    
    st.code(cmd_preview, language="bash")
    
    st.markdown("---")
    
    # Action buttons
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🚀 Start Training", type="primary", use_container_width=True):
            st.warning("⚠️ Training started! This may take several hours.")
            st.info("""
            Training is running in the background. You can:
            - Monitor progress in the terminal
            - Check `runs/detect/{project_name}/` for training logs
            - View TensorBoard: `tensorboard --logdir runs/detect/`
            
            After training completes:
            1. Go to **Run Detection** page
            2. Select your trained model: `runs/detect/{project_name}/weights/best.pt`
            3. Run detection to compare with baseline
            """.format(project_name=project_name))
            
            # Start training in background
            try:
                import subprocess
                import sys
                
                train_cmd = [
                    sys.executable, "-m", "ultralytics",
                    "detect", "train",
                    f"model={base_model}",
                    f"data={dataset_arg}",
                    f"epochs={epochs}",
                    f"batch={batch_size}",
                    f"imgsz={imgsz}",
                    f"device={device_arg}",
                    "project=runs/detect",
                    f"name={project_name}",
                    f"patience={patience}",
                    f"workers={workers}",
                ]
                
                if resume:
                    train_cmd.append("resume=True")
                
                # Start as background process (non-blocking)
                subprocess.Popen(
                    train_cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                
                st.success(f"Training process started for project: {project_name}")
                
            except Exception as e:
                st.error(f"Failed to start training: {e}")
    
    with col2:
        if st.button("📊 Open TensorBoard", use_container_width=True):
            st.info("""
            Run this command in a terminal to view training progress:
            
            ```
            tensorboard --logdir runs/detect/
            ```
            
            Then open: http://localhost:6006
            """)


# =============================================================================
# Main App
# =============================================================================

def main():
    inject_custom_css()
    
    # Sidebar
    with st.sidebar:
        st.markdown("# 🚁 UAV Analytics")
        st.markdown("---")
        
        # Navigation - Always visible
        st.markdown("### 🧭 Navigation")
        page = st.radio(
            "Page",
            [
                "🎯 Run Detection",
                "📊 Overview",
                "📋 Detections",
                "🔄 Tracking",
                "⚖️ Compare Runs",
                "🎓 Training",
            ],
            index=0,
            label_visibility="collapsed",
        )
        
        st.markdown("---")
        
        # Get available runs
        runs = get_available_runs()
        source_videos = get_available_source_videos()
        
        # Run selector (only show if runs exist and relevant page)
        if runs and page not in ["🎯 Run Detection", "🎓 Training"]:
            st.markdown("### 📁 Select Run")
            selected_run = st.selectbox(
                "Run",
                runs,
                index=0,
                label_visibility="collapsed",
            )
        else:
            selected_run = runs[0] if runs else None
        
        # Source videos info
        if source_videos:
            with st.expander(f"📹 Source Videos ({len(source_videos)})", expanded=False):
                for vid in source_videos:  # Show all videos
                    st.text(f"• {vid}")
        
        # Compare mode (only on Compare page)
        compare_run = None
        if page == "⚖️ Compare Runs" and runs and len(runs) > 1:
            st.markdown("---")
            st.markdown("### ⚖️ Compare Settings")
            col1, col2 = st.columns(2)
            with col1:
                run_a = st.selectbox("Run A", runs, index=0)
            with col2:
                other_runs = [r for r in runs if r != run_a]
                run_b = st.selectbox("Run B", other_runs, index=0) if other_runs else None
        
        st.markdown("---")
        st.caption("UAV Detection & Tracking")
        st.caption("© 2026 DATKI Project")
    
    # Main content based on page selection
    if page == "🎯 Run Detection":
        page_run_detection()
    elif page == "🎓 Training":
        page_training()
    elif page == "📊 Overview":
        if selected_run:
            page_overview(selected_run)
        else:
            st.warning("No runs found. Go to **Run Detection** to create your first run.")
    elif page == "📋 Detections":
        if selected_run:
            page_detections(selected_run)
        else:
            st.warning("No runs found. Go to **Run Detection** to create your first run.")
    elif page == "🔄 Tracking":
        if selected_run:
            page_tracking(selected_run)
        else:
            st.warning("No runs found. Go to **Run Detection** to create your first run.")
    elif page == "⚖️ Compare Runs":
        if runs and len(runs) >= 2:
            page_compare(run_a, run_b)
        else:
            st.warning("Need at least 2 runs to compare. Go to **Run Detection** to create more runs.")


if __name__ == "__main__":
    main()

