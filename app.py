import streamlit as st
import os
from pathlib import Path
import plotly.express as px
import time
from processing import calculate_optical_flow, calculate_background_subtraction
from analysis import run_pelt
from gemini_client import classify_activity
from cache import get_cache_size, format_size, clear_cache

st.set_page_config(layout="wide", page_title="Motion Detection Analysis")

st.title("Motion Detection & Activity Analysis")

# Sidebar
st.sidebar.header("Configuration")
default_video_dir = Path(__file__).resolve().parent
video_dir_input = st.sidebar.text_input("Video directory", value=str(default_video_dir))
video_dir = Path(video_dir_input).expanduser()
video_extensions = ('.mp4', '.avi', '.mov')

if video_dir.exists() and video_dir.is_dir():
    video_files = sorted(
        f.name for f in video_dir.iterdir()
        if f.is_file() and f.suffix.lower() in video_extensions
    )
    if video_files:
        preferred_video = "timelapse_ibens.mp4"
        default_video_index = video_files.index(preferred_video) if preferred_video in video_files else 0
        selected_video = st.sidebar.selectbox(
            "Select Video",
            video_files,
            index=default_video_index,
            key="selected_video",
        )
    else:
        st.sidebar.warning(f"No video files found in: {video_dir}")
        selected_video = None
else:
    st.sidebar.error(f"Video directory not found: {video_dir}")
    selected_video = None

# --- Method Configuration in Expanders ---
st.sidebar.markdown("---")
st.sidebar.subheader("Method Configuration")

# Method 1
with st.sidebar.expander("Method 1 Settings", expanded=True):
    method1 = st.selectbox("Method 1", ["Optical Flow", "Background Subtraction"], index=0, key="m1")

    # Optical Flow params for Method 1
    if method1 == "Optical Flow":
        m1_resize = st.slider("Resize factor", 0.1, 1.0, 0.5, 0.1, key="m1_resize",
                              help="Downscale frames for speed (0.5 = half resolution, ~4x faster)")
        m1_subsample = st.slider("Frame subsample", 1, 10, 1, 1, key="m1_subsample",
                                 help="Process every Nth frame (1 = all frames)")
        m1_params = {
            'resize_factor': m1_resize,
            'subsample': m1_subsample,
            'pyr_scale': 0.5,
            'levels': 3,
            'winsize': 15,
            'iterations': 3,
            'poly_n': 5,
            'poly_sigma': 1.2,
            'flags': 0
        }
    else:
        # Background Subtraction params for Method 1
        m1_resize = st.slider("Resize factor", 0.1, 1.0, 0.5, 0.1, key="m1_resize",
                              help="Downscale frames for speed (0.5 = half resolution)")
        m1_subsample = st.slider("Frame subsample", 1, 10, 1, 1, key="m1_subsample",
                                 help="Process every Nth frame")
        m1_var_threshold = st.slider("Var Threshold", 5, 100, 25, 1, key="m1_var",
                                     help="MOG2 variance threshold (default 16-50, lower = more sensitive)")
        m1_detect_shadows = st.checkbox("Detect shadows", value=False, key="m1_shadows")
        m1_params = {
            'resize_factor': m1_resize,
            'subsample': m1_subsample,
            'varThreshold': m1_var_threshold,
            'detectShadows': m1_detect_shadows,
            'learningRate': -1
        }

# Method 2
with st.sidebar.expander("Method 2 Settings", expanded=True):
    method2 = st.selectbox("Method 2", ["Optical Flow", "Background Subtraction"], index=1, key="m2")

    # Optical Flow params for Method 2
    if method2 == "Optical Flow":
        m2_resize = st.slider("Resize factor", 0.1, 1.0, 0.5, 0.1, key="m2_resize",
                              help="Downscale frames for speed")
        m2_subsample = st.slider("Frame subsample", 1, 10, 1, 1, key="m2_subsample",
                                 help="Process every Nth frame")
        m2_params = {
            'resize_factor': m2_resize,
            'subsample': m2_subsample,
            'pyr_scale': 0.5,
            'levels': 3,
            'winsize': 15,
            'iterations': 3,
            'poly_n': 5,
            'poly_sigma': 1.2,
            'flags': 0
        }
    else:
        # Background Subtraction params for Method 2
        m2_resize = st.slider("Resize factor", 0.1, 1.0, 0.5, 0.1, key="m2_resize",
                              help="Downscale frames for speed")
        m2_subsample = st.slider("Frame subsample", 1, 10, 1, 1, key="m2_subsample",
                                 help="Process every Nth frame")
        m2_var_threshold = st.slider("Var Threshold", 5, 100, 25, 1, key="m2_var",
                                     help="MOG2 variance threshold")
        m2_detect_shadows = st.checkbox("Detect shadows", value=False, key="m2_shadows")
        m2_params = {
            'resize_factor': m2_resize,
            'subsample': m2_subsample,
            'varThreshold': m2_var_threshold,
            'detectShadows': m2_detect_shadows,
            'learningRate': -1
        }

# Gemini API Key
with st.sidebar.expander("Gemini API (Optional)", expanded=False):
    if 'gemini_api_key' not in st.session_state:
        st.session_state.gemini_api_key = ""
    st.text_input("Gemini API Key", type="password", key="gemini_api_key")

# Cache Management
with st.sidebar.expander("Cache Management", expanded=False):
    cache_size, num_videos = get_cache_size()
    st.caption(f"Cache size: {format_size(cache_size)}")
    st.caption(f"Cached videos: {num_videos}")

    if st.button("Clear Cache", key="clear_cache_btn"):
        clear_cache()
        st.success("Cache cleared!")
        st.rerun()

# Main Content
if selected_video:
    video_path = str(video_dir / selected_video)

    # --- Row 1: Video Players ---
    st.header("Video Analysis")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original Video")
        st.caption(f"Showing: {selected_video}")
        st.video(video_path)

    # Processing
    if st.sidebar.button("Run Processing"):
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()

        # Check if methods are the same and params are identical
        methods_same = method1 == method2
        params_identical = m1_params == m2_params

        # Clear previous results
        if 'results' in st.session_state:
            del st.session_state['results']

        # Compute Method 1
        status_text.text(f"Processing {method1}...")
        start_time = time.time()

        def progress1(frame, total):
            progress = min(1.0, frame / total) if total > 0 else 0
            progress_bar.progress(int(progress * 50), text=f"{method1}: {frame}/{total} frames")

        if method1 == "Optical Flow":
            scores1, vid1_path, err1 = calculate_optical_flow(video_path, m1_params, progress1)
        else:
            scores1, vid1_path, err1 = calculate_background_subtraction(video_path, m1_params, progress1)

        elapsed1 = time.time() - start_time

        # Compute Method 2
        if methods_same and params_identical:
            # Reuse Method 1 results
            scores2, vid2_path, err2 = scores1, vid1_path, err1
            elapsed2 = 0
            reused = True
            status_text.text(f"Method 2 identical to Method 1 - reusing results")
        else:
            reused = False
            status_text.text(f"Processing {method2}...")
            start_time2 = time.time()

            def progress2(frame, total):
                progress = min(1.0, frame / total) if total > 0 else 0
                progress_bar.progress(50 + int(progress * 50), text=f"{method2}: {frame}/{total} frames")

            if method2 == "Optical Flow":
                scores2, vid2_path, err2 = calculate_optical_flow(video_path, m2_params, progress2)
            else:
                scores2, vid2_path, err2 = calculate_background_subtraction(video_path, m2_params, progress2)

            elapsed2 = time.time() - start_time2

        progress_bar.empty()
        status_text.empty()

        # Store results
        st.session_state['results'] = {
            'source_video': video_path,
            'source_name': selected_video,
            'm1': {'name': method1, 'scores': scores1, 'video': vid1_path, 'err': err1, 'elapsed': elapsed1},
            'm2': {'name': method2, 'scores': scores2, 'video': vid2_path, 'err': err2, 'elapsed': elapsed2, 'reused': reused},
        }

        st.rerun()

    # Display Results
    if 'results' in st.session_state and st.session_state['results'].get('source_video') == video_path:
        res = st.session_state['results']

        with col2:
            st.subheader(res['m1']['name'])
            st.caption(f"Processed in {res['m1']['elapsed']:.1f}s")
            if res['m1']['err']:
                st.error(res['m1']['err'])
            elif res['m1']['video']:
                st.video(res['m1']['video'])

        with col3:
            st.subheader(res['m2']['name'])
            if res['m2'].get('reused'):
                st.caption("(reused Method 1 results)")
            else:
                st.caption(f"Processed in {res['m2']['elapsed']:.1f}s")
            if res['m2']['err']:
                st.error(res['m2']['err'])
            elif res['m2']['video']:
                st.video(res['m2']['video'])

        # --- Row 2: Charts & PELT ---
        st.header("Movement Analysis")

        # PELT Controls
        pelt_col1, pelt_col2 = st.columns(2)
        with pelt_col1:
            penalty1 = st.slider(f"PELT Penalty ({res['m1']['name']})", 1, 100, 10, key="pen1",
                                 help="Higher penalty = fewer change points detected")
        with pelt_col2:
            if res['m2'].get('reused'):
                penalty2 = penalty1
                st.info("Methods identical - using same penalty")
            else:
                penalty2 = st.slider(f"PELT Penalty ({res['m2']['name']})", 1, 100, 10, key="pen2")

        min_seg_duration = st.slider("Min segment duration (frames)", 2, 50, 2, key="min_seg",
                                     help="Minimum frames between change points")

        # Run PELT with caching
        bkps1 = run_pelt(res['m1']['scores'], penalty1, min_size=min_seg_duration, use_cache=True)
        bkps2 = run_pelt(res['m2']['scores'], penalty2, min_size=min_seg_duration, use_cache=True)

        # Display number of change points
        st.caption(f"{res['m1']['name']}: {len(bkps1)} change points | {res['m2']['name']}: {len(bkps2)} change points")

        # Plot Charts
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            fig1 = px.line(y=res['m1']['scores'], title=f"{res['m1']['name']} Movement Score")
            for bkp in bkps1:
                fig1.add_vline(x=bkp, line_dash="dash", line_color="red")
            st.plotly_chart(fig1, use_container_width=True, key="movement_chart_method_1")

        with chart_col2:
            fig2 = px.line(y=res['m2']['scores'], title=f"{res['m2']['name']} Movement Score")
            for bkp in bkps2:
                fig2.add_vline(x=bkp, line_dash="dash", line_color="red")
            st.plotly_chart(fig2, use_container_width=True, key="movement_chart_method_2")

        # --- Row 3: Gemini ---
        st.header("Activity Classification (Gemini)")
        api_key = st.session_state.get('gemini_api_key', '')

        if st.button("Classify Activities"):
            if not api_key:
                st.error("Please enter a Gemini API Key in the sidebar (Gemini API section).")
            else:
                with st.spinner("Asking Gemini..."):
                    # Standard Prompt
                    resp_std = classify_activity(api_key, video_path, movement_scores=None)

                    # Enhanced Prompt (using Method 1 scores)
                    resp_enh = classify_activity(api_key, video_path, movement_scores=res['m1']['scores'])

                    g_col1, g_col2 = st.columns(2)
                    with g_col1:
                        st.subheader("Standard Classification")
                        st.json(resp_std)
                    with g_col2:
                        st.subheader("Enhanced Classification (with Movement Data)")
                        st.json(resp_enh)

else:
    st.info("Please select a video from the sidebar.")
