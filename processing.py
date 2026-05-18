import cv2
import numpy as np
import tempfile
import time

from cache import make_key, get_cached, save_cached


def _setup_video_writer(output_path, fps, width, height, is_color=True):
    """Setup video writer with avc1 codec, falling back to mp4v."""
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height), isColor=is_color)
    if not out.isOpened():
        # Fallback to mp4v if avc1 is not available
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height), isColor=is_color)
    return out


def calculate_optical_flow(video_path, params, progress_callback=None):
    """
    Calculates optical flow, saves a visualization video, and returns movement scores.

    Args:
        video_path: Path to input video.
        params: Dictionary with keys:
            - resize_factor: Scale factor for frames (default 0.5 for speed).
            - subsample: Process every Nth frame (default 1 = all frames).
            - pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags: Farneback params.
        progress_callback: Optional callable(frame_idx, total_frames) for progress updates.

    Returns:
        (scores, output_video_path, error_message)
    """
    # Check cache first
    cache_key = make_key(video_path, "optical_flow", params)
    cached = get_cached(cache_key)
    if cached is not None:
        scores, cached_video_path = cached
        if progress_callback:
            progress_callback(100, 100)  # Signal completion
        return scores, cached_video_path, None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None, "Could not open video"

    ret, frame1 = cap.read()
    if not ret:
        return None, None, "Could not read first frame"

    # Parameters
    resize_factor = params.get('resize_factor', 0.5)
    subsample = max(1, int(params.get('subsample', 1)))

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Calculate output dimensions
    width = int(orig_width * resize_factor)
    height = int(orig_height * resize_factor)

    # Create temp file for output video
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    temp_output_path = temp_file.name
    temp_file.close()

    out = _setup_video_writer(temp_output_path, fps / subsample, width, height, is_color=True)

    # Downscale first frame
    frame1 = cv2.resize(frame1, (width, height))
    prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    hsv = np.zeros((height, width, 3), dtype=np.uint8)
    hsv[..., 1] = 255

    scores = []

    # Farneback parameters
    pyr_scale = params.get('pyr_scale', 0.5)
    levels = params.get('levels', 3)
    winsize = params.get('winsize', 15)
    iterations = params.get('iterations', 3)
    poly_n = params.get('poly_n', 5)
    poly_sigma = params.get('poly_sigma', 1.2)
    flags = params.get('flags', 0)

    frame_idx = 0

    while True:
        ret, frame2 = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Subsampling: skip frames not divisible by subsample
        if frame_idx % subsample != 0:
            continue

        # Downscale frame
        frame2 = cv2.resize(frame2, (width, height))
        next_frame = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prvs, next_frame, None,
            pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Visualization
        hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        out.write(bgr)
        scores.append(np.sum(mag))
        prvs = next_frame

        if progress_callback:
            progress_callback(frame_idx, total_frames)

    cap.release()
    out.release()

    # Save to cache
    cached_video_path = save_cached(cache_key, scores, temp_output_path)

    return scores, cached_video_path, None


def calculate_background_subtraction(video_path, params, progress_callback=None):
    """
    Calculates background subtraction, saves a visualization video, and returns movement scores.

    Args:
        video_path: Path to input video.
        params: Dictionary with keys:
            - resize_factor: Scale factor for frames (default 0.5 for speed).
            - subsample: Process every Nth frame (default 1 = all frames).
            - varThreshold: Variance threshold for MOG2 (default 25).
            - detectShadows: Whether to detect shadows (default False).
            - learningRate: Learning rate for background model (default -1 = auto).
        progress_callback: Optional callable(frame_idx, total_frames) for progress updates.

    Returns:
        (scores, output_video_path, error_message)
    """
    # Check cache first
    cache_key = make_key(video_path, "background_subtraction", params)
    cached = get_cached(cache_key)
    if cached is not None:
        scores, cached_video_path = cached
        if progress_callback:
            progress_callback(100, 100)  # Signal completion
        return scores, cached_video_path, None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None, "Could not open video"

    # Parameters
    resize_factor = params.get('resize_factor', 0.5)
    subsample = max(1, int(params.get('subsample', 1)))
    var_threshold = params.get('varThreshold', 25)
    detect_shadows = params.get('detectShadows', False)
    learning_rate = params.get('learningRate', -1)

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Calculate output dimensions
    width = int(orig_width * resize_factor)
    height = int(orig_height * resize_factor)

    # Create temp file for output video
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    temp_output_path = temp_file.name
    temp_file.close()

    out = _setup_video_writer(temp_output_path, fps / subsample, width, height, is_color=False)

    fgbg = cv2.createBackgroundSubtractorMOG2(
        varThreshold=var_threshold, detectShadows=detect_shadows
    )

    scores = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Subsampling
        if frame_idx % subsample != 0:
            continue

        # Downscale frame
        frame = cv2.resize(frame, (width, height))

        fgmask = fgbg.apply(frame, learningRate=learning_rate)
        out.write(fgmask)
        scores.append(cv2.countNonZero(fgmask))

        if progress_callback:
            progress_callback(frame_idx, total_frames)

    cap.release()
    out.release()

    # Save to cache
    cached_video_path = save_cached(cache_key, scores, temp_output_path)

    return scores, cached_video_path, None
