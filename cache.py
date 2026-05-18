"""
Local artifact cache for processed videos and scores.

Uses (mtime, size) hash as cache key to avoid re-hashing large video files.
Cache directory: ./cache/ (relative to this file)
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

# Cache directory setup
CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def _get_video_metadata(video_path):
    """Get (mtime, size) for a video file."""
    stat = os.stat(video_path)
    return (stat.st_mtime, stat.st_size)


def make_key(video_path, method, params):
    """
    Create a cache key based on video metadata and processing parameters.

    Args:
        video_path: Path to the input video.
        method: String name of the method (e.g., 'optical_flow').
        params: Dictionary of processing parameters.

    Returns:
        Hex string cache key.
    """
    mtime, size = _get_video_metadata(video_path)
    # Sort params for consistent hashing
    params_str = json.dumps(params, sort_keys=True, default=str)
    key_data = f"{mtime}:{size}:{method}:{params_str}"
    return hashlib.sha1(key_data.encode()).hexdigest()


def get_cached(key):
    """
    Check if a cached result exists for the given key.

    Args:
        key: Cache key from make_key().

    Returns:
        (scores, video_path) tuple if cache hit, else None.
    """
    scores_path = CACHE_DIR / f"{key}.npy"
    video_path = CACHE_DIR / f"{key}.mp4"
    meta_path = CACHE_DIR / f"{key}.json"

    if scores_path.exists() and video_path.exists() and meta_path.exists():
        try:
            scores = np.load(scores_path).tolist()
            return scores, str(video_path)
        except Exception:
            # Corrupted cache - will be overwritten on next save
            return None
    return None


def save_cached(key, scores, temp_video_path):
    """
    Save results to cache.

    Args:
        key: Cache key.
        scores: List of movement scores.
        temp_video_path: Path to the temporary output video (will be moved).

    Returns:
        Path to the cached video file.
    """
    scores_path = CACHE_DIR / f"{key}.npy"
    video_path = CACHE_DIR / f"{key}.mp4"
    meta_path = CACHE_DIR / f"{key}.json"

    # Atomic write: write to temp then rename
    temp_scores = CACHE_DIR / f"{key}.npy.tmp"
    temp_video = CACHE_DIR / f"{key}.mp4.tmp"
    temp_meta = CACHE_DIR / f"{key}.json.tmp"

    try:
        # Save scores
        with open(temp_scores, 'wb') as f:
            np.save(f, np.array(scores))
        os.replace(temp_scores, scores_path)

        # Move video (from temp location to cache)
        shutil.move(temp_video_path, temp_video)
        os.replace(temp_video, video_path)

        # Save metadata
        with open(temp_meta, 'w') as f:
            json.dump({'key': key, 'num_frames': len(scores)}, f)
        os.replace(temp_meta, meta_path)

        return str(video_path)
    except Exception:
        # Cleanup on failure
        for p in [temp_scores, temp_video, temp_meta]:
            if Path(p).exists():
                Path(p).unlink()
        raise


def clear_cache():
    """Remove all cached files."""
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
        CACHE_DIR.mkdir(exist_ok=True)


def get_cache_size():
    """Return total cache size in bytes and number of cached videos."""
    total_size = 0
    num_videos = 0

    if not CACHE_DIR.exists():
        return 0, 0

    for f in CACHE_DIR.iterdir():
        if f.is_file():
            total_size += f.stat().st_size
            if f.suffix == '.mp4':
                num_videos += 1

    return total_size, num_videos


def format_size(size_bytes):
    """Format byte size as human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.1f} GB"
