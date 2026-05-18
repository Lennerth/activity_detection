import ruptures as rpt
import numpy as np
import streamlit as st


def _normalize_signal(signal):
    """Normalize signal to zero mean and unit variance for stable PELT."""
    arr = np.array(signal, dtype=np.float64)
    std = np.std(arr)
    if std == 0:
        return arr
    return (arr - np.mean(arr)) / std


@st.cache_data
def _pelt_cached(signal_tuple, penalty, min_size):
    """
    Cached PELT computation.

    Args:
        signal_tuple: Tuple of signal values (hashable for caching).
        penalty: Penalty parameter.
        min_size: Minimum segment size.

    Returns:
        List of change point indices.
    """
    signal_arr = _normalize_signal(np.array(signal_tuple))
    model = "rbf"
    algo = rpt.Pelt(model=model, min_size=min_size).fit(signal_arr)
    result = algo.predict(pen=penalty)
    return result


def run_pelt(signal, penalty, min_size=2, use_cache=True):
    """
    Runs PELT algorithm on the signal.

    Args:
        signal: List or array of movement scores.
        penalty: Penalty parameter for PELT (higher = fewer change points).
        min_size: Minimum segment size in samples (default 2).
        use_cache: Whether to use Streamlit caching (default True).

    Returns:
        List of change point indices.
    """
    if use_cache:
        # Convert to tuple for hashability
        signal_tuple = tuple(signal)
        return _pelt_cached(signal_tuple, penalty, min_size)
    else:
        signal_arr = _normalize_signal(signal)
        model = "rbf"
        algo = rpt.Pelt(model=model, min_size=min_size).fit(signal_arr)
        result = algo.predict(pen=penalty)
        return result
