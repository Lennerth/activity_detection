# Motion Detection Playground

A comparative playground for motion detection and activity segmentation algorithms, tested on construction site timelapse videos.

## Overview

This repository compares classical computer vision methods (optical flow, background subtraction) with modern deep learning approaches (SAM 2, CLIP) for detecting and segmenting activities in timelapse footage. The goal is to automatically identify when different construction activities start and end.

## Repository Contents

| File | Description |
|------|-------------|
| [`motion_detection.ipynb`](motion_detection.ipynb) | Tutorial notebook with step-by-step exploration of all methods |
| [`app.py`](app.py) | Interactive Streamlit app for comparing methods side-by-side |
| [`processing.py`](processing.py) | Core video processing functions (optical flow, background subtraction) |
| [`analysis.py`](analysis.py) | PELT change point detection with caching |
| [`cache.py`](cache.py) | Local artifact caching to avoid recomputing videos |
| [`gemini_client.py`](gemini_client.py) | Google Gemini API integration for activity classification |

## Methods Covered

| Method | Status | Speed | GPU | Quality | Notes |
|--------|--------|-------|-----|---------|-------|
| **Optical Flow (Farneback)** | Works | Medium | No | High | Smooth signal, accurate magnitude |
| **Background Subtraction (MOG2)** | Works | Fast | No | Medium | Fast, needs parameter tuning |
| **PELT Change Point Detection** | Works | Fast | No | N/A | Applied to movement scores |
| GMM/KNN Background Subtraction | Limited | Fast | No | Low | Change points don't align with activities |
| DWT (Wavelet Transform) | Dead End | Medium | No | N/A | Frequency analysis, not event-based |
| SAM 2 (Segment Anything) | Dead End | Very Slow | Yes | N/A | Requires manual prompting per object |
| Cosine Similarity | Dead End | Fast | No | N/A | Curse of dimensionality |
| CLIP Latent Space | Dead End | Slow | Yes | N/A | RAM crash, semantic not temporal |

## Quickstart - Notebook

### First-Time Setup

After cloning or creating this project locally, make an initial commit of the source files so `git status` stays readable:

```bash
git add .gitignore *.py *.ipynb README.md requirements.txt
git commit -m "Initial commit: motion detection playground"
```

Huge local assets such as `timelapse_ibens_full.mp4` and `AIDA taak progress.pptx` are gitignored because they exceed GitHub's 100 MB file limit.

Open the notebook locally or in Google Colab:

```bash
# Local
jupyter notebook motion_detection.ipynb

# Or open in VS Code and run cells
```

The notebook includes:
- Setup instructions that work both locally and in Colab
- Working implementations of optical flow and background subtraction
- PELT change point detection
- Documented dead ends with explanations
- Side-by-side method comparison

## Quickstart - Streamlit App

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

### App Features

- **Video selection**: Choose from available `.mp4` files
- **Method comparison**: Compare two methods side-by-side
- **Speed controls**: Adjust resize factor and frame subsampling for faster processing
- **Parameter tuning**: Configure MOG2 variance threshold, shadow detection, etc.
- **PELT visualization**: Interactive sliders for penalty and minimum segment duration
- **Gemini integration**: Optional AI-powered activity classification (requires API key)
- **Local caching**: Processed videos are cached to avoid recomputation

### Cache Management

The app automatically caches processed videos in a local `./cache/` folder. To clear the cache:
- Use the "Clear Cache" button in the sidebar
- Or manually delete the `cache/` folder

## Dataset

Sample timelapse videos are included:

- `timelapse_ibens.mp4` - Main test video (construction site)
- `timelapse_ibens_full.mp4` - Full duration version (gitignored because it is too large for git; obtain out-of-band)
- `download*.mp4` - Additional test clips

Place your own `.mp4`, `.avi`, or `.mov` files in the repository folder to analyze them.

## Dependencies

See [`requirements.txt`](requirements.txt) for full list. Core dependencies:

- `streamlit` - Web app framework
- `opencv-python` - Computer vision operations
- `numpy` - Numerical computing
- `ruptures` - PELT change point detection
- `plotly` - Interactive charts
- `google-genai` - Gemini API (optional)

For notebook-only exploration, you can skip `streamlit` and `google-genai`.

## How It Works

### 1. Movement Score Calculation

For each frame, we calculate a movement score:
- **Optical Flow**: Sum of motion vector magnitudes
- **Background Subtraction**: Count of foreground pixels

### 2. Change Point Detection

The PELT (Pruned Exact Linear Time) algorithm identifies points where the statistical properties of the movement score signal change significantly, indicating activity transitions.

### 3. Optional: Gemini Classification

If a Gemini API key is provided, the video can be classified by AI with or without the movement score data as additional context.

## References

Papers included in this repository:

- `Performance_comparison_of_optical_flow_and_background_subtraction.pdf` - Academic comparison of methods
- `s12652-024-04753-7.pdf` - Related research

## Git Hygiene

This repository includes a `.gitignore` that excludes:
- `.venv/` - Virtual environment (thousands of files)
- `__pycache__/` - Python cache
- `cache/` - Generated video cache
- `*.npy` - Numpy array files
- `.ipynb_checkpoints/` - Notebook checkpoints
- `timelapse_ibens_full.mp4` and `AIDA taak progress.pptx` - Oversized local assets

This keeps `git status` clean and focused on actual code changes.

## License

This is a research/exploration project. See individual paper PDFs for their respective licenses.
