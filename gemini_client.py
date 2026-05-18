import json
import time
import logging

from google import genai
from google.genai import types

# Configure logging for debugging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def configure_gemini(api_key):
    """Create a Gemini API client with the provided key."""
    return genai.Client(api_key=api_key)


def _file_state_name(file_obj):
    """Return a normalized Gemini file state name across SDK enum/string shapes."""
    state = getattr(file_obj, "state", None)
    return getattr(state, "name", str(state or "")).upper()


def classify_activity(api_key, video_path, movement_scores=None, timeout_seconds=300):
    """
    Classifies activities in a video using Gemini vision capabilities.

    Args:
        api_key: Google Gemini API key.
        video_path: Path to the video file to analyze.
        movement_scores: Optional list of movement intensity scores to enhance classification.
        timeout_seconds: Maximum time to wait for video processing (default 5 minutes).

    Returns:
        Dictionary with classification results or error information.
    """
    if not api_key:
        return {"error": "API Key not provided. Please enter your Gemini API key in the sidebar."}

    client = None
    try:
        client = configure_gemini(api_key)

        # Upload video with retry logic
        max_upload_retries = 3
        video_file = None

        for attempt in range(max_upload_retries):
            try:
                logger.info(f"Uploading video (attempt {attempt + 1}/{max_upload_retries})...")
                video_file = client.files.upload(file=video_path)
                break
            except Exception as e:
                if attempt == max_upload_retries - 1:
                    return {"error": f"Failed to upload video after {max_upload_retries} attempts: {str(e)}"}
                time.sleep(1)

        if video_file is None:
            return {"error": "Video upload failed"}

        # Wait for video processing with timeout
        start_time = time.time()
        check_interval = 2

        while _file_state_name(video_file) == "PROCESSING":
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                return {"error": f"Video processing timed out after {timeout_seconds} seconds"}

            time.sleep(check_interval)
            try:
                video_file = client.files.get(name=video_file.name)
            except Exception as e:
                return {"error": f"Error checking video status: {str(e)}"}

        if _file_state_name(video_file) == "FAILED":
            return {"error": "Video processing failed on Gemini's servers"}

        # Build a clear, consistent prompt
        base_prompt = """Analyze this construction site timelapse video and identify distinct activities.

For each activity, provide:
- start_time: start time in seconds
- end_time: end time in seconds
- description: brief description of what's happening (e.g., "crane lowering hook", "workers moving materials", "concrete pouring")

Output as a JSON object with an "activities" array. Example:
{
  "activities": [
    {"start_time": 0, "end_time": 15, "description": "Site preparation"},
    {"start_time": 15, "end_time": 45, "description": "Crane operation"}
  ]
}"""

        if movement_scores and len(movement_scores) > 0:
            # Provide movement statistics instead of raw values
            scores_array = list(movement_scores)
            scores_summary = {
                "count": len(scores_array),
                "mean": sum(scores_array) / len(scores_array),
                "min": min(scores_array),
                "max": max(scores_array),
                "high_activity_frames": sum(1 for s in scores_array if s > sum(scores_array) / len(scores_array))
            }

            # Sample every Nth frame for the actual list (limit to ~50 samples)
            sample_step = max(1, len(scores_array) // 50)
            sampled_scores = scores_array[::sample_step]

            prompt = f"""{base_prompt}

Movement Analysis Data:
- Number of frames analyzed: {scores_summary['count']}
- Average movement score: {scores_summary['mean']:.2f}
- Movement range: {scores_summary['min']:.2f} to {scores_summary['max']:.2f}
- High-activity frames: {scores_summary['high_activity_frames']} ({100*scores_summary['high_activity_frames']/scores_summary['count']:.1f}%)

Sampled movement scores (every {sample_step}th frame): [{', '.join([f'{s:.2f}' for s in sampled_scores])}]

Use this movement data to help identify periods of high and low activity when segmenting the video into distinct tasks."""
        else:
            prompt = base_prompt

        # Generate content with retry
        max_gen_retries = 2
        for attempt in range(max_gen_retries):
            try:
                logger.info(f"Generating classification (attempt {attempt + 1}/{max_gen_retries})...")
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[prompt, video_file],
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )

                # Parse and validate JSON response
                try:
                    response_text = response.text or ""
                    result = json.loads(response_text)
                    # Ensure expected structure
                    if "activities" not in result:
                        result = {"activities": result if isinstance(result, list) else [result]}
                    return result
                except json.JSONDecodeError as e:
                    if attempt == max_gen_retries - 1:
                        return {
                            "error": f"Could not parse Gemini response as JSON: {str(e)}",
                            "raw_response": response_text
                        }
                    time.sleep(1)

            except Exception as e:
                if attempt == max_gen_retries - 1:
                    return {"error": f"Error generating content: {str(e)}"}
                time.sleep(1)

        return {"error": "Unexpected error in classification"}

    except Exception as e:
        logger.exception("Unexpected error in classify_activity")
        return {"error": f"Unexpected error: {str(e)}"}
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def cleanup_gemini_files(api_key=None):
    """Clean up uploaded files from Gemini (call when done to free quota)."""
    client = None
    try:
        client = genai.Client(api_key=api_key) if api_key else genai.Client()
        for file in client.files.list():
            try:
                client.files.delete(name=file.name)
            except Exception:
                pass
    except Exception:
        pass
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
