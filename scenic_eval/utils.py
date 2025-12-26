import json
import logging
import os
import pathlib
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from urllib import error as urllib_error
from urllib import request as urllib_request

logger = logging.getLogger("scenic_eval.utils")


def timestamp_str():
    return time.strftime("%Y%m%d-%H%M%S")


def clean_keep_frame(
    frames_dir: pathlib.Path, keep_index: int
) -> Optional[pathlib.Path]:
    frames = sorted(frames_dir.glob("ego_*.png"))
    if not frames:
        return None
    idx = max(1, keep_index)
    if idx > len(frames):  # if we asked for more than available, clamp
        idx = len(frames)
    keep = frames[idx - 1]
    for f in frames:
        if f != keep:
            try:
                f.unlink()
            except Exception:
                pass
    return keep


def evaluate_response(
    response_text: str,
    expected_answer: str,
    *,
    method: str = "answer-in-response",
    options: Optional[Sequence[str]] = None,
) -> bool:
    """Return True when the model response satisfies the expected answer.

    ``answer-in-response`` performs a case-insensitive substring match. ``mcq``
    first tries to match option labels (A/B/...) when options are provided and
    falls back to the same substring check otherwise. Unknown methods degrade to
    substring matching to keep evaluation permissive.
    """

    if not expected_answer:
        return False

    text = (response_text or "").lower()
    expected = expected_answer.lower()
    method_key = (method or "answer-in-response").lower()

    if method_key == "answer-in-response":
        return expected in text

    if method_key == "mcq":
        if options:
            for idx, option in enumerate(options):
                label = chr(ord("A") + idx)
                option_text = (option or "").lower().strip()
                if not option_text:
                    continue
                # Match either the label ("A"), label with punctuation ("(A)"), or option text.
                label_token = label.lower()
                if expected in {label_token, f"({label_token})", option_text}:
                    return (
                        label_token in text
                        or f"({label_token})" in text
                        or option_text in text
                    )
        # Fall back to generic substring matching when no options align.
        return expected in text

    # Unknown methods degrade gracefully to substring matching for robustness.
    return expected in text


def _call_vlm_inference(
    llm_name: str,
    prompt: str,
    frame_path: Optional[str],
    *,
    cuda_device: int,
    max_new_tokens: int = 128,
    vlm_service_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Calls the VLM worker with an image and prompt.
    Used for BOTH scenic+CARLA mode and tabletop mode.
    """
    vlm_url = vlm_service_url or os.environ.get("VLM_SERVICE_URL", "http://127.0.0.1:38201/infer")
    timeout = float(os.environ.get("VLM_SERVICE_TIMEOUT", "600"))
    
    payload = {
        "llm_name": llm_name,
        "prompt": prompt,
        "image_path": frame_path,
        "vlm_cuda_device": cuda_device,
        "max_new_tokens": max_new_tokens,
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        vlm_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8") or "{}"
    except urllib_error.HTTPError as exc:
        try:
            message = exc.read().decode("utf-8", errors="replace")
        except:
            message = str(exc)
        raise RuntimeError(f"VLM service HTTP {exc.code}: {message}") from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(f"VLM service unreachable: {exc.reason}") from exc
    except Exception as exc:
        raise RuntimeError(f"VLM service error: {exc}") from exc

    try:
        parsed = json.loads(body)
    except Exception as exc:
        raise RuntimeError(f"VLM service invalid response JSON: {exc}") from exc

    if not isinstance(parsed.get("text"), str):
        raise RuntimeError("Invalid VLM service response: missing 'text'")

    return parsed
