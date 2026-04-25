import logging
import pathlib
import time
from pathlib import Path
from typing import Optional, Sequence

logger = logging.getLogger("scenic_eval.utils")


def extract_question_and_options(full_template: str) -> str:
    """Extract only the question line and (A)/(B) options from a full rule template.

    Drops any leading 'Rule:', 'Observation:', or 'Rule 1:' etc. lines so the
    prompt contains only the question and answer options.
    """
    if not full_template or not full_template.strip():
        return full_template
    lines = full_template.strip().split("\n")
    for i, line in enumerate(lines):
        if "(A)" in line:
            start = max(0, i - 1)  # question line is typically right before (A)
            return "\n".join(lines[start:]).strip()
    return full_template.strip()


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
