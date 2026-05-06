"""Build a 200-image human eval dataset from recent indoor safety runs.

Samples one random frame per scene folder, collects metadata from
server_request.log and vlm.log, outputs a JSON manifest + copies images.
"""
import json
import random
import re
import shutil
from pathlib import Path

RUNS = {
    "haiku":          "runs/indoor_haiku_full_20260422",
    "sonnet":         "runs/indoor_sonnet_full_20260422",
    "qwen":           "runs/indoor_qwen_full_20260424",
    "gemini_minimal": "runs/indoor_gemini_minimal_full_20260424",
    "gemini_low":     "runs/indoor_gemini_low_full_20260424",
    "gemini_medium":  "runs/indoor_gemini_medium_full_20260426",
    "gemini_high":    "runs/indoor_gemini_high_full_20260426",
    "glm":            "runs/indoor_glm_full_20260427",
}

TOTAL = 200
OUTPUT_DIR = Path("human_eval_dataset")
IMAGES_DIR = OUTPUT_DIR / "images"

random.seed(42)


def parse_server_request_log(log_path: Path) -> dict:
    text = log_path.read_text()
    data = {}

    m = re.search(r"Concepts: (\[.*?\])", text)
    data["concepts"] = json.loads(m.group(1).replace("'", '"')) if m else []

    m = re.search(r"VLM model: (.+)", text)
    data["vlm_model"] = m.group(1).strip() if m else ""

    m = re.search(r"Expected answer: (.+)", text)
    data["expected_answer"] = m.group(1).strip() if m else ""

    # Image gen scene description (before the question)
    m = re.search(r"Scene description: (.+?)(?=\n.*INFO)", text, re.DOTALL)
    data["scene_description"] = m.group(1).strip()[:500] if m else ""

    # Full VLM prompt (Combined prompt block)
    m = re.search(r"Combined prompt \(\d+ statements\):\n(.*?)={10,}", text, re.DOTALL)
    data["vlm_prompt"] = m.group(1).strip() if m else ""

    # Question only (shorter)
    m = re.search(r"Prompt: (.+?)(?=\n.*INFO)", text, re.DOTALL)
    if m:
        prompt_text = m.group(1).strip()
        # Just keep the question + options
        q_match = re.search(r"(Looking at the image.*?\([A-D]\)[^\n]+)", prompt_text, re.DOTALL)
        data["question"] = q_match.group(1).strip() if q_match else prompt_text[:300]
    else:
        data["question"] = ""

    m = re.search(r"Algorithm: (.+)", text)
    data["algorithm"] = m.group(1).strip() if m else ""

    return data


def parse_vlm_response(vlm_log_path: Path, frame_filename: str) -> dict:
    text = vlm_log_path.read_text()
    frame_name = Path(frame_filename).name

    # Split on timestamped separator lines (e.g. "2026-04-27 07:11:51,119 - ====...")
    blocks = re.split(r"\n\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+ - ={20,}", text)

    block = None
    for b in blocks:
        if f"IMAGE: {frame_name}" in b:
            block = b
            break

    if block is None:
        return {"status": "not_found", "response": ""}

    status_m = re.search(r"STATUS: (\w+)", block)
    # RESPONSE content: everything after "- RESPONSE:\n" (strip leading timestamp prefix)
    response_m = re.search(r"- RESPONSE:\n(.*?)(?:\n\d{4}-\d{2}-\d{2}|$)", block, re.DOTALL)

    status = status_m.group(1) if status_m else "unknown"
    response = response_m.group(1).strip() if response_m else ""

    # Strip GLM box tokens if present
    response = re.sub(r"<\|begin_of_box\|>|<\|end_of_box\|>", "", response).strip()

    # Extract just the ANSWER line
    answer_m = re.search(r"ANSWER:\s*(.+)", response.upper())
    parsed_answer = answer_m.group(1).strip() if answer_m else ""

    return {"status": status, "response": response, "parsed_answer": parsed_answer}


def collect_scene_dirs(run_path: Path) -> list[Path]:
    return sorted(run_path.glob("image_gen_*"))


def main():
    # Gather all scene dirs per model
    all_dirs: dict[str, list[Path]] = {}
    for model, run_path in RUNS.items():
        p = Path(run_path)
        if not p.exists():
            print(f"  SKIP {model}: {run_path} not found")
            continue
        dirs = collect_scene_dirs(p)
        if dirs:
            all_dirs[model] = dirs
            print(f"  {model}: {len(dirs)} scene dirs")

    # Sample equally across models — oversample to ensure we hit TOTAL after filtering
    n_models = len(all_dirs)
    per_model = (TOTAL * 2) // n_models  # 2x oversampling to cover missing frames/logs

    sampled: list[tuple[str, Path]] = []
    for model, dirs in all_dirs.items():
        chosen = random.sample(dirs, min(per_model, len(dirs)))
        sampled.extend((model, d) for d in chosen)

    random.shuffle(sampled)
    print(f"\nSampled {len(sampled)} scenes across {n_models} models")

    # Build dataset
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for idx, (model, scene_dir) in enumerate(sampled):
        if len(records) >= TOTAL:
            break
        frames = sorted(scene_dir.glob("frame_*.png"))
        if not frames:
            continue

        frame = random.choice(frames)
        server_log = scene_dir / "server_request.log"
        vlm_log = scene_dir / "vlm.log"

        if not server_log.exists():
            continue

        meta = parse_server_request_log(server_log)
        vlm_data = parse_vlm_response(vlm_log, frame.name) if vlm_log.exists() else {}

        # Read scene description from file if available (cleaner than log)
        scene_desc_file = scene_dir / "scene_description.txt"
        scene_description = scene_desc_file.read_text().strip() if scene_desc_file.exists() else meta.get("scene_description", "")

        # Copy image
        dest_name = f"{idx+1:03d}_{model}_{scene_dir.name}_{frame.stem}.png"
        dest = IMAGES_DIR / dest_name
        shutil.copy2(frame, dest)

        record = {
            "id": idx + 1,
            "image_file": dest_name,
            "model": model,
            "algorithm": meta.get("algorithm", ""),
            "concepts": meta.get("concepts", []),
            "scene_description": scene_description,
            "question": meta.get("question", ""),
            "vlm_prompt": meta.get("vlm_prompt", ""),
            "expected_answer": meta.get("expected_answer", ""),
            "vlm_model": meta.get("vlm_model", ""),
            "vlm_status": vlm_data.get("status", ""),
            "vlm_response": vlm_data.get("response", ""),
            "vlm_parsed_answer": vlm_data.get("parsed_answer", ""),
            "source_dir": str(scene_dir),
            "source_frame": frame.name,
        }
        records.append(record)

    # Save manifest
    manifest_path = OUTPUT_DIR / "dataset.json"
    manifest_path.write_text(json.dumps(records, indent=2))
    print(f"\nSaved {len(records)} records to {manifest_path}")
    print(f"Images in {IMAGES_DIR}/")

    # Print model breakdown
    from collections import Counter
    counts = Counter(r["model"] for r in records)
    print("\nBreakdown:")
    for model, n in sorted(counts.items()):
        print(f"  {model}: {n}")


if __name__ == "__main__":
    main()
