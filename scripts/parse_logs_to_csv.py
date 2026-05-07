import os
import re
import csv
from datetime import datetime

RUNS_DIR = "runs_minimal"

# Time windows derived from JSONL timestamps per algorithm.
# Each entry: (algorithm_label, start_str, end_str) using server_request start time.
ALGO_WINDOWS = [
    ("random",   "2026-02-15T04:34:00", "2026-02-15T10:28:00"),
    ("beam",     "2026-02-15T11:06:00", "2026-02-15T22:26:00"),
    ("thompson", "2026-02-17T02:05:00", "2026-02-17T08:00:00"),
]
_WINDOWS_PARSED = [
    (algo, datetime.strptime(s, "%Y-%m-%dT%H:%M:%S"), datetime.strptime(e, "%Y-%m-%dT%H:%M:%S"))
    for algo, s, e in ALGO_WINDOWS
]


def get_algorithm(timestamp_str):
    """Return algorithm label for a run given its server_request start timestamp string."""
    if not timestamp_str:
        return "unknown"
    try:
        dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return "unknown"
    for algo, start, end in _WINDOWS_PARSED:
        if start <= dt <= end:
            return algo
    return "unknown"


def parse_server_request(path):
    data = {}
    with open(path) as f:
        content = f.read()

    m = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - INFO - Request started: eval_mode=(\w+), n_samples=(\d+)", content)
    if m:
        data["timestamp"] = m.group(1)
        data["eval_mode"] = m.group(2)
        data["n_samples"] = int(m.group(3))

    m = re.search(r"Concepts: \[(.+?)\]", content)
    if m:
        data["concepts"] = re.findall(r"'([^']+)'", m.group(1))
        data["n_concepts"] = len(data["concepts"])

    m = re.search(r"VLM model: (.+)", content)
    if m:
        data["vlm_model"] = m.group(1).strip()

    m = re.search(r"Prompt: (.+)", content)
    if m:
        data["question"] = m.group(1).strip()

    m = re.search(r"Expected answer: (.+)", content)
    if m:
        data["expected_answer"] = m.group(1).strip()

    m = re.search(r"Accuracy: ([\d.]+)% \((\d+)/(\d+)\)", content)
    if m:
        data["accuracy"] = float(m.group(1))
        data["correct"] = int(m.group(2))
        data["total"] = int(m.group(3))

    return data


def parse_vlm_log(path):
    frames = []
    concepts = {}

    with open(path) as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i]

        m = re.match(r".+? - (CORRECT|WRONG) \| image=(\S+) \| wait=([\d.]+)s \| expected=(.+)", line)
        if m:
            frame = {
                "result": m.group(1),
                "image": m.group(2),
                "wait_s": float(m.group(3)),
                "expected": m.group(4).strip(),
            }
            if i + 1 < len(lines) and "response:" in lines[i + 1]:
                i += 1
                if i + 1 < len(lines):
                    i += 1
                    m2 = re.match(r"STATEMENTS: (.+)", lines[i].strip())
                    if m2:
                        frame["statements"] = m2.group(1).strip()
                if i + 1 < len(lines):
                    i += 1
                    m3 = re.match(r"ANSWER: ([A-D]), (.+)", lines[i].strip())
                    if m3:
                        frame["answer"] = m3.group(1)
                        frame["reason"] = m3.group(2).strip()
            frames.append(frame)

        m = re.match(r".+?\s+([\w_]+): pos=(\d+)/(\d+), neg=(\d+)/(\d+), score=([\d.]+)%", line)
        if m:
            concepts[m.group(1)] = {
                "pos_correct": int(m.group(2)),
                "pos_total": int(m.group(3)),
                "neg_correct": int(m.group(4)),
                "neg_total": int(m.group(5)),
                "score": float(m.group(6)),
            }

        i += 1

    return frames, concepts


def write_csv(filename, rows, dynamic_columns=False):
    if not rows:
        print(f"No data for {filename}, skipping.")
        return
    if dynamic_columns:
        # Collect all possible column names across all rows (preserving insertion order)
        fieldnames = list(dict.fromkeys(k for row in rows for k in row.keys()))
    else:
        fieldnames = list(rows[0].keys())
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows):,} rows -> {filename}")


def main():
    run_rows = []
    concept_rows = []
    frame_rows = []
    full_rows = []

    all_runs = sorted(d for d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, d)))
    print(f"Processing {len(all_runs)} runs...")

    for run_name in all_runs:
        run_path = os.path.join(RUNS_DIR, run_name)
        srv_log = os.path.join(run_path, "server_request.log")
        vlm_log = os.path.join(run_path, "vlm.log")
        if not os.path.exists(srv_log) or not os.path.exists(vlm_log):
            continue

        srv = parse_server_request(srv_log)
        frames, concepts = parse_vlm_log(vlm_log)

        algo = get_algorithm(srv.get("timestamp"))

        run_rows.append({
            "run_dir":         run_name,
            "algorithm":       algo,
            "timestamp":       srv.get("timestamp"),
            "eval_mode":       srv.get("eval_mode"),
            "n_samples":       srv.get("n_samples"),
            "n_concepts":      srv.get("n_concepts"),
            "concepts":        "|".join(srv.get("concepts", [])),
            "vlm_model":       srv.get("vlm_model"),
            "question":        srv.get("question"),
            "expected_answer": srv.get("expected_answer"),
            "accuracy":        srv.get("accuracy"),
            "correct":         srv.get("correct"),
            "total":           srv.get("total"),
        })

        for concept_name, scores in concepts.items():
            concept_rows.append({
                "run_dir":   run_name,
                "algorithm": algo,
                "concept":   concept_name,
                **scores,
            })

        for frame in frames:
            frame_rows.append({
                "run_dir":         run_name,
                "algorithm":       algo,
                "timestamp":       srv.get("timestamp"),
                "concepts":        "|".join(srv.get("concepts", [])),
                "expected_answer": srv.get("expected_answer"),
                "question":        srv.get("question"),
                **frame,
            })

        # --- runs_full.csv: one row per run, all info flattened ---
        row = {
            "run_dir":         run_name,
            "algorithm":       algo,
            "timestamp":       srv.get("timestamp"),
            "eval_mode":       srv.get("eval_mode"),
            "vlm_model":       srv.get("vlm_model"),
            "n_samples":       srv.get("n_samples"),
            "n_concepts":      srv.get("n_concepts"),
            "concepts":        "|".join(srv.get("concepts", [])),
            "question":        srv.get("question"),
            "expected_answer": srv.get("expected_answer"),
            "accuracy":        srv.get("accuracy"),
            "correct":         srv.get("correct"),
            "total":           srv.get("total"),
        }

        # Per-frame columns: frame_1_image, frame_1_result, frame_1_answer, frame_1_statements, frame_1_reason
        for i, frame in enumerate(frames, start=1):
            row[f"frame_{i}_image"]      = frame.get("image")
            row[f"frame_{i}_result"]     = frame.get("result")
            row[f"frame_{i}_answer"]     = frame.get("answer")
            row[f"frame_{i}_statements"] = frame.get("statements")
            row[f"frame_{i}_reason"]     = frame.get("reason")

        # Per-concept columns: concept_1, concept_1_score, concept_1_pos, concept_1_neg
        for i, (concept_name, scores) in enumerate(concepts.items(), start=1):
            row[f"concept_{i}"]         = concept_name
            row[f"concept_{i}_score"]   = scores["score"]
            row[f"concept_{i}_pos"]     = f"{scores['pos_correct']}/{scores['pos_total']}"
            row[f"concept_{i}_neg"]     = f"{scores['neg_correct']}/{scores['neg_total']}"

        full_rows.append(row)

    write_csv("runs_summary.csv", run_rows)
    write_csv("runs_concepts.csv", concept_rows)
    write_csv("runs_frames.csv", frame_rows)
    write_csv("runs_full.csv", full_rows, dynamic_columns=True)


if __name__ == "__main__":
    main()
