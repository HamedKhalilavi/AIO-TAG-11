"""Score the running demo on labelled photos, preserving per-photo results."""

import argparse
import csv
import json
import mimetypes
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

import pandas as pd


LABELS = ["properly_displayed", "inside_out", "back_side", "poorly_positioned"]


def load_manifest(manifest, images, per_class):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if per_class:
        rows = (pd.DataFrame(rows).groupby("label")
                .sample(n=per_class, random_state=295).to_dict("records"))
    for row in rows:
        if row["label"] not in LABELS:
            raise ValueError(f"Unknown condition in {manifest}: {row['label']}")
        if not (images / row["filepath"]).is_file():
            raise FileNotFoundError(images / row["filepath"])
    return rows


def inspect(opener, base_url, path):
    content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
    boundary = uuid4().hex
    header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="photo"\r\n'
              f"Content-Type: {content_type}\r\n\r\n")
    body = header.encode("ascii") + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("ascii")
    request = Request(f"{base_url}/predict", data=body, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    })
    with opener.open(request, timeout=160) as response:
        return json.load(response)


def summarize(results):
    confusion = {actual: {predicted: 0 for predicted in LABELS} for actual in LABELS}
    for row in results:
        confusion[row["expected"]][row["predicted"]] += 1
    per_class = {}
    for label in LABELS:
        correct = confusion[label][label]
        actual = sum(confusion[label].values())
        predicted = sum(row[label] for row in confusion.values())
        per_class[label] = {
            "support": actual, "correct": correct,
            "recall": correct / actual if actual else None,
            "f1": (2 * correct / (actual + predicted)) if actual else None,
        }
    return {
        "count": len(results),
        "correct": sum(row["correct"] for row in per_class.values()),
        "accuracy": sum(row["correct"] for row in per_class.values()) / len(results) if results else None,
        "inside_out_false_flags": sum(row["predicted"] == "inside_out" and row["expected"] != "inside_out" for row in results),
        "inside_out_controls": sum(row["expected"] != "inside_out" for row in results),
        "four_scores_returned": sum(len(row["scores"]) == 4 for row in results),
        "review_flags": sum(bool(row["review_reasons"]) for row in results),
        "per_class": per_class, "confusion": confusion,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--images", type=Path, action="append", required=True,
                        help="Base directory for the matching --manifest; repeat in the same order.")
    parser.add_argument("--sample-last-per-class", type=int, default=0,
                        help="Sample this many rows per class from only the last manifest using seed 295.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.manifest) != len(args.images):
        parser.error("Provide one --images directory per --manifest.")
    data = []
    for index, (manifest, images) in enumerate(zip(args.manifest, args.images, strict=True)):
        per_class = args.sample_last_per_class if index == len(args.manifest) - 1 else 0
        data.extend((manifest, images, row) for row in load_manifest(manifest, images, per_class))

    opener = build_opener(ProxyHandler({}))
    base_url = f"http://127.0.0.1:{args.port}"
    with opener.open(f"{base_url}/health", timeout=10) as response:
        if set(json.load(response)["classes"]) != set(LABELS):
            raise SystemExit("Start the four-condition demo before evaluating.")
    results = []
    for index, (manifest, images, row) in enumerate(data, 1):
        result = inspect(opener, base_url, images / row["filepath"])
        results.append({
            "manifest": manifest.as_posix(), "file": row["filepath"], "group": row["group"],
            "source": row.get("source_url", ""), "expected": row["label"],
            "predicted": result["predicted_condition"], "scores": result["category_probabilities"],
            "orientation": result.get("orientation_evidence"), "review_reasons": result["review_reasons"],
        })
        if index % 20 == 0 or index == len(data):
            print(f"Inspected {index}/{len(data)} photos", flush=True)
    summary = summarize(results)
    payload = {"summary": summary, "sample_last_per_class": args.sample_last_per_class, "photos": results}
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
