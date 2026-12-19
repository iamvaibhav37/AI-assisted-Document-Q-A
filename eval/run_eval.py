import json
import argparse
import httpx

"""
Minimal eval harness for the RAG API.

Dataset format (JSONL), one per line:
{"id":"...", "document_id":"<uploaded-doc-id>", "question":"...", "gold_answer":"...", "answerable": true}

Run:
  python eval/run_eval.py --api http://localhost:8000 --dataset eval/datasets/qasper_150.jsonl --out eval/report.json

This reports basic answer presence/abstention behavior and confidence buckets.
For QASPER/SQuAD, prepare a small mapped subset with document_id pointing to ingested docs.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="eval/report.json")
    args = ap.parse_args()

    rows = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    results = []
    buckets = {"0-0.25": [0, 0], "0.25-0.5": [0, 0], "0.5-0.75": [0, 0], "0.75-1.0": [0, 0]}
    abstain_correct = 0
    abstain_total = 0

    with httpx.Client(timeout=120.0) as client:
        for row in rows:
            payload = {"document_id": row["document_id"], "question": row["question"]}
            r = client.post(f"{args.api}/api/query", json=payload)
            r.raise_for_status()
            data = r.json()
            conf = float(data.get("confidence", 0.0))
            ans = data.get("answer", "")
            not_found = ans.strip().lower() == "not found in the document."
            answerable = bool(row.get("answerable", True))

            if not answerable:
                abstain_total += 1
                if not_found:
                    abstain_correct += 1

            # confidence bucket
            b = "0-0.25" if conf <= 0.25 else "0.25-0.5" if conf <= 0.5 else "0.5-0.75" if conf <= 0.75 else "0.75-1.0"
            buckets[b][1] += 1
            # naive "correctness" proxy for calibration: answered when answerable, abstained when not
            correctish = (not not_found) if answerable else not_found
            if correctish:
                buckets[b][0] += 1

            results.append({
                "id": row.get("id"),
                "answerable": answerable,
                "confidence": conf,
                "not_found": not_found,
                "citations": len(data.get("citations", [])),
                "answer": ans[:300],
            })

    report = {
        "total": len(results),
        "abstain_accuracy": (abstain_correct / abstain_total) if abstain_total else None,
        "confidence_buckets": {k: {"correctish": v[0], "total": v[1], "accuracy": (v[0] / v[1]) if v[1] else None} for k, v in buckets.items()},
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
