from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import requests


def _load_jsonl(path: Path) -> List[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        items.append(json.loads(line))
    return items


def precision_at_k(retrieved_docs: List[str], relevant_docs: List[str], k: int) -> float:
    rel = set([d.lower() for d in relevant_docs])
    hits = 0
    for d in retrieved_docs[:k]:
        if d.lower() in rel:
            hits += 1
    return hits / float(k)


_CIT_RE = re.compile(r"\[(S\d+)\]")


def citation_coverage(answer_markdown: str) -> float:
    # Split into statements similar to backend validator
    text = (answer_markdown or "").strip()
    if not text:
        return 0.0
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    parts = re.split(r"\n+|(?<=[.!?])\s+", text)
    statements = [p.strip() for p in parts if p and p.strip()]
    if not statements:
        return 0.0
    with_cit = sum(1 for s in statements if _CIT_RE.search(s))
    return with_cit / max(1, len(statements))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="http://localhost:8000")
    ap.add_argument("--eval-file", required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    eval_path = Path(args.eval_file)
    items = _load_jsonl(eval_path)

    p_at_k_vals: List[float] = []
    cov_vals: List[float] = []

    for it in items:
        q = it["question"]
        relevant = it.get("relevant_doc_names", [])

        # retrieval-only
        r = requests.post(
            args.backend.rstrip("/") + "/retrieve",
            json={"question": q, "top_k": args.k, "hybrid_search": True},
            timeout=120,
        )
        r.raise_for_status()
        data = r.json()
        retrieved_docs = [c["doc_name"] for c in data.get("chunks", [])]
        p_at_k_vals.append(precision_at_k(retrieved_docs, relevant, args.k))

        # full answer for citation coverage
        r2 = requests.post(
            args.backend.rstrip("/") + "/query",
            json={"question": q, "top_k": args.k, "hybrid_search": True},
            timeout=180,
        )
        r2.raise_for_status()
        ans = r2.json()
        cov_vals.append(citation_coverage(ans.get("answer_markdown", "")))

        print(f"\nQ: {q}")
        print(f"  precision@{args.k}: {p_at_k_vals[-1]:.3f}")
        print(f"  citation_coverage: {cov_vals[-1]:.3f}")
        print(f"  refused: {ans.get('refused')} best_score={ans.get('retrieval_best_score'):.3f}")

    print("\n=== SUMMARY ===")
    print(f"precision@{args.k}: {mean(p_at_k_vals):.3f}")
    print(f"citation_coverage: {mean(cov_vals):.3f}")


if __name__ == "__main__":
    main()
    