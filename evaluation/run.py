"""Evaluate retrieval with synthetic documents in a disposable local index."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from services.embeddings import LocalEmbeddings
from services.rag_service import CUTOFF, GenerationError, context_for, generate
from services.vector_store import Library

ROOT = Path(__file__).resolve().parents[1]


def matches(case, passage):
    return (passage["filename"] == case.get("source")
            and (not case.get("page") or passage.get("page") == case["page"])
            and case["evidence"].lower() in passage["text"].lower())


def query(library, doc_ids, case, k, cutoff):
    scope = [doc_ids[name] for name in case.get("scope", [])]
    started = perf_counter()
    passages = library.search(case["question"], k, scope, cutoff)
    return passages, (perf_counter() - started) * 1000


def evaluate(library, doc_ids, cases, k, cutoff):
    runs = defaultdict(list)
    for case in cases:
        passages, latency = query(library, doc_ids, case, k, cutoff)
        rank = next((i for i, passage in enumerate(passages, 1) if matches(case, passage)), 0)
        sources = []
        for passage in passages:
            location = f"p{passage['page']}" if "page" in passage else f"L{passage['line_start']}"
            sources.append(f"{passage['filename']}:{location}#{passage['chunk']}={passage['similarity']:.3f}")
        print(f"  {case['id']:16} {latency:6.1f} ms  {', '.join(sources) or 'no matches'}")
        runs[case["split"]].append((case, rank, not passages, latency))
    for split, rows in runs.items():
        ranks = [rank for case, rank, _, _ in rows if case["accepted"]]
        misses = [empty for case, _, empty, _ in rows if not case["accepted"]]
        print(f"  {split}: hit@{k} {sum(bool(rank) for rank in ranks)}/{len(ranks)}; "
              f"MRR {mean(1/rank if rank else 0 for rank in ranks):.3f}; "
              f"unanswerable/no matches {sum(misses)}/{len(misses)}; "
              f"mean retrieval {mean(latency for _, _, _, latency in rows):.1f} ms")


def compare(library, doc_ids, cases):
    from dotenv import load_dotenv
    import os

    load_dotenv(ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if os.getenv("AI_ENABLED", "").lower() != "true" or not key:
        print("Live comparison NOT RUN. Configure GEMINI_API_KEY and AI_ENABLED=true locally.")
        return

    chosen = {"hours", "projector", "check-in", "related-miss"}
    for case in cases:
        if case["id"] not in chosen:
            continue
        passages, _ = query(library, doc_ids, case, 4, CUTOFF)
        print(f"\n{case['id']} | expected: {case['accepted'] or 'insufficient evidence'}")
        for mode in ("normal", "rag"):
            sources = context_for(passages) if mode == "rag" else []
            if mode == "rag" and not sources:
                print("rag: no matches; no Gemini call")
                continue
            try:
                result = generate(key, mode, case["question"], sources)
            except GenerationError as error:
                print(f"{mode}: {error}")
                continue
            print(f"{mode}: {json.dumps(result, ensure_ascii=False)}")
            for source in sources:
                if source["label"] in result["citations"]:
                    print(f"  {source['label']} {source['filename']}#{source['chunk']}: {source['text']}")
    print("\nManually score correctness, evidence support, and whether refusal was appropriate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="Also send up to 8 synthetic requests to your configured Gemini project.")
    options = parser.parse_args()
    cases = json.loads((ROOT / "evaluation" / "cases.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="moonfern-eval-") as directory:
        with Library(directory, LocalEmbeddings()) as library:
            doc_ids = {
                file.name: library.add(file.name, file.read_bytes())["id"]
                for file in sorted((ROOT / "samples").glob("moonfern-*"))
            }
            for name, k, cutoff in (("Baseline", 1, -1.0), ("Configured", 4, CUTOFF)):
                print(f"{name}: K={k}, cosine cutoff={cutoff}")
                evaluate(library, doc_ids, cases, k, cutoff)
            if options.live:
                compare(library, doc_ids, cases)


if __name__ == "__main__":
    main()
