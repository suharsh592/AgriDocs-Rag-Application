"""
Evaluation harness — LLM-as-judge scoring of AgriDocs answers.

Run from the project root:
    python evals/run_evals.py [--api-url http://localhost:8000]

What it does:
  1. Loads question/expected pairs from golden.json.
  2. For each pair, calls POST /ask on the running API.
  3. Sends the question + expected + actual answer to Gemini Flash (as judge).
  4. Prints per-question scores and an overall average.

Scoring dimensions (1–5 each):
  - relevance:  Does the answer address the question?
  - grounding:  Is the answer factually consistent with the expected answer?

Why LLM-as-judge?
  Human annotation is expensive and slow. Research (e.g. RAGAS, MT-Bench) shows
  that GPT-4 class models correlate highly with human raters for RAG evaluation.
  We use Gemini Flash here to keep everything in one ecosystem.

Usage notes:
  - The API must be running and PDFs must be ingested before running evals.
  - The expected answers in golden.json are *reference* answers, not ground truth
    scraped from the PDFs, so some variance is expected.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Load .env so that GEMINI_API_KEY is available for the LLM judge
load_dotenv()

# Adjust Python path so `app` package is importable from evals/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.llm import judge_answer  # noqa: E402 — must come after sys.path fix

GOLDEN_PATH = Path(__file__).parent / "golden.json"


async def run_evals(api_url: str) -> None:
    golden: list[dict] = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    total = len(golden)
    print(f"AgriDocs Eval Harness — {total} questions → {api_url}/ask\n")
    print("=" * 70)

    relevance_scores: list[float] = []
    grounding_scores: list[float] = []
    failed = 0

    async with httpx.AsyncClient(timeout=90.0) as client:
        for i, item in enumerate(golden, 1):
            question = item["question"]
            expected = item["expected"]

            # ── Call /ask ──────────────────────────────────────────────────────
            try:
                resp = await client.post(
                    f"{api_url}/ask",
                    json={"question": question},
                )
                resp.raise_for_status()
            except Exception as exc:
                print(f"[{i:02d}/{total}] SKIP — /ask error: {exc}")
                failed += 1
                continue

            data = resp.json()
            actual_answer = data.get("answer", "")
            latency_ms    = data.get("latency_ms", 0)
            cached        = data.get("cached", False)

            # ── LLM judge ─────────────────────────────────────────────────────
            try:
                scores = await judge_answer(question, expected, actual_answer)
            except Exception as exc:
                print(f"[{i:02d}/{total}] SKIP — judge error: {exc}")
                failed += 1
                continue

            rel = float(scores.get("relevance", 0))
            grd = float(scores.get("grounding", 0))
            reasoning = scores.get("reasoning", "")
            relevance_scores.append(rel)
            grounding_scores.append(grd)

            print(f"[{i:02d}/{total}] {question[:65]}")
            print(f"         Actual   : {actual_answer[:90].replace(chr(10),' ')}…")
            print(f"         Relevance: {rel:.0f}/5  Grounding: {grd:.0f}/5  {'(cached)' if cached else f'({latency_ms:.0f}ms)'}")
            print(f"         Judge    : {reasoning}")
            print()

    # ── Summary ────────────────────────────────────────────────────────────────
    scored = len(relevance_scores)
    print("=" * 70)
    if scored == 0:
        print("No questions scored — is the API running with PDFs ingested?")
        return

    avg_rel = sum(relevance_scores) / scored
    avg_grd = sum(grounding_scores) / scored
    overall  = (avg_rel + avg_grd) / 2

    print(f"Questions scored  : {scored}/{total}  (skipped {failed})")
    print(f"Avg Relevance     : {avg_rel:.2f} / 5")
    print(f"Avg Grounding     : {avg_grd:.2f} / 5")
    print(f"Overall Score     : {overall:.2f} / 5")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AgriDocs evaluations")
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Base URL of the running AgriDocs API",
    )
    args = parser.parse_args()
    asyncio.run(run_evals(args.api_url))
