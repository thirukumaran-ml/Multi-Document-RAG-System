"""Evaluation runner, on-disk answer cache, and baseline report generator."""

import argparse
import importlib.metadata
import json
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from baseline.prompts import build_prompt as baseline_build_prompt
from baseline.rag_pipeline import RAGPipeline as BaselineRAG
from core.config import Settings, get_settings
from evaluation.benchmark import BENCHMARK_PATH, load_benchmark
from evaluation.metrics import evaluate_question
from generation.llm import extract_text
from generation.prompts import build_prompt as new_build_prompt
from generation.rag_pipeline import RAGPipeline as NewRAG

RESULTS_DIR = Path("evaluation/results")
_TRANSIENT = ("429", "500", "502", "503", "504", "resource_exhausted", "unavailable", "deadline_exceeded", "timeout")


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _invoke_cached_llm(llm, prompt: str, max_attempts: int = 3) -> tuple[str, int | None, int | None, str]:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = llm.invoke(prompt)
            usage = getattr(resp, "usage_metadata", None) or {}
            in_tok = usage.get("input_tokens")
            out_tok = usage.get("output_tokens")
            return extract_text(resp.content), in_tok, out_tok, ""
        except Exception as exc:
            last_exc = exc
            if not any(m in str(exc).lower() for m in _TRANSIENT) or attempt == max_attempts:
                break
            time.sleep(2 ** (attempt - 1))
    return "", None, None, str(last_exc)


def _eval_single(config: str, pipe, question: str, top_k: int) -> dict:
    t0 = time.perf_counter()
    q_emb = np.array(pipe.embedding_model.encode([question])).astype("float32")
    k = min(top_k, len(pipe.chunks), pipe.index.ntotal)
    distances, indices = pipe.index.search(q_emb, k)
    t_ret = time.perf_counter()

    chunks_text: list[str] = []
    dists: list[float] = []
    for d, i in zip(distances[0], indices[0]):
        if 0 <= i < len(pipe.chunks):
            c = pipe.chunks[i]
            chunks_text.append(c if isinstance(c, str) else c.text)
            dists.append(round(float(d), 4))

    context = "\n\n".join(chunks_text)
    prompt = baseline_build_prompt(context, question) if config == "baseline" else new_build_prompt(context, question)
    answer, in_tok, out_tok, err = _invoke_cached_llm(pipe.llm, prompt)
    t_gen = time.perf_counter()

    return {
        "answer": answer,
        "retrieved_chunks": chunks_text,
        "distances": dists,
        "retrieval_ms": round((t_ret - t0) * 1000, 2),
        "generation_ms": round((t_gen - t_ret) * 1000, 2),
        "total_ms": round((t_gen - t0) * 1000, 2),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "error": err,
    }


def run_evaluation(config: str, split: str, top_k: int, limit: int | None = None) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    corpus, items = load_benchmark(BENCHMARK_PATH)
    if split != "all":
        items = [i for i in items if i.split == split]
    if limit is not None:
        items = items[:limit]

    pdf_paths = [c.path for c in corpus]
    filenames = [c.filename for c in corpus]

    if config == "baseline":
        pipe = BaselineRAG()
        pipe.process_pdfs(pdf_paths)
    else:
        settings = Settings(vectorstore_dir="vectorstore_eval_new_vector")
        pipe = NewRAG(settings=settings)
        pipe.process_pdfs(pdf_paths, filenames=filenames)

    cache_path = RESULTS_DIR / f"cache_{config}.json"
    cache: dict[str, dict] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    rows: list[dict] = []
    for item in items:
        cached = cache.get(item.id)
        if cached and not cached.get("error"):
            out = cached
        else:
            out = _eval_single(config, pipe, item.question, top_k)
            cache[item.id] = out
            cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")

        gold_snippets = [e.snippet for e in item.gold_evidence]
        m = evaluate_question(item.category, gold_snippets, out["retrieved_chunks"], out["answer"])
        rows.append({
            "id": item.id,
            "category": item.category,
            "split": item.split,
            "question": item.question,
            "reference_answer": item.reference_answer,
            "answer": out["answer"],
            **m,
            "retrieval_ms": out["retrieval_ms"],
            "generation_ms": out["generation_ms"],
            "total_ms": out["total_ms"],
            "input_tokens": out["input_tokens"],
            "output_tokens": out["output_tokens"],
            "error": out["error"],
            "retrieved_chunks_json": json.dumps(out["retrieved_chunks"], ensure_ascii=False),
            "distances_json": json.dumps(out["distances"]),
        })

    csv_path = RESULTS_DIR / f"{config}_{split}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    s = get_settings()
    pkgs = ["langchain", "faiss-cpu", "sentence-transformers", "pypdf", "pydantic"]
    meta = {
        "git_commit": _git_commit(),
        "config": config,
        "split": split,
        "top_k": top_k,
        "llm_model": s.llm_model,
        "embedding_model": s.embedding_model,
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "library_versions": {p: importlib.metadata.version(p) for p in pkgs},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (RESULTS_DIR / f"{config}_{split}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {csv_path}")


def _fmt_metric(series: pd.Series) -> str:
    valid = series.dropna()
    return f"{valid.mean():.3f} (n={len(valid)})" if len(valid) else "N/A (n=0)"


def _fmt_bool(series: pd.Series) -> str:
    valid = series.dropna()
    if not len(valid):
        return "N/A (n=0)"
    rate = valid.astype(bool).mean()
    return f"{rate:.3f} (n={len(valid)})"


def generate_report() -> None:
    base_df = pd.read_csv(RESULTS_DIR / "baseline_dev.csv")
    new_df = pd.read_csv(RESULTS_DIR / "new_vector_dev.csv")

    lines = [
        "# Baseline Evaluation Report (Dev Split)",
        "",
        "## Overall Retrieval Metrics (Items with Gold Evidence Only)",
        "",
        "| Config | Hit@1 | Hit@3 | Hit@5 | Recall@1 | Recall@3 | Recall@5 | MRR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, df in [("baseline", base_df), ("new_vector", new_df)]:
        cols = [_fmt_metric(df[c]) for c in ("hit_1", "hit_3", "hit_5", "recall_1", "recall_3", "recall_5", "mrr")]
        lines.append(f"| `{name}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## Breakdown by Category (Dev Split)",
        "",
        "| Category | Config | Hit@1 | Hit@5 | MRR | Abstention (heuristic) | Clarification (heuristic) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cat in ("single_doc", "multi_doc", "unanswerable", "ambiguous"):
        for name, df in [("baseline", base_df), ("new_vector", new_df)]:
            sub = df[df["category"] == cat]
            lines.append(
                f"| `{cat}` | `{name}` | {_fmt_metric(sub['hit_1'])} | {_fmt_metric(sub['hit_5'])} | "
                f"{_fmt_metric(sub['mrr'])} | {_fmt_bool(sub['abstained'])} | {_fmt_bool(sub['clarification_requested'])} |"
            )

    lines += ["", "## Latency Summary (ms, Dev Split)", "", "| Config | Mean | p50 | p95 | Max | Errors |", "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    for name, df in [("baseline", base_df), ("new_vector", new_df)]:
        lat = df["total_ms"].dropna()
        errs = int((df["error"].fillna("") != "").sum())
        lines.append(
            f"| `{name}` | {lat.mean():.1f} (n={len(lat)}) | {lat.median():.1f} (n={len(lat)}) | "
            f"{lat.quantile(0.95):.1f} (n={len(lat)}) | {lat.max():.1f} (n={len(lat)}) | {errs} (n={len(df)}) |"
        )

    manual_path = RESULTS_DIR / "manual_check.csv"
    lines += ["", "## Manual Check"]
    if manual_path.exists():
        m_df = pd.read_csv(manual_path)
        valid_corr = pd.to_numeric(m_df.get("correctness"), errors="coerce").dropna()
        if len(valid_corr) > 0:
            lines += [
                "",
                f"Completed for {len(valid_corr)}/{len(m_df)} sampled dev questions (0=wrong, 1=partial, 2=correct):",
                "",
                "| Metric | Value |",
                "| :--- | :---: |",
                f"| Mean correctness | {valid_corr.mean():.3f} (n={len(valid_corr)}) |",
            ]
        else:
            lines.append("- Manual check not completed yet.")
    else:
        lines.append("- Manual check not completed yet.")

    lines += [
        "",
        "## How to Read This Report",
        "- **(a) Ceiling effect at k=5:** `Hit@5` (1.000) and `Recall@5` (0.967) are saturated for both configs on this benchmark, so differences at `k=5` are uninformative.",
        "- **(b) Small-sample noise:** Differences of 1 or 2 questions out of `n=15` retrieval-scored dev items are within noise.",
        "- **(c) Exploratory multi-doc slice:** `multi_doc` has only 3 dev items (5 total across dev + test) and is exploratory only.",
        "- **(d) Heuristic behavioral rates:** Abstention (`unanswerable`, `n=4`) and clarification (`ambiguous`, `n=4`) rates are keyword heuristics on very small samples.",
        "- **(e) Split scope:** Only the `dev` split (`n=23`) was evaluated here; the held-out `test` split has not been run.",
        "- **(f) No winner claimed:** No conclusion about which configuration is better should be drawn from this report.",
    ]

    report_path = RESULTS_DIR / "baseline_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report -> {report_path}")

    if not manual_path.exists():
        merged = base_df[["id", "question", "reference_answer", "answer"]].rename(columns={"answer": "baseline_answer"}).merge(
            new_df[["id", "answer"]].rename(columns={"answer": "new_answer"}), on="id"
        )
        sample_ids = random.Random(42).sample(list(merged["id"]), min(10, len(merged)))
        manual = merged[merged["id"].isin(sample_ids)][["question", "reference_answer", "baseline_answer", "new_answer"]].copy()
        manual["correctness"] = ""
        manual.to_csv(manual_path, index=False)
        print(f"Wrote 10-question manual check -> {manual_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation and generate baseline report")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--config", choices=["baseline", "new_vector"], required=True)
    p_run.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p_run.add_argument("--top-k", type=int, default=5)
    p_run.add_argument("--limit", type=int, default=None)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "run":
        run_evaluation(args.config, args.split, args.top_k, args.limit)
    else:
        generate_report()


if __name__ == "__main__":
    main()
