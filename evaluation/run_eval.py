"""Evaluation runner, on-disk answer cache, and baseline / Phase 3 report generator."""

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

from agents.graph import build_agent_graph, run_agent
from baseline.prompts import build_prompt as baseline_build_prompt
from baseline.rag_pipeline import RAGPipeline as BaselineRAG
from core.config import get_settings
from evaluation.benchmark import BENCHMARK_PATH, load_benchmark
from evaluation.metrics import evaluate_question, is_abstention
from generation.llm import extract_text
from generation.prompts import build_prompt as new_build_prompt
from generation.rag_pipeline import RAGPipeline as NewRAG, build_retrieval_strategy
from retrieval.bm25 import build_bm25_index
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import retrieve_relevant_chunks

RESULTS_DIR = Path("evaluation/results")
ALL_CONFIGS = ("baseline", "new_vector", "bm25", "hybrid_rrf", "hybrid_rerank", "agentic", "agentic_v2")
PHASE3_CONFIGS = ("baseline", "new_vector", "bm25", "hybrid_rrf", "hybrid_rerank")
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
            return extract_text(resp.content), usage.get("input_tokens"), usage.get("output_tokens"), ""
        except Exception as exc:
            last_exc = exc
            if not any(m in str(exc).lower() for m in _TRANSIENT) or attempt == max_attempts:
                break
            time.sleep(2 ** (attempt - 1))
    return "", None, None, str(last_exc)


def _retrieve_with_timings(config: str, pipe, bm25_index, reranker, question: str, top_k: int, pool_size: int, rrf_k: int) -> dict:
    dense_ms = bm25_ms = fusion_ms = rerank_ms = 0.0
    t_start = time.perf_counter()

    if config == "baseline":
        t0 = time.perf_counter()
        q_emb = np.array(pipe.embedding_model.encode([question])).astype("float32")
        k = min(top_k, len(pipe.chunks), pipe.index.ntotal)
        distances, indices = pipe.index.search(q_emb, k)
        dense_ms = (time.perf_counter() - t0) * 1000
        chunks_text = [pipe.chunks[i] for i in indices[0] if 0 <= i < len(pipe.chunks)]
        scores = [round(float(d), 4) for d, i in zip(distances[0], indices[0]) if 0 <= i < len(pipe.chunks)]
    elif config == "new_vector":
        t0 = time.perf_counter()
        results = retrieve_relevant_chunks(question, pipe.embedding_model, pipe.index, pipe.chunks, top_k=top_k)
        dense_ms = (time.perf_counter() - t0) * 1000
        chunks_text = [rc.chunk.text for rc in results]
        scores = [round(rc.score, 4) for rc in results]
    elif config == "bm25":
        t0 = time.perf_counter()
        results = bm25_index.search(question, top_n=top_k)
        bm25_ms = (time.perf_counter() - t0) * 1000
        chunks_text = [rc.chunk.text for rc in results]
        scores = [round(rc.score, 4) for rc in results]
    elif config in ("hybrid_rrf", "hybrid_rerank"):
        t0 = time.perf_counter()
        dense_res = retrieve_relevant_chunks(question, pipe.embedding_model, pipe.index, pipe.chunks, top_k=pool_size)
        dense_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        bm25_res = bm25_index.search(question, top_n=pool_size)
        bm25_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        fuse_n = pool_size if config == "hybrid_rerank" else top_k
        fused = reciprocal_rank_fusion([dense_res, bm25_res], k=rrf_k, top_n=fuse_n)
        fusion_ms = (time.perf_counter() - t2) * 1000

        if config == "hybrid_rerank":
            t3 = time.perf_counter()
            results = reranker.rerank(question, fused, top_k=top_k)
            rerank_ms = (time.perf_counter() - t3) * 1000
        else:
            results = fused
        chunks_text = [rc.chunk.text for rc in results]
        scores = [round(rc.score, 4) for rc in results]
    else:
        raise ValueError(f"Unsupported config: {config}")

    retrieval_ms = (time.perf_counter() - t_start) * 1000
    return {
        "retrieved_chunks": chunks_text,
        "distances": scores,
        "dense_ms": round(dense_ms, 2),
        "bm25_ms": round(bm25_ms, 2),
        "fusion_ms": round(fusion_ms, 2),
        "rerank_ms": round(rerank_ms, 2),
        "retrieval_ms": round(retrieval_ms, 2),
    }


def _eval_single(config: str, pipe, bm25_index, reranker, question: str, top_k: int, pool_size: int, rrf_k: int, retrieval_only: bool) -> dict:
    ret = _retrieve_with_timings(config, pipe, bm25_index, reranker, question, top_k, pool_size, rrf_k)
    if retrieval_only:
        return {**ret, "answer": "", "generation_ms": 0.0, "total_ms": ret["retrieval_ms"], "input_tokens": None, "output_tokens": None, "error": ""}

    t_gen0 = time.perf_counter()
    context = "\n\n".join(ret["retrieved_chunks"])
    prompt = baseline_build_prompt(context, question) if config == "baseline" else new_build_prompt(context, question)
    answer, in_tok, out_tok, err = _invoke_cached_llm(pipe.llm, prompt)
    gen_ms = (time.perf_counter() - t_gen0) * 1000
    return {**ret, "answer": answer, "generation_ms": round(gen_ms, 2), "total_ms": round(ret["retrieval_ms"] + gen_ms, 2), "input_tokens": in_tok, "output_tokens": out_tok, "error": err}


def run_evaluation(config: str, split: str, top_k: int, limit: int | None = None, retrieval_only: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    corpus, items = load_benchmark(BENCHMARK_PATH)
    if split != "all":
        items = [i for i in items if i.split == split]
    if limit is not None:
        items = items[:limit]

    s = get_settings()
    if split == "test":
        if s.guardrails_enabled or s.query_log_enabled:
            raise ValueError("Disable guardrails and query logging for held-out evaluation.")
        if limit is not None or top_k != 5 or s.top_k != 5:
            raise ValueError("Use the complete test split and fixed top_k=5.")
        if (config, retrieval_only) not in {("baseline", False), ("new_vector", False), ("agentic_v2", False), ("hybrid_rerank", True)}:
            raise ValueError("Unsupported held-out configuration.")
        if Path(s.vectorstore_dir).resolve() != Path("vectorstore/heldout_v8").resolve():
            raise ValueError("Set VECTORSTORE_DIR=vectorstore/heldout_v8 for the frozen test corpus.")
        if (s.retrieval_pool_size, s.rrf_k, s.agent_retrieval_mode, s.agent_max_attempts) != (20, 60, "hybrid_rerank", 2):
            raise ValueError("Held-out retrieval/agent settings do not match the pre-declared values.")
    pool_size, rrf_k, reranker_model = s.retrieval_pool_size, s.rrf_k, s.reranker_model
    pdf_paths = [c.path for c in corpus]
    filenames = [c.filename for c in corpus]
    bm25_index = reranker = agent_graph = None

    if config == "baseline":
        pipe = BaselineRAG()
        pipe.process_pdfs(pdf_paths)
    else:
        pipe = NewRAG(settings=s)
        if Path(s.faiss_index_path).exists() and Path(s.chunks_path).exists():
            pipe.load_vectorstore()
        else:
            pipe.process_pdfs(pdf_paths, filenames=filenames)
        if config in ("bm25", "hybrid_rrf", "hybrid_rerank") or (config in ("agentic", "agentic_v2") and s.agent_retrieval_mode in ("bm25", "hybrid", "hybrid_rerank")):
            bm25_index = build_bm25_index(pipe.chunks)
        if config == "hybrid_rerank" or (config in ("agentic", "agentic_v2") and s.agent_retrieval_mode == "hybrid_rerank"):
            reranker = CrossEncoderReranker(reranker_model)
            reranker._get_model()  # warm up once before timing queries
        if config in ("agentic", "agentic_v2"):
            retrieve_fn = build_retrieval_strategy(
                mode=s.agent_retrieval_mode,
                embedding_model=pipe.embedding_model,
                index=pipe.index,
                chunks=pipe.chunks,
                settings=s,
                bm25_index=bm25_index,
                reranker=reranker,
            )
            agent_version = "v2" if config == "agentic_v2" else "v1"
            agent_graph = build_agent_graph(llm=pipe.llm, retrieve_fn=retrieve_fn, settings=s, agent_version=agent_version)

    # Test caches are separate from legacy dev caches, including retrieval-only runs.
    cache_suffix = ("_test_retrieval" if retrieval_only else "_test") if split == "test" else ""
    cache_path = RESULTS_DIR / f"cache_{config}{cache_suffix}.json"
    use_cache = not retrieval_only or split == "test"
    cache: dict[str, dict] = json.loads(cache_path.read_text(encoding="utf-8")) if use_cache and cache_path.exists() else {}

    rows: list[dict] = []
    for item in items:
        cached = cache.get(item.id) if use_cache else None
        if cached and not cached.get("error") and (split != "test" or retrieval_only or str(cached.get("answer") or "").strip()):
            out = cached
        elif config in ("agentic", "agentic_v2"):
            try:
                resp = run_agent(item.question, thread_id=f"eval_{item.id}", graph=agent_graph)
                out = {
                    "answer": resp.answer,
                    "retrieved_chunks": [rc.chunk.text for rc in resp.sources],
                    "distances": [round(rc.score, 4) for rc in resp.sources],
                    "dense_ms": 0.0, "bm25_ms": 0.0, "fusion_ms": 0.0, "rerank_ms": 0.0,
                    "retrieval_ms": 0.0, "generation_ms": 0.0, "total_ms": resp.latency_ms or 0.0,
                    "input_tokens": None, "output_tokens": None, "error": "",
                    "attempts": resp.attempts, "llm_calls": resp.llm_calls,
                    "agent_abstained": resp.abstained, "standalone_query": resp.standalone_query,
                    "trace": resp.trace,
                }
            except Exception as exc:
                out = {
                    "answer": "", "retrieved_chunks": [], "distances": [],
                    "dense_ms": 0.0, "bm25_ms": 0.0, "fusion_ms": 0.0, "rerank_ms": 0.0,
                    "retrieval_ms": 0.0, "generation_ms": 0.0, "total_ms": 0.0,
                    "input_tokens": None, "output_tokens": None, "error": str(exc),
                    "attempts": None, "llm_calls": None, "agent_abstained": None,
                    "standalone_query": None, "trace": [],
                }
            cache[item.id] = out
            cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            out = _eval_single(config, pipe, bm25_index, reranker, item.question, top_k, pool_size, rrf_k, retrieval_only)
            if use_cache:
                cache[item.id] = out
                cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")

        gold_snippets = [e.snippet for e in item.gold_evidence]
        m = evaluate_question(item.category, gold_snippets, out["retrieved_chunks"], out["answer"])
        if retrieval_only:
            m["abstained"] = None
            m["clarification_requested"] = None
        rows.append({
            "id": item.id, "category": item.category, "split": item.split,
            "question": item.question, "reference_answer": item.reference_answer, "answer": out["answer"],
            **m,
            "agent_abstained": out.get("agent_abstained"),
            "attempts": out.get("attempts"),
            "llm_calls": out.get("llm_calls"),
            "standalone_query": out.get("standalone_query"),
            "trace_json": json.dumps(out.get("trace", []), ensure_ascii=False) if config in ("agentic", "agentic_v2") else "",
            "dense_ms": out.get("dense_ms", 0.0), "bm25_ms": out.get("bm25_ms", 0.0),
            "fusion_ms": out.get("fusion_ms", 0.0), "rerank_ms": out.get("rerank_ms", 0.0),
            "retrieval_ms": out["retrieval_ms"], "generation_ms": out["generation_ms"], "total_ms": out["total_ms"],
            "input_tokens": out["input_tokens"], "output_tokens": out["output_tokens"], "error": out["error"],
            "retrieved_chunks_json": json.dumps(out["retrieved_chunks"], ensure_ascii=False),
            "distances_json": json.dumps(out["distances"]),
        })

    suffix = "_retrieval" if retrieval_only else ""
    csv_path = RESULTS_DIR / f"{config}_{split}{suffix}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    pkgs = ["langchain", "faiss-cpu", "sentence-transformers", "pypdf", "pydantic", "rank-bm25"]
    meta = {
        "git_commit": _git_commit(), "config": config, "split": split, "retrieval_only": retrieval_only,
        "top_k": top_k, "retrieval_mode": config, "retrieval_pool_size": pool_size, "rrf_k": rrf_k,
        "reranker_model": reranker_model if config == "hybrid_rerank" else None,
        "llm_model": s.llm_model, "embedding_model": s.embedding_model,
        "chunk_size": s.chunk_size, "chunk_overlap": s.chunk_overlap,
        "library_versions": {p: importlib.metadata.version(p) for p in pkgs},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (RESULTS_DIR / f"{config}_{split}{suffix}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {csv_path}")


def _fmt_metric(series: pd.Series) -> str:
    valid = series.dropna()
    return f"{valid.mean():.3f} (n={len(valid)})" if len(valid) else "N/A (n=0)"


def _fmt_bool(series: pd.Series) -> str:
    valid = series.dropna()
    return f"{valid.astype(bool).mean():.3f} (n={len(valid)})" if len(valid) else "N/A (n=0)"


def _load_ablation_df(config: str) -> pd.DataFrame | None:
    ret_path = RESULTS_DIR / f"{config}_dev_retrieval.csv"
    full_path = RESULTS_DIR / f"{config}_dev.csv"
    if ret_path.exists():
        return pd.read_csv(ret_path)
    if full_path.exists():
        return pd.read_csv(full_path)
    return None


def generate_report() -> None:
    base_df = pd.read_csv(RESULTS_DIR / "baseline_dev.csv")
    new_df = pd.read_csv(RESULTS_DIR / "new_vector_dev.csv")

    lines = [
        "# Baseline Evaluation Report (Dev Split)", "",
        "## Overall Retrieval Metrics (Items with Gold Evidence Only)", "",
        "| Config | Hit@1 | Hit@3 | Hit@5 | Recall@1 | Recall@3 | Recall@5 | MRR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, df in [("baseline", base_df), ("new_vector", new_df)]:
        cols = [_fmt_metric(df[c]) for c in ("hit_1", "hit_3", "hit_5", "recall_1", "recall_3", "recall_5", "mrr")]
        lines.append(f"| `{name}` | " + " | ".join(cols) + " |")

    lines += ["", "## Breakdown by Category (Dev Split)", "", "| Category | Config | Hit@1 | Hit@5 | MRR | Abstention (heuristic) | Clarification (heuristic) |", "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"]
    for cat in ("single_doc", "multi_doc", "unanswerable", "ambiguous"):
        for name, df in [("baseline", base_df), ("new_vector", new_df)]:
            sub = df[df["category"] == cat]
            lines.append(f"| `{cat}` | `{name}` | {_fmt_metric(sub['hit_1'])} | {_fmt_metric(sub['hit_5'])} | {_fmt_metric(sub['mrr'])} | {_fmt_bool(sub['abstained'])} | {_fmt_bool(sub['clarification_requested'])} |")

    lines += ["", "## Latency Summary (ms, Dev Split)", "", "| Config | Mean | p50 | p95 | Max | Errors |", "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    for name, df in [("baseline", base_df), ("new_vector", new_df)]:
        lat = df["total_ms"].dropna()
        errs = int((df["error"].fillna("") != "").sum())
        lines.append(f"| `{name}` | {lat.mean():.1f} (n={len(lat)}) | {lat.median():.1f} (n={len(lat)}) | {lat.quantile(0.95):.1f} (n={len(lat)}) | {lat.max():.1f} (n={len(lat)}) | {errs} (n={len(df)}) |")

    ablation_dfs = [(cfg, _load_ablation_df(cfg)) for cfg in PHASE3_CONFIGS]
    ablation_dfs = [(cfg, df) for cfg, df in ablation_dfs if df is not None]
    if len(ablation_dfs) > 2:
        lines += ["", "## Phase 3 Retrieval Ablation (Dev Split)", "", "| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | MRR | Ret Mean (ms) | Ret p50 | Ret p95 | Ret Max |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
        failed_map: dict[str, list[str]] = {}
        for cfg, df in ablation_dfs:
            metrics = [_fmt_metric(df[c]) for c in ("hit_1", "hit_3", "hit_5", "recall_3", "mrr")]
            rl = df["retrieval_ms"].dropna()
            lines.append(f"| `{cfg}` | " + " | ".join(metrics) + f" | {rl.mean():.1f} (n={len(rl)}) | {rl.median():.1f} | {rl.quantile(0.95):.1f} | {rl.max():.1f} |")
            failed_map[cfg] = list(df[df["hit_1"] == 0.0]["id"])
        lines += ["", "### Notes for Error Analysis (Failed Hit@1 IDs)"]
        for cfg, ids in failed_map.items():
            lines.append(f"- `{cfg}`: {', '.join(ids) if ids else 'none'}")
            print(f"Failed Hit@1 ({cfg}): {', '.join(ids) if ids else 'none'}")

    agentic_path = RESULTS_DIR / "agentic_dev.csv"
    ag_df = pd.read_csv(agentic_path) if agentic_path.exists() else None
    agentic_v2_path = RESULTS_DIR / "agentic_v2_dev.csv"
    ag2_df = pd.read_csv(agentic_v2_path) if agentic_v2_path.exists() else None

    abs_configs: list[tuple[str, pd.DataFrame]] = [("baseline", base_df), ("new_vector", new_df)]
    if ag_df is not None:
        abs_configs.append(("agentic", ag_df))
    if ag2_df is not None:
        abs_configs.append(("agentic_v2", ag2_df))

    lines += [
        "", "## Abstention & False-Abstention Summary (Dev Split)", "",
        "*Heuristic abstention (`is_abstention` keyword match) and the agent's own `abstained` flag are separate measures.*", "",
        "| Config | Abstention on Unanswerable (heuristic) | Abstention on Unanswerable (agent flag) | False Abstention on Answerable (heuristic) | False Abstention on Answerable (agent flag) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cfg_name, df in abs_configs:
        unans = df[df["category"] == "unanswerable"]
        ans = df[df["category"].isin(["single_doc", "multi_doc"])]
        uh = _fmt_bool(unans["answer"].fillna("").apply(is_abstention))
        ah = _fmt_bool(ans["answer"].fillna("").apply(is_abstention))
        if cfg_name in ("agentic", "agentic_v2") and "agent_abstained" in df.columns:
            ua = _fmt_bool(unans["agent_abstained"])
            aa = _fmt_bool(ans["agent_abstained"])
        else:
            ua = "N/A (n=0)"
            aa = "N/A (n=0)"
        lines.append(f"| `{cfg_name}` | {uh} | {ua} | {ah} | {aa} |")

    if ag_df is not None or ag2_df is not None:
        lines += [
            "", "## Phase 4 / 5 Agentic (Dev Split)", "",
            "*Note: `agentic_v2` changes (key-term rewrite prompt, keeping first-attempt sources on abstain) were dev-informed and are not a clean held-out comparison on `dev`.*", "",
            "| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | MRR | Abstain (unans, heuristic) | Abstain (unans, agent) | False Abstain (ans, agent) | Clarify (ambig, heuristic) | Mean Attempts | Mean LLM Calls | Total Mean / p50 / p95 / Max (ms) | Errors |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        agent_rows: list[tuple[str, pd.DataFrame]] = [("new_vector", new_df)]
        if ag_df is not None:
            agent_rows.append(("agentic", ag_df))
        if ag2_df is not None:
            agent_rows.append(("agentic_v2", ag2_df))
        for cfg_name, df in agent_rows:
            rm = [_fmt_metric(df[c]) for c in ("hit_1", "hit_3", "hit_5", "recall_3", "mrr")]
            unans = df[df["category"] == "unanswerable"]
            ans = df[df["category"].isin(["single_doc", "multi_doc"])]
            ambig = df[df["category"] == "ambiguous"]
            ab_h = _fmt_bool(unans["answer"].fillna("").apply(is_abstention))
            ab_a = _fmt_bool(unans["agent_abstained"]) if cfg_name in ("agentic", "agentic_v2") and "agent_abstained" in df.columns else "N/A (n=0)"
            fa_a = _fmt_bool(ans["agent_abstained"]) if cfg_name in ("agentic", "agentic_v2") and "agent_abstained" in df.columns else "N/A (n=0)"
            cl_h = _fmt_bool(ambig["clarification_requested"])
            att = f"{df['attempts'].dropna().mean():.2f}" if "attempts" in df.columns and len(df["attempts"].dropna()) else "0.00"
            calls = f"{df['llm_calls'].dropna().mean():.2f}" if "llm_calls" in df.columns and len(df["llm_calls"].dropna()) else "1.00"
            lat = df["total_ms"].dropna()
            errs = int((df["error"].fillna("") != "").sum())
            lat_s = f"{lat.mean():.1f} / {lat.median():.1f} / {lat.quantile(0.95):.1f} / {lat.max():.1f} (n={len(lat)})"
            lines.append(f"| `{cfg_name}` | " + " | ".join(rm) + f" | {ab_h} | {ab_a} | {fa_a} | {cl_h} | {att} | {calls} | {lat_s} | {errs} (n={len(df)}) |")

        manual_ag_path = RESULTS_DIR / "manual_check_agentic.csv"
        if not manual_ag_path.exists():
            sample_ids = random.Random(42).sample(list(base_df["id"]), min(10, len(base_df)))
            manual_ag = ag_df[ag_df["id"].isin(sample_ids)][["question", "reference_answer", "answer"]].rename(columns={"answer": "agentic_answer"}).copy()
            manual_ag["correctness"] = ""
            manual_ag.to_csv(manual_ag_path, index=False)
            print(f"Wrote 10-question agentic manual check -> {manual_ag_path}")

    ragas_configs = ("baseline", "new_vector", "agentic_v2")
    ragas_found = [(c, RESULTS_DIR / f"ragas_{c}.csv") for c in ragas_configs if (RESULTS_DIR / f"ragas_{c}.csv").exists()]
    if ragas_found:
        lines += [
            "", "## Phase 5 RAGAS (dev, answerable questions)", "",
            "*Excludes `unanswerable` and `ambiguous` items. Scored with `ResponseRelevancy(strictness=1)` due to Gemini's single-candidate constraint.*", "",
            "| Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | NaN/Failed | Abstained |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        ragas_dfs: dict[str, pd.DataFrame] = {}
        sensitivity_rows = []
        ragas_metrics = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

        for cfg_name, rpath in ragas_found:
            rdf = pd.read_csv(rpath, dtype={"id": str})
            source = dict(abs_configs).get(cfg_name)

            if source is None:
                raise ValueError(f"Missing saved dev answers for {cfg_name}")

            source = source[source["category"].isin(["single_doc", "multi_doc"])].copy()
            source["id"] = source["id"].astype("string")

            if (source["id"].isna().any() or source["id"].duplicated().any()
                    or rdf["id"].isna().any() or rdf["id"].duplicated().any()):
                raise ValueError(f"Missing or duplicate question IDs for {cfg_name}")

            if not source["split"].eq("dev").all():
                raise ValueError(f"Unexpected split for {cfg_name}")

            if not set(rdf["id"]).issubset(set(source["id"])):
                raise ValueError(f"RAGAS IDs do not match saved answerable dev IDs for {cfg_name}")

            heuristic = source["answer"].fillna("").apply(is_abstention)
            agent = source.get("agent_abstained", pd.Series(False, index=source.index))
            agent = agent.map(lambda value: str(value).strip().lower() in {"true", "1", "1.0"})

            flagged_ids = set(source.loc[heuristic | agent, "id"])
            abstained = rdf["id"].isin(flagged_ids)

            ragas_dfs[cfg_name] = rdf
            scores = rdf.reindex(columns=ragas_metrics).apply(pd.to_numeric, errors="coerce")
            scores = scores.replace([np.inf, -np.inf], np.nan)

            mcols = [_fmt_metric(scores[mc]) for mc in ragas_metrics]
            nan_cells = int(scores.isna().sum().sum())
            errs = int((rdf["error"].fillna("") != "").sum()) if "error" in rdf.columns else 0
            abst = int(abstained.sum())

            lines.append(f"| `{cfg_name}` | " + " | ".join(mcols) + f" | {errs} err / {nan_cells} NaN (n={len(rdf)}) | {abst} (n={len(rdf)}) |")

            kept = scores.loc[~abstained]
            kept_cols = [_fmt_metric(kept[mc]) for mc in ragas_metrics]

            sensitivity_rows.append(f"| `{cfg_name}` | " + " | ".join(kept_cols) + f" | {len(kept)}/{len(rdf)} |")

        lines += [
            "", "*Abstained = saved agent flag OR existing keyword heuristic, matched by question ID. NaN counts missing/non-finite metric cells, not rows.*",
            "", "### RAGAS Sensitivity Analysis (Excluding Flagged Abstentions)", "",
            "The original table includes all scored answerable questions. This secondary analysis excludes flagged refusals; the heuristic can misclassify answers and subsets can differ by configuration.", "",
            "| Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Rows retained |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            *sensitivity_rows,
        ]

        noise_path = RESULTS_DIR / "ragas_noise_check.csv"
        if noise_path.exists():
            ndf = pd.read_csv(noise_path)
            diffs: list[str] = []
            for mc in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
                pair_diffs: list[float] = []
                for _, nrow in ndf.iterrows():
                    odf = ragas_dfs.get(str(nrow["config"]))
                    if odf is None:
                        continue
                    omatch = odf[odf["id"].astype(str) == str(nrow["id"])]
                    if omatch.empty:
                        continue
                    v1 = pd.to_numeric(omatch.iloc[0].get(mc), errors="coerce")
                    v2 = pd.to_numeric(nrow.get(mc), errors="coerce")
                    if pd.notna(v1) and pd.notna(v2):
                        pair_diffs.append(abs(float(v1) - float(v2)))
                if pair_diffs:
                    diffs.append(f"{mc}: {sum(pair_diffs)/len(pair_diffs):.3f} (n={len(pair_diffs)})")
            if diffs:
                lines += ["", "**Judge noise check (mean absolute difference on re-scored sample):** " + "; ".join(diffs)]

        manual_path_check = RESULTS_DIR / "manual_check.csv"
        if manual_path_check.exists():
            mc_df = pd.read_csv(manual_path_check)
            mc_df["correctness_num"] = pd.to_numeric(mc_df.get("correctness"), errors="coerce")
            filled = mc_df[mc_df["correctness_num"].notna()]
            if not filled.empty:
                q_to_id = dict(zip(base_df["question"].astype(str), base_df["id"].astype(str)))
                lines += [
                    "", "### Manual Check vs RAGAS (Side-by-Side, No Statistics)", "",
                    "| Question ID | Manual Correctness | Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall |",
                    "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
                ]
                for _, mrow in filled.iterrows():
                    qid = str(mrow["id"]) if "id" in filled.columns and pd.notna(mrow.get("id")) else q_to_id.get(str(mrow["question"]), "?")
                    corr = int(mrow["correctness_num"]) if float(mrow["correctness_num"]).is_integer() else mrow["correctness_num"]
                    for cfg_name, rdf in ragas_dfs.items():
                        rmatch = rdf[rdf["id"].astype(str) == qid]
                        if rmatch.empty:
                            continue
                        rr = rmatch.iloc[0]
                        scores = [
                            f"{float(rr[mc]):.3f}" if mc in rr and pd.notna(pd.to_numeric(rr[mc], errors="coerce")) else "NaN"
                            for mc in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
                        ]
                        lines.append(f"| `{qid}` | {corr} | `{cfg_name}` | " + " | ".join(scores) + " |")

    manual_path = RESULTS_DIR / "manual_check.csv"
    lines += ["", "## Manual Check"]
    if manual_path.exists():
        m_df = pd.read_csv(manual_path)
        valid_corr = pd.to_numeric(m_df.get("correctness"), errors="coerce").dropna()
        if len(valid_corr) > 0:
            lines += ["", f"Completed for {len(valid_corr)}/{len(m_df)} sampled dev questions (0=wrong, 1=partial, 2=correct):", "", "| Metric | Value |", "| :--- | :---: |", f"| Mean correctness | {valid_corr.mean():.3f} (n={len(valid_corr)}) |"]
        else:
            lines.append("- Manual check not completed yet.")
    else:
        lines.append("- Manual check not completed yet.")

    lines += [
        "", "## How to Read This Report",
        "- **(a) Ceiling effect at k=5:** `Hit@5` is saturated on this benchmark; judge differences on `Hit@1`, `MRR`, and `Recall@3` rather than `Hit@5`.",
        "- **(b) Small-sample noise:** With `n=15` evidence-scored dev items, differences of 1 or 2 questions are within noise.",
        "- **(c) Exploratory multi-doc slice:** `multi_doc` has only 3 dev items (5 total across dev + test) and is exploratory only.",
        "- **(d) Heuristic behavioral rates:** Abstention (`unanswerable`, `n=4`) and clarification (`ambiguous`, `n=4`) rates are keyword heuristics on very small samples.",
        "- **(e) Fixed settings & split scope:** Retrieval settings (`pool_size=20`, `rrf_k=60`, `top_k=5`) were fixed in advance without tuning on dev. Only the `dev` split (`n=23`) was evaluated here; the held-out `test` split has not been run.",
        "- **(f) No winner claimed:** Results are dev-only (`n` is small); no conclusion about which configuration is better should be drawn from dev alone.",
        "- **(g) Abstention trade-off:** Abstention on `unanswerable` questions is only meaningful together with false abstention on answerable ones (`single_doc` + `multi_doc`).",
        "- **(h) RAGAS judge caveats:** LLM-judge scores are noisy; target `n = 15` per config (check actual `n` in table); the judge is the same model family as the generator (`gemini-2.5-flash` judging `gemini-2.5-flash`, self-preference risk). Dev split only; held-out test split not run; no conclusion about a best config.",
        "- **(i) RAGAS sensitivity caveat:** Refusals are not ordinary answers. Score means can reflect different refusal rates; the exclusion analysis is descriptive, not a paired comparison. Near-perfect faithfulness may reflect judge leniency or easy questions.",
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
    parser = argparse.ArgumentParser(description="Run RAG evaluation and generate reports")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--config", choices=ALL_CONFIGS, required=True)
    p_run.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p_run.add_argument("--top-k", type=int, default=5)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--retrieval-only", action="store_true")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "run":
        run_evaluation(args.config, args.split, args.top_k, args.limit, args.retrieval_only)
    else:
        generate_report()


if __name__ == "__main__":
    main()
