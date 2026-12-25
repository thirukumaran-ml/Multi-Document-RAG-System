"""Self-contained RAGAS evaluation CLI (runs in evalenv; pure helpers testable in testenv)."""

import argparse
import json
import os
import random
import subprocess
from pathlib import Path

import pandas as pd

BENCHMARK_PATH = Path("evaluation/benchmark.json")
RESULTS_DIR = Path("evaluation/results")
DEFAULT_CONFIGS = ("baseline", "new_vector", "agentic_v2")
ANSWERABLE_CATEGORIES = ("single_doc", "multi_doc")
METRIC_COLS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
EST_CALLS_PER_SAMPLE = 6
JUDGE_TIMEOUT_S = 180


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def estimate_llm_calls(num_samples: int, calls_per_sample: int = EST_CALLS_PER_SAMPLE) -> int:
    """Rough estimate of judge LLM calls for RAGAS scoring."""
    return max(0, num_samples) * calls_per_sample


def build_samples(config: str, results_dir: Path = RESULTS_DIR, benchmark_path: Path = BENCHMARK_PATH, split: str = "dev") -> list[dict]:
    """Build RAGAS-ready samples from the requested split of saved answers."""
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    bench = json.loads(benchmark_path.read_text(encoding="utf-8"))
    bench_map = {
        i["id"]: i
        for i in bench.get("items", [])
        if i.get("split") == split and i.get("category") in ANSWERABLE_CATEGORIES
    }
    csv_path = results_dir / f"{config}_{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Saved {split} results not found: '{csv_path}'.")

    df = pd.read_csv(csv_path)
    if split == "test":
        expected = {str(i["id"]) for i in bench.get("items", []) if i.get("split") == split}
        if df["id"].isna().any() or df["id"].duplicated().any() or set(df["id"].astype(str)) != expected:
            raise ValueError(f"{csv_path}: missing, duplicate or unexpected IDs")
        if not df["split"].eq(split).all() or df["error"].fillna("").ne("").any():
            raise ValueError(f"{csv_path}: incorrect split or failed generation; resume generation first")
        if df.loc[df["id"].astype(str).isin(bench_map), "answer"].fillna("").str.strip().eq("").any():
            raise ValueError(f"{csv_path}: missing answerable response")
    samples: list[dict] = []
    for _, row in df.iterrows():
        qid = str(row["id"])
        item = bench_map.get(qid)
        if item is None:
            continue
        raw_ctx = row.get("retrieved_chunks_json", "[]")
        try:
            contexts = json.loads(raw_ctx) if isinstance(raw_ctx, str) else []
        except Exception:
            contexts = []
        ag_flag = row.get("agent_abstained")
        h_flag = row.get("abstained")
        abstained = bool(ag_flag) if pd.notna(ag_flag) else bool(h_flag) if pd.notna(h_flag) else False
        samples.append({
            "config": config,
            "id": qid,
            "user_input": item["question"],
            "response": "" if pd.isna(row.get("answer")) else str(row.get("answer")),
            "retrieved_contexts": [str(c) for c in contexts],
            "reference": item["reference_answer"],
            "abstained": abstained,
        })
    return samples


def load_completed_ids(csv_path: Path, require_all: bool = False) -> set[str]:
    """Return completed IDs; held-out rows require all four valid scores."""
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    if df.empty or "id" not in df.columns:
        return set()
    ok = df
    if "error" in df.columns:
        ok = ok[ok["error"].isna() | (ok["error"] == "")]
    cols = [c for c in METRIC_COLS if c in ok.columns]
    if require_all:
        if len(cols) != len(METRIC_COLS):
            return set()
        values = ok[cols].apply(pd.to_numeric, errors="coerce")
        ok = ok[(values.ge(0) & values.le(1)).all(axis=1)]
    elif cols:
        ok = ok[ok[cols].notna().any(axis=1)]  # legacy dev behavior
    return {str(qid) for qid in ok["id"].dropna()}


def filter_pending_samples(samples: list[dict], completed_ids: set[str]) -> list[dict]:
    """Exclude samples whose question ID is already completed."""
    return [s for s in samples if s["id"] not in completed_ids]


def append_results(csv_path: Path, rows: list[dict]) -> None:
    """Incrementally append batch result rows to a RAGAS CSV."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing = existing[~existing["id"].astype(str).isin(new_df["id"].astype(str))]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(csv_path, index=False)


def aggregate_ragas_csv(csv_path: Path) -> dict[str, dict[str, float | int]]:
    """Compute mean and valid count n for each RAGAS metric, plus error/abstained counts."""
    df = pd.read_csv(csv_path)
    out: dict[str, dict[str, float | int]] = {}
    for col in METRIC_COLS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            out[col] = {"mean": float(vals.mean()) if len(vals) else float("nan"), "n": int(len(vals))}
        else:
            out[col] = {"mean": float("nan"), "n": 0}
    errs = int((df["error"].notna() & (df["error"] != "")).sum()) if "error" in df.columns else 0
    abstained = int(df["abstained"].fillna(False).astype(bool).sum()) if "abstained" in df.columns else 0
    out["_meta"] = {"rows": int(len(df)), "errors": errs, "abstained": abstained}
    return out


def _score_batch_with_ragas(batch: list[dict], judge_model: str, api_key: str, emb_model_name: str) -> tuple[list[dict], bool]:
    """Lazily import ragas and score a single batch. Returns (rows, quota_exhausted)."""
    import ragas
    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import BaseRagasEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
    from ragas.run_config import RunConfig
    from sentence_transformers import SentenceTransformer

    class _LocalSTEmbeddings(BaseRagasEmbeddings):
        def __init__(self, name: str):
            super().__init__()
            self._model = SentenceTransformer(name)

        def embed_documents(self, texts):
            return self._model.encode(list(texts)).tolist()

        def embed_query(self, text):
            return self._model.encode([text])[0].tolist()

        async def aembed_documents(self, texts):
            return self.embed_documents(texts)

        async def aembed_query(self, text):
            return self.embed_query(text)

    if not hasattr(_score_batch_with_ragas, "_emb"):
        _score_batch_with_ragas._emb = _LocalSTEmbeddings(emb_model_name)
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=judge_model, google_api_key=api_key, temperature=0))
    # Gemini rejects n>1 candidates; strictness=1 uses single-candidate generation.
    metrics = [Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(), LLMContextRecall()]
    commit = _git_commit()
    ragas_ver = ragas.__version__
    rows: list[dict] = []
    quota_hit = False

    for sample in batch:
        ds = EvaluationDataset(samples=[SingleTurnSample(
            user_input=sample["user_input"],
            response=sample["response"],
            retrieved_contexts=sample["retrieved_contexts"],
            reference=sample["reference"],
        )])
        base = {
            "config": sample["config"],
            "id": sample["id"],
            "abstained": sample["abstained"],
            "judge_model": judge_model,
            "ragas_version": ragas_ver,
            "git_commit": commit,
        }
        try:
            res = evaluate(
                dataset=ds,
                metrics=metrics,
                llm=llm,
                embeddings=_score_batch_with_ragas._emb,
                run_config=RunConfig(max_workers=2, timeout=JUDGE_TIMEOUT_S, max_retries=2),
                raise_exceptions=True,
                show_progress=False,
            )
            rec = res.to_pandas().iloc[0].to_dict()
            rows.append({
                **base,
                "faithfulness": rec.get("faithfulness", float("nan")),
                "answer_relevancy": rec.get("answer_relevancy", float("nan")),
                "context_precision": rec.get("llm_context_precision_with_reference", float("nan")),
                "context_recall": rec.get("context_recall", float("nan")),
                "error": "",
            })
        except Exception as exc:
            # str(exc) is empty for some exceptions (e.g. timeouts), so keep the type name.
            msg = f"{type(exc).__name__}: {exc}"
            rows.append({**base, **{col: float("nan") for col in METRIC_COLS}, "error": msg[:300]})
            if "RESOURCE_EXHAUSTED" in msg.upper() or "429" in msg or "QUOTA" in msg.upper():
                quota_hit = True
                break
    return rows, quota_hit


def run_ragas_eval(configs: list[str], batch_size: int = 5, noise_check: bool = False, split: str = "dev") -> None:
    """Run resumable RAGAS evaluation across the specified configs."""
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    if split == "test" and (noise_check or not set(configs).issubset(DEFAULT_CONFIGS)):
        raise ValueError("Held-out RAGAS supports only pre-declared configs and no noise check.")
    if split == "test" and any(os.getenv(k, "").lower() != "false" for k in ("GUARDRAILS_ENABLED", "QUERY_LOG_ENABLED")):
        raise ValueError("Set GUARDRAILS_ENABLED and QUERY_LOG_ENABLED to false.")
    suffix = "_test" if split == "test" else ""
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY", "")
    judge_model = os.getenv("RAGAS_JUDGE_MODEL", "gemini-2.5-flash")
    emb_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set in environment or .env.")

    pending_by_cfg: dict[str, list[dict]] = {}
    total_pending = 0
    for cfg in configs:
        all_samples = build_samples(cfg, split=split) if split == "test" else build_samples(cfg)
        out_csv = RESULTS_DIR / f"ragas_{cfg}{suffix}.csv"
        done = load_completed_ids(out_csv, require_all=True) if split == "test" else load_completed_ids(out_csv)
        pending = filter_pending_samples(all_samples, done)
        pending_by_cfg[cfg] = pending
        total_pending += len(pending)

    print(f"Judge: {judge_model} | Pending samples: {total_pending} | Est. LLM calls: ~{estimate_llm_calls(total_pending)}")
    for cfg, pending in pending_by_cfg.items():
        out_csv = RESULTS_DIR / f"ragas_{cfg}{suffix}.csv"
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            rows, quota_hit = _score_batch_with_ragas(batch, judge_model, api_key, emb_model)
            append_results(out_csv, rows)
            failed = sum(1 for r in rows if r["error"])
            print(f"[{cfg}] processed {min(i + len(rows), len(pending))}/{len(pending)} ({failed} failed) -> {out_csv}")
            if quota_hit:
                print("Quota exhausted (429/RESOURCE_EXHAUSTED). Progress saved; rerun later to resume.")
                return

    if noise_check:
        pool = [s for cfg in configs for s in build_samples(cfg)]
        sample5 = random.Random(42).sample(pool, min(5, len(pool)))
        noise_csv = RESULTS_DIR / "ragas_noise_check.csv"
        rows, quota_hit = _score_batch_with_ragas(sample5, judge_model, api_key, emb_model)
        append_results(noise_csv, rows)
        print(f"Saved noise check ({len(rows)} rows) -> {noise_csv}")
        if quota_hit:
            print("Quota exhausted during noise check.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-contained RAGAS evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--configs", nargs="+", default=list(DEFAULT_CONFIGS))
    p_run.add_argument("--batch-size", type=int, default=5)
    p_run.add_argument("--noise-check", action="store_true")
    p_run.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    run_ragas_eval(args.configs, args.batch_size, args.noise_check, split=args.split)


if __name__ == "__main__":
    main()
