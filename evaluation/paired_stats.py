"""Offline paired evaluation of saved dev or test scores; never invokes a model."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

RESULTS = Path("evaluation/results")
BENCHMARK = Path("evaluation/benchmark.json")
SEED = 42
N_BOOT = 10_000
CONTRASTS = (
    ("new_vector", "baseline"),
    ("hybrid_rerank", "new_vector"),
    ("agentic_v2", "new_vector"),
)
RETRIEVAL = {"hit_1": "Hit@1", "mrr": "Reciprocal rank"}
RAGAS = {"faithfulness": "Faithfulness", "context_recall": "Context recall"}


def read_csv(path, required):
    df = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df["id"].str.strip().eq("").any() or df["id"].duplicated().any():
        raise ValueError(f"{path}: blank or duplicate question IDs")
    return df.set_index("id")


def clean_scores(df, metrics, path):
    scores = df[list(metrics)].apply(pd.to_numeric, errors="coerce")
    scores = scores.replace([np.inf, -np.inf], np.nan)
    if ((scores < 0) | (scores > 1)).any().any():
        raise ValueError(f"{path}: score outside [0, 1]")
    if "hit_1" in scores and not scores["hit_1"].dropna().isin([0, 1]).all():
        raise ValueError(f"{path}: nonbinary hit_1")
    scores.loc[df["error"].astype(str).str.strip().ne(""), :] = np.nan
    return scores


def load_split(split="dev"):
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    items = json.loads(BENCHMARK.read_text(encoding="utf-8"))["items"]
    selected = [item for item in items if item["split"] == split]
    ids = {item["id"] for item in selected}
    expected = 23 if split == "dev" else 12
    if len(ids) != expected or len(selected) != len(ids):
        raise ValueError(f"Expected frozen {split} split of {expected} unique IDs, got {len(ids)}")
    categories = {item["id"]: item["category"] for item in selected}
    evidence = {item["id"] for item in selected
                if item["category"] != "unanswerable" and item["gold_evidence"]}
    answerable = {item["id"] for item in selected if item["category"] in ("single_doc", "multi_doc")}
    ret, ragas = {}, {}
    gen_errors = {}
    for config in ("baseline", "new_vector", "hybrid_rerank", "agentic_v2"):
        suffix = "_retrieval" if config == "hybrid_rerank" else ""
        path = RESULTS / f"{config}_{split}{suffix}.csv"
        meta = json.loads(path.with_name(path.stem + "_meta.json").read_text(encoding="utf-8"))
        if (meta.get("config"), meta.get("split"), meta.get("top_k"), meta.get("retrieval_only", False)) != (
            config, split, 5, bool(suffix)
        ):
            raise ValueError(f"{path}: inconsistent evaluation metadata")
        df = read_csv(path, ("id", "category", "split", "error", *RETRIEVAL))
        if set(df.index) != ids or not df["split"].eq(split).all():
            raise ValueError(f"{path}: does not match frozen {split} IDs")
        if not df["category"].eq(df.index.map(categories)).all():
            raise ValueError(f"{path}: category mismatch")
        gen_errors[config] = set(df.index[df["error"].astype(str).str.strip().ne("")])
        ret[config] = clean_scores(df, RETRIEVAL, path).reindex(sorted(evidence))
        print(f"{path.name}: rows={len(df)}, evidence={len(evidence)}, errors={len(gen_errors[config])}")
    judges = set()
    for config in ("baseline", "new_vector", "agentic_v2"):
        ragas_suffix = "_test" if split == "test" else ""
        path = RESULTS / f"ragas_{config}{ragas_suffix}.csv"
        df = read_csv(path, ("id", "config", "error", "judge_model", "ragas_version", *RAGAS))
        if not df["config"].eq(config).all() or not set(df.index).issubset(answerable):
            raise ValueError(f"{path}: wrong config or non-answerable/non-{split} IDs")
        judges.update(zip(df["judge_model"], df["ragas_version"]))
        ragas[config] = clean_scores(df, RAGAS, path).reindex(sorted(answerable))
        ragas[config].loc[ragas[config].index.isin(gen_errors[config]), :] = np.nan
        print(f"{path.name}: rows={len(df)}, expected answerable={len(answerable)}")
    if len(judges) != 1 or any(not value for pair in judges for value in pair):
        raise ValueError(f"Inconsistent or missing judge model/RAGAS version: {judges}")
    return ret, ragas


def signed_rank_exact(d):
    """Exact conditional Wilcoxon signed-rank p with averaged ties and zeros omitted.

    Dynamic programming enumerates the null distribution of positive rank sums
    under all equally likely sign assignments, using doubled ranks as integers.
    """
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        return 1.0
    ranks = np.rint(2 * rankdata(np.abs(nonzero), method="average")).astype(int)
    total = int(ranks.sum())
    observed = int(ranks[nonzero > 0].sum())
    distribution = np.zeros(total + 1, dtype=np.int64)
    distribution[0] = 1
    for rank in ranks:
        distribution[rank:] += distribution[:-rank].copy()
    threshold = min(observed, total - observed)
    sums = np.arange(total + 1)
    return float(distribution[np.minimum(sums, total - sums) <= threshold].sum() / (2 ** len(ranks)))


def compare(a, b, metric, rng):
    paired = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    n = len(paired)
    if n == 0:
        raise ValueError(f"No valid paired scores for {metric}")
    d = np.round((paired.a - paired.b).to_numpy(dtype=float), 12)
    diffs = d[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    m = wins + losses
    p = (binomtest(wins, m, .5).pvalue if m else 1.0) if metric == "hit_1" else signed_rank_exact(d)
    return dict(n_expected=len(a.index.union(b.index)), n=n,
                mean_a=paired.a.mean(), mean_b=paired.b.mean(), delta=d.mean(),
                ci_low=lo, ci_high=hi, wins=wins, losses=losses, ties=n-m,
                p_raw=p, min_possible_p=min(1.0, 2.0 ** (1-m)))


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def analyze(ret, ragas):
    rng = np.random.default_rng(SEED)
    rows = []
    for metrics, scores in ((RETRIEVAL, ret), (RAGAS, ragas)):
        for metric in metrics:
            for a, b in CONTRASTS:
                if a not in scores or b not in scores:
                    continue  # no invented generation scores for hybrid_rerank
                result = compare(scores[a][metric], scores[b][metric], metric, rng)
                rows.append({"metric": metric, "config_a": a, "config_b": b,
                             "test": "exact McNemar" if metric == "hit_1" else "exact signed-rank",
                             **result})
    df = pd.DataFrame(rows)
    df["p_holm"] = df.groupby("metric")["p_raw"].transform(holm)
    return df


def main():
    parser = argparse.ArgumentParser(description="Offline paired statistics for one split")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split
    ret, ragas = load_split(split)
    df = analyze(ret, ragas)
    path = RESULTS / f"paired_stats_{split}.csv"
    df.to_csv(path, index=False)
    print("\nDEV ONLY — exploratory; no winner claims. Delta = A - B." if split == "dev" else "\nHELD-OUT TEST ONLY — fixed contrasts; no tuning. Delta = A - B.")
    print("Paired percentile 95% CI, 10,000 resamples, seed 42. CIs are not multiplicity-adjusted.")
    print("Holm correction separately within each metric across pre-declared applicable contrasts.")
    print("Retrieval uses saved full-run new_vector as common comparator; hybrid_rerank is retrieval-only.")
    print("RAGAS includes scored flagged refusals; failed rows are excluded pairwise.")
    print(df[["metric", "config_a", "config_b", "n_expected", "n", "mean_a", "mean_b", "delta", "ci_low",
              "ci_high", "wins", "losses", "ties", "p_raw", "p_holm", "min_possible_p"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSmall n, ties, shared documents and judge noise limit inference. A nonsignificant")
    print("result is not equivalence. min_possible_p is a discreteness bound, not a power analysis.")
    print(f"Saved {len(df)} pre-declared comparisons -> {path}")


if __name__ == "__main__":
    main()
