"""Benchmark schema, corpus verification, LLM drafting, and validation CLI."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from generation.llm import extract_text, load_llm
from ingestion.pdf_loader import extract_pages_from_pdf

CORPUS_DIR = Path("evaluation/corpus")
SAMPLE_PDF = Path("data/Sample.pdf")
DRAFT_PATH = Path("evaluation/benchmark_draft.json")
BENCHMARK_PATH = Path("evaluation/benchmark.json")

Category = Literal["single_doc", "multi_doc", "unanswerable", "ambiguous"]


class GoldEvidence(BaseModel):
    filename: str
    page: int = Field(ge=1)
    snippet: str


class BenchmarkItem(BaseModel):
    id: str
    question: str
    category: Category
    reference_answer: str
    gold_evidence: list[GoldEvidence] = Field(default_factory=list)
    split: Literal["dev", "test"] = "dev"
    status: Literal["unreviewed", "approved"] = "unreviewed"


class CorpusEntry(BaseModel):
    filename: str
    path: str
    sha256: str


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def discover_corpus() -> list[CorpusEntry]:
    """Discover data/Sample.pdf and evaluation/corpus/*.pdf with SHA-256 hashes."""
    pdfs: list[Path] = []
    if SAMPLE_PDF.exists():
        pdfs.append(SAMPLE_PDF)
    if CORPUS_DIR.exists():
        pdfs.extend(sorted(CORPUS_DIR.glob("*.pdf")))
    return [
        CorpusEntry(filename=p.name, path=p.as_posix(), sha256=_sha256_file(p))
        for p in pdfs
    ]


def verify_corpus(corpus: list[CorpusEntry]) -> dict[str, Path]:
    """Verify every corpus PDF exists and matches its recorded SHA-256."""
    resolved: dict[str, Path] = {}
    for entry in corpus:
        p = Path(entry.path)
        if not p.exists():
            raise FileNotFoundError(f"Corpus PDF missing: '{entry.path}' ({entry.filename}).")
        actual = _sha256_file(p)
        if actual != entry.sha256:
            raise ValueError(
                f"SHA-256 mismatch for '{entry.filename}': expected {entry.sha256}, got {actual}."
            )
        resolved[entry.filename] = p
    return resolved


def load_benchmark(path: Path = BENCHMARK_PATH) -> tuple[list[CorpusEntry], list[BenchmarkItem]]:
    """Load benchmark JSON and verify corpus SHA-256 hashes."""
    data = json.loads(path.read_text(encoding="utf-8"))
    corpus = [CorpusEntry.model_validate(c) for c in data.get("corpus", [])]
    verify_corpus(corpus)
    items = [BenchmarkItem.model_validate(i) for i in data.get("items", [])]
    return corpus, items


def _assign_splits(items: list[BenchmarkItem], seed: int = 42) -> None:
    """Assign ~2/3 dev and ~1/3 test balanced per category."""
    rng = random.Random(seed)
    by_cat: dict[str, list[BenchmarkItem]] = {}
    for item in items:
        by_cat.setdefault(item.category, []).append(item)
    for cat_items in by_cat.values():
        rng.shuffle(cat_items)
        n_test = max(1, round(len(cat_items) / 3)) if len(cat_items) >= 3 else 0
        for idx, item in enumerate(cat_items):
            item.split = "test" if idx < n_test else "dev"


def _parse_json_list(raw: str) -> list[dict]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    return json.loads(cleaned)


def draft_benchmark() -> None:
    """Use Gemini to propose ~40 candidate benchmark items into benchmark_draft.json."""
    corpus = discover_corpus()
    if not corpus:
        raise FileNotFoundError("No PDFs found in data/Sample.pdf or evaluation/corpus/.")

    llm = load_llm()
    doc_excerpts: dict[str, str] = {}
    for entry in corpus:
        pages = extract_pages_from_pdf(entry.path, filename=entry.filename)
        step = max(1, len(pages) // 8)
        sampled = pages[::step][:8]
        doc_excerpts[entry.filename] = "\n\n".join(
            f"[{entry.filename} p.{p['page']}] {str(p['text'])[:1200]}" for p in sampled
        )

    per_doc_target = max(4, round(20 / len(corpus)))
    candidates: list[dict] = []

    for fname, excerpt in doc_excerpts.items():
        prompt = (
            f"Given excerpts from '{fname}', generate {per_doc_target} factual 'single_doc' QA items as a JSON array.\n"
            "Each item: {\"question\": str, \"category\": \"single_doc\", \"reference_answer\": short factual str, "
            "\"gold_evidence\": [{\"filename\": \"" + fname + "\", \"page\": int, \"snippet\": \"10 to 40 word VERBATIM substring from the excerpt\"}]}.\n"
            f"Excerpts:\n{excerpt}\nReturn ONLY valid JSON."
        )
        candidates.extend(_parse_json_list(extract_text(llm.invoke(prompt).content)))

    combined = "\n\n".join(doc_excerpts.values())[:18000]
    cross_prompt = (
        "Given excerpts from multiple PDFs, generate a JSON array of 20 items:\n"
        "- 8 'multi_doc' items (evidence from 2+ different filenames)\n"
        "- 6 'unanswerable' items (plausible topics NOT answered by the excerpts; gold_evidence: [])\n"
        "- 6 'ambiguous' items (vague/underspecified questions answerable from excerpts; 1+ gold_evidence)\n"
        "Format: {\"question\": str, \"category\": str, \"reference_answer\": str, "
        "\"gold_evidence\": [{\"filename\": str, \"page\": int, \"snippet\": \"10-40 word VERBATIM substring\"}]}.\n"
        f"Excerpts:\n{combined}\nReturn ONLY valid JSON."
    )
    candidates.extend(_parse_json_list(extract_text(llm.invoke(cross_prompt).content)))

    items = [
        BenchmarkItem(
            id=f"q{idx:03d}",
            question=c["question"],
            category=c["category"],
            reference_answer=c["reference_answer"],
            gold_evidence=[GoldEvidence.model_validate(e) for e in c.get("gold_evidence", [])],
            status="unreviewed",
        )
        for idx, c in enumerate(candidates, start=1)
    ]
    _assign_splits(items, seed=42)

    payload = {
        "corpus": [c.model_dump() for c in corpus],
        "items": [i.model_dump() for i in items],
    }
    DRAFT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Drafted {len(items)} items across {len(corpus)} PDF(s) -> {DRAFT_PATH}")


def validate_benchmark(source_path: Path = DRAFT_PATH) -> None:
    """Validate approved items, verify snippets in PDFs, and write benchmark.json."""
    corpus, all_items = load_benchmark(source_path)
    pdf_map = verify_corpus(corpus)
    doc_texts = {
        fname: _normalize(" ".join(str(p["text"]) for p in extract_pages_from_pdf(str(path), filename=fname)))
        for fname, path in pdf_map.items()
    }

    approved = [i for i in all_items if i.status == "approved"]
    seen_q: set[str] = set()
    errors: list[str] = []

    for item in approved:
        nq = _normalize(item.question)
        if nq in seen_q:
            errors.append(f"{item.id}: duplicate question '{item.question}'")
        seen_q.add(nq)
        if item.category == "unanswerable" and item.gold_evidence:
            errors.append(f"{item.id}: unanswerable item must have empty gold_evidence")
        if item.category in ("single_doc", "multi_doc") and not item.gold_evidence:
            errors.append(f"{item.id}: {item.category} item requires gold_evidence")
        for ev in item.gold_evidence:
            if ev.filename not in doc_texts:
                errors.append(f"{item.id}: unknown filename '{ev.filename}'")
            elif _normalize(ev.snippet) not in doc_texts[ev.filename]:
                errors.append(f"{item.id}: snippet not found in '{ev.filename}': {ev.snippet[:60]}...")

    if errors:
        raise ValueError("Validation failed:\n" + "\n".join(errors))

    counts: dict[str, dict[str, int]] = {}
    for item in approved:
        counts.setdefault(item.category, {"dev": 0, "test": 0})[item.split] += 1
    print(f"Approved items: {len(approved)} | Breakdown: {counts}")

    payload = {
        "corpus": [c.model_dump() for c in corpus],
        "items": [i.model_dump() for i in approved],
    }
    BENCHMARK_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote validated benchmark -> {BENCHMARK_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark drafting and validation")
    parser.add_argument("command", choices=["draft", "validate"])
    parser.add_argument("--source", type=Path, default=DRAFT_PATH)
    args = parser.parse_args()
    if args.command == "draft":
        draft_benchmark()
    else:
        validate_benchmark(args.source)


if __name__ == "__main__":
    main()
