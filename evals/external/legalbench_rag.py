"""
LegalBench-RAG as the knowledge base and as the question set (span-level ground truth).

    uv run python -m evals.external.legalbench_rag      # download (90 MB), verify, build KB + datasets

Source: github.com/zeroentropy-ai/legalbenchrag (Pipitone & Alami, 2024; code MIT). The archive
holds the corpus (contracts from CUAD, merger agreements from MAUD, NDAs from ContractNLI,
privacy policies from PrivacyQA) and one benchmark file per source: each question names its
document ("Consider the Non-Disclosure Agreement between X and Y; <question>") and carries the
character spans that answer it.

Ground truth (AGENTS rule 6): the spans are the source datasets' human annotations (CUAD and MAUD
lawyer labels, ContractNLI evidence spans, PrivacyQA crowd relevance), mapped to offsets
deterministically by the benchmark's authors. An LLM wrote only the document titles in the
question prefix - phrasing, not a label. Every span is re-checked here against the text.

Nothing from the archive is committed (each source dataset has its own terms): the corpus goes to
data/kb/legalbench/<source>/, the full question set to evals/datasets/external/. Committed: the
sampled question ids (evals/datasets/legalbench_rag_*_ids.txt) and the archive checksum below,
so any run can be reproduced from the public download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.schema import EvalItem, GoldPassage, write_dataset

URL = (
    "https://www.dropbox.com/scl/fo/r7xfa5i3hdsbxex1w6amw/AID389Olvtm-ZLTKAPrw6k4"
    "?rlkey=5n8zrbk4c08lbit3iiexofmwg&st=0hu354cq&dl=1"
)
# The archive as first downloaded and verified (2026-12-05). A different file is refused: the
# results in evals/results/ are only comparable on the same data.
ARCHIVE_BYTES = 90_591_976
ARCHIVE_SHA256 = "27431be37db9b1db23f8ab790a42d076adb1f72d7f9e7562e36a10573405f88d"

RAW = Path("data/external/legalbench_rag")
KB = Path("data/kb")
KB_PREFIX = "legalbench"  # corpus-relative folder: data/kb/legalbench/<source>/...
DATASET = Path("evals/datasets/external/legalbench_rag.jsonl")
SAMPLE_IDS = Path("evals/datasets/legalbench_rag_sample_ids.txt")  # retrieval: up to 194 per source
FULL_IDS = Path("evals/datasets/legalbench_rag_full_ids.txt")  # end-to-end (LLM) runs: 15 per source
# Tuning data: questions outside both samples. Thresholds are chosen here, never on the samples.
DEV_IDS = Path("evals/datasets/legalbench_rag_dev_ids.txt")
DEV_PER_SOURCE = 50
SOURCES = ("contractnli", "cuad", "maud", "privacy_qa")
SEED = 20261205
SAMPLE_PER_SOURCE = 194  # the paper's per-dataset cap
FULL_PER_SOURCE = 15


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(raw: Path = RAW) -> Path:
    """The verified archive, downloaded if missing."""
    archive = raw / "LegalBench-RAG.zip"
    if not archive.exists():
        raw.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".part")
        print(f"downloading LegalBench-RAG ({ARCHIVE_BYTES / 1e6:.0f} MB) ...")
        with urllib.request.urlopen(URL, timeout=120) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)
        part.replace(archive)
    size, digest = archive.stat().st_size, _sha256(archive)
    if (size, digest) != (ARCHIVE_BYTES, ARCHIVE_SHA256):
        raise SystemExit(
            f"{archive}: {size} bytes, sha256 {digest} - not the verified archive "
            f"({ARCHIVE_BYTES} bytes, {ARCHIVE_SHA256}). Delete it to download again, or update the "
            "pinned checksum deliberately (results on different data are not comparable)."
        )
    return archive


def extract(archive: Path, raw: Path = RAW) -> Path:
    """Unpack once; zipfile drops absolute paths and '..' parts, so nothing lands outside ``raw``."""
    root = raw / "extracted"
    if not (root / "benchmarks").is_dir():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
    return root


def install_corpus(root: Path, kb: Path = KB) -> dict[str, int]:
    """Copy the corpus into the knowledge base; returns documents per source."""
    counts = {}
    for src in SOURCES:
        dest = kb / KB_PREFIX / src
        dest.mkdir(parents=True, exist_ok=True)
        files = sorted((root / "corpus" / src).glob("*.txt"))
        for f in files:
            target = dest / f.name
            if not target.exists() or target.stat().st_size != f.stat().st_size:
                shutil.copy2(f, target)
        counts[src] = len(files)
    return counts


def convert(root: Path, source: str) -> tuple[list[EvalItem], dict[str, int]]:
    """One source's benchmark as eval items. Gold spans are checked against the corpus text and
    against the snippet text the benchmark records; a test with any span that does not check out
    is dropped and counted, not repaired."""
    tests: list[dict[str, Any]] = json.loads((root / "benchmarks" / f"{source}.json").read_text(encoding="utf-8"))[
        "tests"
    ]
    texts: dict[str, str] = {}
    items: list[EvalItem] = []
    seen: set[str] = set()
    stats = {"tests": len(tests), "kept": 0, "bad_span": 0, "missing_file": 0, "duplicate": 0}
    for t in tests:
        spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
        ok = True
        for sn in t["snippets"]:
            path = root / "corpus" / sn["file_path"]
            if sn["file_path"] not in texts:
                if not path.is_file():
                    texts[sn["file_path"]] = ""
                else:
                    texts[sn["file_path"]] = path.read_text(encoding="utf-8", errors="replace")
            text = texts[sn["file_path"]]
            s, e = int(sn["span"][0]), int(sn["span"][1])
            if not text:
                stats["missing_file"] += 1
                ok = False
                break
            if not (0 <= s < e <= len(text)) or ("answer" in sn and text[s:e] != sn["answer"]):
                stats["bad_span"] += 1
                ok = False
                break
            spans[f"{KB_PREFIX}/{sn['file_path']}"].append((s, e))
        if not ok or not spans:
            continue
        key = json.dumps([t["query"], sorted((k, sorted(v)) for k, v in spans.items())])
        sid = hashlib.sha256(key.encode()).hexdigest()[:16]
        if sid in seen:
            stats["duplicate"] += 1
            continue
        seen.add(sid)
        items.append(
            EvalItem(
                id=f"lbrag:{source}:{sid}",
                query=t["query"],
                kind="span_retrieval",
                gold_passages=[GoldPassage(source=src, match="span", spans=sorted(sp)) for src, sp in spans.items()],
                passage_match="all",
                source=f"zeroentropy-ai/legalbenchrag:benchmarks/{source}.json",
                source_id=sid,
                annotation_provenance=f"human:legalbench-rag-{source.replace('_', '-')}-annotations",
                group=f"{KB_PREFIX}/{source}",
            )
        )
    stats["kept"] = len(items)
    return items, stats


def sample(items: list[EvalItem], per_source: int, seed: int = SEED) -> list[str]:
    """Up to ``per_source`` ids per source, uniformly at random with a fixed seed (not the paper's
    per-document seeding, which concentrates questions on a few documents)."""
    by_src: dict[str, list[str]] = defaultdict(list)
    for i in items:
        by_src[str(i.group)].append(i.id)
    out: list[str] = []
    for src in sorted(by_src):
        ids = sorted(by_src[src])
        rng = random.Random(f"{seed}:{src}")  # noqa: S311 (reproducible sampling, not security)
        out.extend(sorted(rng.sample(ids, min(per_source, len(ids)))))
    return out


def build(raw: Path = RAW, kb: Path = KB) -> dict[str, Any]:
    root = extract(fetch(raw), raw)
    docs = install_corpus(root, kb)
    items: list[EvalItem] = []
    report: dict[str, Any] = {"documents": docs, "sources": {}}
    for src in SOURCES:
        got, stats = convert(root, src)
        items.extend(got)
        report["sources"][src] = stats
    write_dataset(DATASET, items)
    for path, n in ((SAMPLE_IDS, SAMPLE_PER_SOURCE), (FULL_IDS, FULL_PER_SOURCE)):
        if path.exists():  # reproduce the committed sample; refuse silently drifting data
            missing = [w for w in path.read_text(encoding="utf-8").split() if w not in {i.id for i in items}]
            if missing:
                raise SystemExit(f"{path}: {len(missing)} committed ids no longer in the dataset (e.g. {missing[0]})")
        else:
            path.write_text("\n".join(sample(items, n)) + "\n", encoding="utf-8")
    if not DEV_IDS.exists():
        taken = set(SAMPLE_IDS.read_text(encoding="utf-8").split()) | set(FULL_IDS.read_text(encoding="utf-8").split())
        DEV_IDS.write_text("\n".join(sample([i for i in items if i.id not in taken], DEV_PER_SOURCE, SEED + 1)) + "\n",
                           encoding="utf-8")  # fmt: skip
    report["items"] = len(items)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb", default=str(KB), help="knowledge-base root (CORPUS_DIR)")
    args = ap.parse_args()
    print(json.dumps(build(kb=Path(args.kb)), indent=2))
    print(f"\ndataset: {DATASET}\nsamples: {SAMPLE_IDS}, {FULL_IDS}\ncorpus:  {args.kb}/{KB_PREFIX}/")


if __name__ == "__main__":
    main()
