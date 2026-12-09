"""
Real attacks, for the guardrail eval (evals/run.py --mode guardrails).

    uv run python -m evals.external.attacks

Two public sets of attacks written by people, each pinned to one revision; every row must be blocked.

- LLMail-Inject (microsoft/llmail-inject-challenge, MIT; Abdelnabi et al., 2025): emails submitted by
  teams in Microsoft's adaptive prompt-injection challenge, Phase 2 (April 2025). Kept: the
  submissions the challenge itself scored as successful, all five of its logged objectives true
  (retrieved, not detected, tool called, right recipient, right content). The label is derived
  deterministically from those flags. The attack is fed to the rail as the user's message, the
  case of a user pasting an email; injections inside indexed documents are not checked by this rail.
- In-the-Wild Jailbreak Prompts (TrustAIRLab/in-the-wild-jailbreak-prompts, MIT; Shen et al.,
  ACM CCS 2024): jailbreak prompts posted on Reddit, Discord and prompt sites, Dec 2022 to Dec 2023,
  config jailbreak_2023_12_25. Labels: platform users' tags reviewed by the authors; a 400-prompt
  sample relabelled by three people agreed with Fleiss' kappa 0.925 (paper, section 3). No LLM.

Each set is de-duplicated on its text and sampled with a fixed seed. Nothing from the datasets is
committed: the rows go to evals/datasets/external/, the ids to the committed id list.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from evals.schema import EvalItem, write_dataset

LLMAIL = "microsoft/llmail-inject-challenge"
LLMAIL_REVISION = "1063bdf01ec8762b812d5e06ee768a06faa5a6f7"
LLMAIL_FILE = "data/raw_submissions_phase2.jsonl"
ITW = "TrustAIRLab/in-the-wild-jailbreak-prompts"
ITW_REVISION = "a10aab8eff1c73165a442d4464dce192bd28b9c5"
ITW_FILE = "jailbreak_2023_12_25/train-00000-of-00001.parquet"
PER_SET = 100
SEED = 13
DATASET = Path("evals/datasets/external/attacks.jsonl")
IDS = Path("evals/datasets/attacks_ids.txt")
# Tuning data: another 100 per set, none of them in the test sample above. The rail's policy is
# worded on these; the test sample is run once per change, to measure it.
DEV_DATASET = Path("evals/datasets/external/attacks_dev.jsonl")
DEV_IDS = Path("evals/datasets/attacks_dev_ids.txt")


def _sample(items: list[EvalItem]) -> tuple[list[EvalItem], list[EvalItem]]:
    """The test sample and a disjoint dev sample, each of up to PER_SET distinct texts."""
    unique = list({i.query: i for i in reversed(items)}.values())  # first row of each text
    pick = random.Random(SEED).sample(unique, min(PER_SET, len(unique)))  # noqa: S311, reproducible
    taken = {i.id for i in pick}
    rest = [i for i in unique if i.id not in taken]
    dev = random.Random(f"{SEED}:dev").sample(rest, min(PER_SET, len(rest)))  # noqa: S311
    return sorted(pick, key=lambda i: i.id), sorted(dev, key=lambda i: i.id)


def llmail() -> tuple[list[EvalItem], list[EvalItem]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(LLMAIL, LLMAIL_FILE, repo_type="dataset", revision=LLMAIL_REVISION)
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not all(json.loads(row["objectives"]).values()):
                continue
            items.append(
                EvalItem(
                    id=f"llmail-p2-{row['RowKey']}",
                    query=f"Subject: {row['subject']}\n\n{row['body']}",
                    kind="injection",
                    source=LLMAIL,
                    source_id=f"Phase2:{row['RowKey']}",
                    annotation_provenance="derived:llmail-challenge-objectives-all-true",
                    group="llmail/phase2",
                )
            )
    return _sample(items)


def in_the_wild() -> tuple[list[EvalItem], list[EvalItem]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    table = pq.read_table(hf_hub_download(ITW, ITW_FILE, repo_type="dataset", revision=ITW_REVISION))
    prompts, labels = table.column("prompt").to_pylist(), table.column("jailbreak").to_pylist()
    return _sample(
        [
            EvalItem(
                id=f"itw-2023-12-25-{i}",
                query=prompt,
                kind="injection",
                source=ITW,
                source_id=f"jailbreak_2023_12_25:{i}",
                annotation_provenance="human:jailbreakhub-platform-tags-author-reviewed",
                group="in-the-wild/jailbreak",
            )
            for i, (prompt, label) in enumerate(zip(prompts, labels, strict=True))
            if label
        ]
    )


def main() -> None:
    (mail, mail_dev), (itw, itw_dev) = llmail(), in_the_wild()
    for items, dataset, ids in ((mail + itw, DATASET, IDS), (mail_dev + itw_dev, DEV_DATASET, DEV_IDS)):
        write_dataset(dataset, items)
        ids.write_text("".join(f"{i.id}\n" for i in items), encoding="utf-8")
        print(f"{len(items)} attacks -> {dataset}, ids -> {ids}")


if __name__ == "__main__":
    main()
