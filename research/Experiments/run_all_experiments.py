"""
Experiments/run_all_experiments.py - Orchestrate all experiments in sequence.

Steps:
  1. select_best_chunk_size     (--skip-generation)
  2. compare_chunking_strategies (--skip-generation)
  3. Re-ingest with best (strategy, chunk_size) from Step 2
  4. evaluate_retrieval_quality
  5. evaluate_rag_pipeline

Outputs: results/FINAL_EXPERIMENT_REPORT.xlsx + results/experiment_run_<timestamp>.log

Run: python -m Experiments.run_all_experiments
"""

import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils

logger = utils.get_logger(__name__)
console = Console()

TIMESTAMP = datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def tee_run(cmd: list, log_path: Path) -> int:
    """Run a subprocess, tee stdout/stderr to console and log file."""
    console.print(f"\n[cyan]▶ Running: {' '.join(cmd)}[/cyan]")
    with open(log_path, "a") as log_f:
        log_f.write(f"\n{'='*60}\nCOMMAND: {' '.join(cmd)}\n{'='*60}\n")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            log_f.write(line)
        proc.wait()
    return proc.returncode


def ask_continue(step_n: int) -> bool:
    choice = input(f"\nStep {step_n} failed. [C]ontinue / [A]bort? ").strip().upper()
    return choice == "C"


def read_best_strategy_chunk(results_dir: Path):
    """Parse compare_chunking_strategies CSV for best (strategy, chunk_size)."""
    csv_path = results_dir / "chunking_strategy_comparison.csv"
    if not csv_path.exists():
        logger.warning("Strategy comparison CSV not found; defaulting to recursive/256")
        return "recursive", 256
    df = pd.read_csv(csv_path)
    if df.empty:
        return "recursive", 256
    best = df.loc[df["composite_score"].idxmax()]
    return str(best["strategy"]), int(best["chunk_size"])


def build_final_report(config: dict, step_results: list, results_dir: Path):
    """Compile all experiment results into FINAL_EXPERIMENT_REPORT.xlsx."""
    out_path = results_dir / "FINAL_EXPERIMENT_REPORT.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        # Sheet 1: Overview
        overview_df = pd.DataFrame(step_results)
        overview_df.to_excel(writer, sheet_name="Overview", index=False)

        # Sheet 2: Best Config
        best_chunk_csv = results_dir / "chunk_size_evaluation.csv"
        best_strat_csv = results_dir / "chunking_strategy_comparison.csv"
        ret_csv        = results_dir / "retrieval_quality_report.csv"
        rag_json       = results_dir / "rag_evaluation_summary.json"

        best_rows = []
        if best_chunk_csv.exists():
            df = pd.read_csv(best_chunk_csv)
            if not df.empty:
                best_size = int(df.loc[df["composite_score"].idxmax(), "chunk_size"])
                best_rows.append({"Parameter": "Best Chunk Size", "Value": best_size})

        if best_strat_csv.exists():
            df = pd.read_csv(best_strat_csv)
            if not df.empty:
                best_row = df.loc[df["composite_score"].idxmax()]
                best_rows.append({"Parameter": "Best Strategy", "Value": best_row["strategy"]})
                best_rows.append({"Parameter": "Best Chunk Size (Strategy)", "Value": int(best_row["chunk_size"])})

        if ret_csv.exists():
            df = pd.read_csv(ret_csv)
            if not df.empty:
                mode_means = df.groupby("mode")["P@5"].mean()
                best_mode  = mode_means.idxmax()
                mode_names = {"A": "Pure Vector", "B": "BM25 Re-rank", "C": "Hybrid"}
                best_rows.append({"Parameter": "Best Retrieval Mode", "Value": mode_names.get(best_mode, best_mode)})

        if rag_json.exists():
            with open(rag_json) as f:
                rj = json.load(f)
            best_rows.append({"Parameter": "Best RAG Config", "Value": rj.get("best_config", "N/A")})

        pd.DataFrame(best_rows).to_excel(writer, sheet_name="Best Config", index=False)

        # Sheet 3: Key Metrics
        key_rows = []
        for csv_file, label in [
            (best_chunk_csv,  "Chunk Size Eval"),
            (best_strat_csv,  "Strategy Comparison"),
        ]:
            if csv_file.exists():
                df = pd.read_csv(csv_file)
                if not df.empty and "composite_score" in df.columns:
                    best = df.loc[df["composite_score"].idxmax()]
                    key_rows.append({
                        "Experiment": label,
                        "Best Composite Score": round(float(best["composite_score"]), 4),
                    })
        pd.DataFrame(key_rows).to_excel(writer, sheet_name="Key Metrics", index=False)

        # Sheet 4: Recommendations
        recs = [
            ["Step 1 – Chunk Size",
             f"Optimal chunk size balances context density and retrieval precision. "
             f"Sizes near 150–256 words typically score best on legal text."],
            ["Step 2 – Chunking Strategy",
             "Recursive or sentence strategies tend to outperform fixed-size chunking "
             "because they respect linguistic boundaries, improving coherence."],
            ["Step 3 – Retrieval Mode",
             "Hybrid retrieval (alpha=0.6) typically outperforms pure vector or BM25 alone "
             "by combining semantic similarity with keyword matching - important for legal terminology."],
            ["Step 4 – RAG Config",
             "Chain-of-thought prompting (chain_of_thought_legal) improves faithfulness on "
             "complex legal questions. Increase top_k for broad queries, reduce for precision."],
            ["Next Steps",
             "1) Fine-tune LegalBERT on your domain corpus. "
             "2) Add a cross-encoder re-ranker. "
             "3) Migrate to Milvus for production scale. "
             "4) Evaluate with human annotators for final validation."],
        ]
        pd.DataFrame(recs, columns=["Area", "Recommendation"]).to_excel(
            writer, sheet_name="Recommendations", index=False
        )

    logger.info("Final report saved: %s", out_path)
    return out_path


def main():
    config = utils.load_env()
    utils.ensure_dirs(config)
    results_dir = Path(config["RESULTS_DIR"])
    log_path    = results_dir / f"experiment_run_{TIMESTAMP}.log"

    python = sys.executable
    steps = [
        {
            "n": 1,
            "name": "Chunk Size Selection",
            "cmd": [python, "-m", "Experiments.select_best_chunk_size", "--skip-generation"],
        },
        {
            "n": 2,
            "name": "Chunking Strategy Comparison",
            "cmd": [python, "-m", "Experiments.compare_chunking_strategies", "--skip-generation"],
        },
    ]

    step_results = []
    for step in steps:
        t0 = time.time()
        rc = tee_run(step["cmd"], log_path)
        elapsed = round(time.time() - t0, 1)
        ok = rc == 0
        step_results.append({
            "Step": step["n"],
            "Name": step["name"],
            "Status": "PASS" if ok else "FAIL",
            "Time (s)": elapsed,
        })
        if not ok and not ask_continue(step["n"]):
            logger.error("Aborted at step %d.", step["n"])
            sys.exit(1)

    # Step 3: Re-ingest with best config
    best_strategy, best_chunk_size = read_best_strategy_chunk(results_dir)
    console.print(f"\n[yellow]Step 3: Re-ingesting with strategy='{best_strategy}', chunk_size={best_chunk_size}[/yellow]")
    t0 = time.time()
    rc = tee_run(
        [python, "-m", "ingest.ingest_data",
         "--strategy", best_strategy,
         "--chunk-size", str(best_chunk_size),
         "--force"],
        log_path,
    )
    elapsed = round(time.time() - t0, 1)
    step_results.append({
        "Step": 3,
        "Name": f"Re-Ingest ({best_strategy}/{best_chunk_size})",
        "Status": "PASS" if rc == 0 else "FAIL",
        "Time (s)": elapsed,
    })
    if rc != 0 and not ask_continue(3):
        sys.exit(1)

    # Steps 4 & 5
    for step in [
        {"n": 4, "name": "Retrieval Quality Evaluation",
         "cmd": [python, "-m", "Experiments.evaluate_retrieval_quality"]},
        {"n": 5, "name": "RAG Pipeline Evaluation",
         "cmd": [python, "-m", "Experiments.evaluate_rag_pipeline", "--skip-ragas"]},
    ]:
        t0 = time.time()
        rc = tee_run(step["cmd"], log_path)
        elapsed = round(time.time() - t0, 1)
        ok = rc == 0
        step_results.append({
            "Step": step["n"],
            "Name": step["name"],
            "Status": "PASS" if ok else "FAIL",
            "Time (s)": elapsed,
        })
        if not ok and not ask_continue(step["n"]):
            sys.exit(1)

    # Final report
    report_path = build_final_report(config, step_results, results_dir)

    # Summary table
    table = Table(title="Experiment Run Summary", show_lines=True)
    for col in ["Step", "Name", "Status", "Time (s)"]:
        table.add_column(col)
    for row in step_results:
        color = "green" if row["Status"] == "PASS" else "red"
        table.add_row(
            str(row["Step"]), row["Name"],
            f"[{color}]{row['Status']}[/{color}]",
            str(row["Time (s)"]),
        )
    console.print(table)

    console.print(Panel(
        f"[bold green]🏆 Experiment Suite Complete![/bold green]\n"
        f"Final report: [cyan]{report_path}[/cyan]\n"
        f"Run log:      [cyan]{log_path}[/cyan]",
        expand=False,
    ))


if __name__ == "__main__":
    main()