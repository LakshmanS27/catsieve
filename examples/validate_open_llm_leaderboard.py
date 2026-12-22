"""Real-data validation script on public Open LLM Leaderboard item-level logs."""

from __future__ import annotations

import json
from pathlib import Path

from catsieve.cli import run_split_benchmark
from catsieve.io import load_open_llm_leaderboard_details, save_eval_matrix_npz
from catsieve.sieve import run_sieve


def main() -> None:
    tasks = (
        "harness_gsm8k_5",
        "harness_hendrycksTest-abstract_algebra_5",
        "harness_hendrycksTest-college_mathematics_5",
        "harness_hendrycksTest-high_school_physics_5",
    )
    print("Loading Open LLM Leaderboard per-sample details from Hugging Face Hub...")
    matrix = load_open_llm_leaderboard_details(
        author="open-llm-leaderboard-old",
        tasks=tasks,
        max_checkpoints=24,
    )
    print(
        f"Loaded EvalMatrix: {matrix.n_checkpoints} checkpoints x {matrix.n_items} items "
        f"(observed={100.0 * matrix.observation_rate:.1f}%)"
    )

    out_dir = Path("artifacts/open_llm_validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_eval_matrix_npz(matrix, out_dir / "matrix.npz")

    report, bank = run_sieve(matrix)
    (out_dir / "sieve_report.md").write_text(report.to_markdown(), encoding="utf-8")
    bank.save_json(out_dir / "item_bank.json")
    print(f"Sieve retained {bank.n_items}/{matrix.n_items} items; summary={report.summary_counts}")

    bench = run_split_benchmark(matrix, train_frac=0.67, se_threshold=0.20, max_items=120, seed=42)
    (out_dir / "benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
