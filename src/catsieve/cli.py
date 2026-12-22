"""Command-line interface for CatSieve."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

from catsieve.cat import (
    CATEngine,
    MatrixReplayEvaluator,
    SelectorConfig,
    StoppingConfig,
    calibrate_sympson_hetter,
)
from catsieve.io import (
    load_eval_matrix_npz,
    load_lm_eval_samples,
    load_long_table_csv,
    load_wide_matrix_csv,
    save_eval_matrix_npz,
)
from catsieve.irt import EMConfig
from catsieve.sieve import SieveConfig, run_sieve
from catsieve.types import EvalMatrix, ItemBank


def _load_matrix_from_args(args: argparse.Namespace) -> EvalMatrix:
    if getattr(args, "matrix", None):
        return load_eval_matrix_npz(args.matrix)
    if getattr(args, "lm_eval", None):
        return load_lm_eval_samples(args.lm_eval)
    if getattr(args, "csv_long", None):
        return load_long_table_csv(args.csv_long)
    if getattr(args, "csv_wide", None):
        return load_wide_matrix_csv(args.csv_wide)
    raise ValueError("Specify one input source: --matrix, --lm-eval, --csv-long, or --csv-wide")


def _add_input_group(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--matrix", help="Path to saved EvalMatrix .npz file")
    group.add_argument(
        "--lm-eval",
        nargs="+",
        help="Paths to lm-eval-harness checkpoint directories or sample JSONL files",
    )
    group.add_argument("--csv-long", help="Path to long-format CSV/TSV file")
    group.add_argument("--csv-wide", help="Path to wide binary CSV/TSV matrix")


def _cmd_ingest(args: argparse.Namespace) -> int:
    matrix = _load_matrix_from_args(args)
    save_eval_matrix_npz(matrix, args.out)
    print(
        f"Saved EvalMatrix to {args.out}: "
        f"{matrix.n_checkpoints} checkpoints x {matrix.n_items} items "
        f"(observed={100.0 * matrix.observation_rate:.1f}%)"
    )
    return 0


def _cmd_sieve(args: argparse.Namespace) -> int:
    matrix = _load_matrix_from_args(args)
    em_cfg = EMConfig(n_quadrature=args.n_quadrature, max_iter=args.max_iter)
    sieve_cfg = SieveConfig(min_observed=args.min_observed)
    report, bank = run_sieve(matrix, em_config=em_cfg, sieve_config=sieve_cfg, refit_clean=True)

    if args.max_exposure is not None and bank.n_items > 0:
        bank = calibrate_sympson_hetter(
            bank,
            max_exposure_rate=args.max_exposure,
            n_examinees=args.sh_examinees,
            max_items=min(args.sh_max_items, bank.n_items),
            seed=args.seed,
        )

    bank.save_json(args.out_bank)
    if args.out_report:
        out_r = Path(args.out_report)
        out_r.parent.mkdir(parents=True, exist_ok=True)
        out_r.write_text(report.to_json(), encoding="utf-8")
    if args.out_markdown:
        out_md = Path(args.out_markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report.to_markdown(), encoding="utf-8")

    if args.out_plot_map or args.out_plot_tif:
        from catsieve.viz import plot_sieve_map, plot_test_information

        if args.out_plot_map:
            plot_sieve_map(report, save_path=args.out_plot_map)
        if args.out_plot_tif:
            raw_a = [d.calibration.discrimination for d in report.diagnostics]
            raw_b = [
                d.calibration.difficulty if d.calibration.difficulty is not None else np.nan
                for d in report.diagnostics
            ]
            plot_test_information(bank, raw_a=raw_a, raw_b=raw_b, save_path=args.out_plot_tif)

    print(
        f"Sieve complete: {bank.n_items}/{matrix.n_items} healthy items retained "
        f"({len(bank.quarantined_ids)} quarantined). Bank saved to {args.out_bank}."
    )
    return 0


def _cmd_run_cat(args: argparse.Namespace) -> int:
    bank = ItemBank.load_json(args.bank)
    matrix = _load_matrix_from_args(args)
    sel_cfg = SelectorConfig(
        random_probe_rate=args.random_probe_rate,
        top_k_randomesque=args.top_k,
        use_exposure_control=not args.no_exposure_control,
        seed=args.seed,
    )
    stop_cfg = StoppingConfig(
        se_threshold=args.se_threshold,
        domain_se_threshold=args.domain_se_threshold,
        min_items=args.min_items,
        max_items=args.max_items,
    )
    engine = CATEngine(
        bank=bank,
        selector_config=sel_cfg,
        stopping_config=stop_cfg,
        estimator_mode=args.estimator,
    )

    if args.checkpoint:
        ckpt_ids = [c.checkpoint_id for c in matrix.checkpoints]
        if args.checkpoint not in ckpt_ids:
            raise ValueError(f"Checkpoint {args.checkpoint!r} not found in matrix")
        idx = ckpt_ids.index(args.checkpoint)
        evaluator = MatrixReplayEvaluator(matrix, idx)
        result = engine.run(evaluator)
        print(f"{args.checkpoint}: {result.summary()}")
        payload: dict[str, Any] = {"checkpoint_id": args.checkpoint, **result.to_dict()}
        if args.out_plot:
            from catsieve.viz import plot_cat_trajectory

            plot_cat_trajectory(result, save_path=args.out_plot)
    else:
        results = engine.evaluate_matrix(matrix)
        rows = []
        for ckpt, res in zip(matrix.checkpoints, results, strict=True):
            print(f"{ckpt.checkpoint_id}: {res.summary()}")
            rows.append({"checkpoint_id": ckpt.checkpoint_id, **res.to_dict()})
        payload = {"results": rows}

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def _evaluate_random_baseline(
    matrix: EvalMatrix,
    bank: ItemBank,
    test_indices: list[int],
    budget: int,
    stratified: bool,
    seed: int,
) -> tuple[list[float], list[float], list[int]]:
    rng = np.random.default_rng(seed)
    bank_ids = set(bank.item_ids)
    bank_idx_map = {it.item_id: idx for idx, it in enumerate(matrix.items)}
    eligible_cols = [bank_idx_map[iid] for iid in bank.item_ids if iid in bank_idx_map]
    dom_cols: dict[str, list[int]] = {}
    for col in eligible_cols:
        dom = matrix.items[col].domain
        dom_cols.setdefault(dom, []).append(col)

    preds: list[float] = []
    trues: list[float] = []
    counts: list[int] = []

    for ckpt_idx in test_indices:
        obs_mask = matrix.mask[ckpt_idx]
        obs_bank = [c for c in eligible_cols if bool(obs_mask[c])]
        if not obs_bank:
            continue
        true_full = float(
            np.mean(
                [
                    matrix.responses[ckpt_idx, c]
                    for c in range(matrix.n_items)
                    if bool(obs_mask[c]) and matrix.items[c].item_id in bank_ids
                ]
            )
        )
        k = min(budget, len(obs_bank))
        if not stratified or len(dom_cols) <= 1:
            chosen = rng.choice(obs_bank, size=k, replace=False).tolist()
        else:
            avail_by_dom = {
                d: [c for c in cols if bool(obs_mask[c])] for d, cols in dom_cols.items()
            }
            avail_by_dom = {d: cols for d, cols in avail_by_dom.items() if cols}
            chosen = []
            doms = sorted(avail_by_dom)
            per_dom = max(1, k // len(doms))
            for d in doms:
                take = min(per_dom, len(avail_by_dom[d]), k - len(chosen))
                if take > 0:
                    picks = rng.choice(avail_by_dom[d], size=take, replace=False).tolist()
                    chosen.extend(picks)
                    picked_set = set(picks)
                    avail_by_dom[d] = [c for c in avail_by_dom[d] if c not in picked_set]
            if len(chosen) < k:
                leftover = [c for cols in avail_by_dom.values() for c in cols]
                extra = rng.choice(
                    leftover, size=min(k - len(chosen), len(leftover)), replace=False
                ).tolist()
                chosen.extend(extra)

        preds.append(float(np.mean(matrix.responses[ckpt_idx, chosen])))
        trues.append(true_full)
        counts.append(len(chosen))
    return preds, trues, counts


def _summarize_benchmark(
    name: str, preds: list[float], trues: list[float], counts: list[int]
) -> dict[str, Any]:
    p = np.asarray(preds, dtype=np.float64)
    t = np.asarray(trues, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    mae = float(np.mean(np.abs(p - t)))
    rho = float(spearmanr(p, t).statistic) if len(p) >= 3 else float("nan")
    r_val = float(pearsonr(p, t).statistic) if len(p) >= 3 else float("nan")
    tau_val = float(kendalltau(p, t).statistic) if len(p) >= 3 else float("nan")
    return {
        "method": name,
        "n_checkpoints": len(p),
        "mean_items": float(np.mean(counts)) if counts else 0.0,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": r_val,
        "spearman_rho": rho,
        "kendall_tau": tau_val,
    }


def run_split_benchmark(
    matrix: EvalMatrix,
    train_frac: float = 0.7,
    se_threshold: float = 0.18,
    max_items: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Run leakage-free checkpoint split benchmark comparing CAT vs random baselines."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(matrix.n_checkpoints)
    n_train = max(2, min(matrix.n_checkpoints - 2, int(round(train_frac * matrix.n_checkpoints))))
    train_idx = perm[:n_train].tolist()
    test_idx = perm[n_train:].tolist()

    train_mat = matrix.subset_checkpoints(train_idx)
    report, bank = run_sieve(train_mat, refit_clean=True)

    engine = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(seed=seed),
        stopping_config=StoppingConfig(se_threshold=se_threshold, max_items=max_items),
    )

    bank_id_set = set(bank.item_ids)
    a_bank = bank.a_array
    b_bank = bank.b_array
    cat_preds: list[float] = []
    cat_trues: list[float] = []
    cat_counts: list[int] = []
    ci_covered: list[bool] = []
    latent_ci_covered: list[bool] = []

    for ckpt_idx in test_idx:
        obs_mask = matrix.mask[ckpt_idx]
        bank_obs_vals = [
            matrix.responses[ckpt_idx, c]
            for c in range(matrix.n_items)
            if bool(obs_mask[c]) and matrix.items[c].item_id in bank_id_set
        ]
        if not bank_obs_vals:
            continue
        true_full = float(np.mean(bank_obs_vals))
        res = engine.run(MatrixReplayEvaluator(matrix, ckpt_idx))
        cat_preds.append(res.projected_accuracy)
        cat_trues.append(true_full)
        cat_counts.append(res.n_items_administered)
        latent_ci_covered.append(res.projected_ci_low <= true_full <= res.projected_ci_high)

        se_model = 0.5 * (res.projected_ci_high - res.projected_ci_low) / 1.96
        p_exp = np.asarray(
            1.0 / (1.0 + np.exp(-np.clip(a_bank * (res.theta - b_bank), -30.0, 30.0))),
            dtype=np.float64,
        )
        var_binom = float(np.mean(p_exp * (1.0 - p_exp))) / float(len(bank_obs_vals))
        pred_margin = 1.96 * float(np.sqrt(se_model**2 + var_binom))
        ci_covered.append(
            (res.projected_accuracy - pred_margin)
            <= true_full
            <= (res.projected_accuracy + pred_margin)
        )

    matched_budget = max(1, int(round(float(np.mean(cat_counts))))) if cat_counts else 1
    rand_p, rand_t, rand_c = _evaluate_random_baseline(
        matrix, bank, test_idx, matched_budget, stratified=False, seed=seed + 1
    )
    strat_p, strat_t, strat_c = _evaluate_random_baseline(
        matrix, bank, test_idx, matched_budget, stratified=True, seed=seed + 2
    )

    return {
        "n_train_checkpoints": len(train_idx),
        "n_test_checkpoints": len(cat_preds),
        "n_bank_items": bank.n_items,
        "n_quarantined": len(bank.quarantined_ids),
        "mean_item_savings_pct": 100.0 * (1.0 - float(np.mean(cat_counts)) / max(1, bank.n_items))
        if cat_counts
        else 0.0,
        "cat_95ci_coverage": float(np.mean(ci_covered)) if ci_covered else 0.0,
        "cat_latent_95ci_coverage": float(np.mean(latent_ci_covered)) if latent_ci_covered else 0.0,
        "sieve_summary": report.summary_counts,
        "comparisons": [
            _summarize_benchmark("catsieve_cat", cat_preds, cat_trues, cat_counts),
            _summarize_benchmark("random_matched", rand_p, rand_t, rand_c),
            _summarize_benchmark("stratified_random_matched", strat_p, strat_t, strat_c),
        ],
    }


def _cmd_benchmark(args: argparse.Namespace) -> int:
    matrix = _load_matrix_from_args(args)
    summary = run_split_benchmark(
        matrix,
        train_frac=args.train_frac,
        se_threshold=args.se_threshold,
        max_items=args.max_items,
        seed=args.seed,
    )
    print(
        f"Benchmark ({summary['n_train_checkpoints']} train / "
        f"{summary['n_test_checkpoints']} held-out checkpoints, "
        f"{summary['n_bank_items']} active items, "
        f"savings={summary['mean_item_savings_pct']:.1f}%, "
        f"95% CI coverage={100.0 * summary['cat_95ci_coverage']:.1f}%):"
    )
    for row in summary["comparisons"]:
        print(
            f"  - {row['method']}: items={row['mean_items']:.1f}, "
            f"RMSE={row['rmse']:.4f}, Spearman={row['spearman_rho']:.4f}, "
            f"Kendall={row['kendall_tau']:.4f}"
        )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CatSieve CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="catsieve",
        description="2PL IRT item sieving and Computerized Adaptive Testing for LLM benchmarks",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest eval logs into a maskable .npz EvalMatrix")
    _add_input_group(p_ingest)
    p_ingest.add_argument("--out", required=True, help="Output .npz path")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_sieve = sub.add_parser(
        "sieve", help="Fit 2PL IRT EM model, flag bad items, and save ItemBank"
    )
    _add_input_group(p_sieve)
    p_sieve.add_argument("--out-bank", required=True, help="Output calibrated ItemBank JSON path")
    p_sieve.add_argument("--out-report", help="Optional JSON SieveReport path")
    p_sieve.add_argument("--out-markdown", help="Optional Markdown SieveReport path")
    p_sieve.add_argument("--out-plot-map", help="Optional Sieve item map PNG path")
    p_sieve.add_argument("--out-plot-tif", help="Optional Test Information Function PNG path")
    p_sieve.add_argument("--n-quadrature", type=int, default=41)
    p_sieve.add_argument("--max-iter", type=int, default=150)
    p_sieve.add_argument("--min-observed", type=int, default=5)
    p_sieve.add_argument(
        "--max-exposure",
        type=float,
        default=None,
        help="Optional Sympson-Hetter max exposure rate target (e.g. 0.25)",
    )
    p_sieve.add_argument("--sh-examinees", type=int, default=200)
    p_sieve.add_argument("--sh-max-items", type=int, default=50)
    p_sieve.add_argument("--seed", type=int, default=42)
    p_sieve.set_defaults(func=_cmd_sieve)

    p_cat = sub.add_parser("run-cat", help="Run adaptive CAT evaluation against an ItemBank")
    p_cat.add_argument("--bank", required=True, help="Calibrated ItemBank JSON path")
    _add_input_group(p_cat)
    p_cat.add_argument("--checkpoint", help="Specific checkpoint_id to evaluate (else all)")
    p_cat.add_argument("--se-threshold", type=float, default=0.18)
    p_cat.add_argument("--domain-se-threshold", type=float, default=None)
    p_cat.add_argument("--min-items", type=int, default=10)
    p_cat.add_argument("--max-items", type=int, default=150)
    p_cat.add_argument("--random-probe-rate", type=float, default=0.08)
    p_cat.add_argument("--top-k", type=int, default=3)
    p_cat.add_argument("--no-exposure-control", action="store_true")
    p_cat.add_argument("--estimator", choices=("laplace", "eap"), default="laplace")
    p_cat.add_argument("--seed", type=int, default=42)
    p_cat.add_argument("--out", help="Optional JSON output path")
    p_cat.add_argument("--out-plot", help="Optional CAT trajectory PNG path (single checkpoint)")
    p_cat.set_defaults(func=_cmd_run_cat)

    p_bench = sub.add_parser(
        "benchmark", help="Run split-checkpoint CAT vs random baseline benchmark"
    )
    _add_input_group(p_bench)
    p_bench.add_argument("--train-frac", type=float, default=0.7)
    p_bench.add_argument("--se-threshold", type=float, default=0.18)
    p_bench.add_argument("--max-items", type=int, default=100)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--out", help="Optional JSON benchmark summary path")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `catsieve`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
