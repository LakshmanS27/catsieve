"""End-to-end CLI tests for catsieve."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from catsieve.cli import main
from catsieve.io import save_eval_matrix_npz
from catsieve.irt.model import prob_2pl
from catsieve.types import CheckpointMeta, EvalContextFingerprint, EvalMatrix, ItemMeta


def _write_synthetic_matrix_npz(path: Path, seed: int = 123) -> Path:
    rng = np.random.default_rng(seed)
    n_ckpts, n_items = 24, 90
    thetas = rng.normal(0.0, 1.0, size=n_ckpts)
    a = rng.uniform(0.8, 2.0, size=n_items)
    b = rng.uniform(-2.2, 2.2, size=n_items)
    a[:4] = -1.1  # broken items

    responses = np.zeros((n_ckpts, n_items), dtype=np.uint8)
    mask = rng.random((n_ckpts, n_items)) > 0.10
    for i, th in enumerate(thetas):
        p = np.asarray(prob_2pl(float(th), a, b), dtype=np.float64)
        responses[i, :] = (rng.random(n_items) < p).astype(np.uint8) * mask[i, :].astype(np.uint8)

    domains = ("math", "code", "reasoning")
    matrix = EvalMatrix(
        responses=responses,
        mask=mask,
        checkpoints=[
            CheckpointMeta(
                checkpoint_id=f"ckpt_{i:02d}",
                fingerprint=EvalContextFingerprint(model_family=f"fam_{i % 2}"),
            )
            for i in range(n_ckpts)
        ],
        items=[ItemMeta(item_id=f"item_{j:03d}", domain=domains[j % 3]) for j in range(n_items)],
    )
    save_eval_matrix_npz(matrix, path)
    return path


def test_cli_ingest_lm_eval_fixtures(tmp_path: Path) -> None:
    fixtures_dir = Path(__file__).parent / "fixtures" / "lm_eval"
    ckpt_dirs = sorted(str(p) for p in fixtures_dir.iterdir() if p.is_dir())
    out_npz = tmp_path / "ingested.npz"

    rc = main(["ingest", "--lm-eval", *ckpt_dirs, "--out", str(out_npz)])
    assert rc == 0
    assert out_npz.exists()


def test_cli_sieve_run_cat_and_benchmark(tmp_path: Path) -> None:
    npz_path = _write_synthetic_matrix_npz(tmp_path / "eval.npz")
    bank_path = tmp_path / "bank.json"
    report_path = tmp_path / "report.json"
    md_path = tmp_path / "report.md"
    map_png = tmp_path / "map.png"
    tif_png = tmp_path / "tif.png"

    rc_sieve = main(
        [
            "sieve",
            "--matrix",
            str(npz_path),
            "--out-bank",
            str(bank_path),
            "--out-report",
            str(report_path),
            "--out-markdown",
            str(md_path),
            "--out-plot-map",
            str(map_png),
            "--out-plot-tif",
            str(tif_png),
            "--max-iter",
            "60",
            "--max-exposure",
            "0.35",
            "--sh-examinees",
            "60",
            "--sh-max-items",
            "20",
        ]
    )
    assert rc_sieve == 0
    assert bank_path.exists()
    assert report_path.exists()
    assert md_path.exists()
    assert map_png.exists() and map_png.stat().st_size > 0
    assert tif_png.exists() and tif_png.stat().st_size > 0

    cat_out = tmp_path / "cat.json"
    traj_png = tmp_path / "traj.png"
    rc_cat = main(
        [
            "run-cat",
            "--bank",
            str(bank_path),
            "--matrix",
            str(npz_path),
            "--checkpoint",
            "ckpt_00",
            "--se-threshold",
            "0.28",
            "--min-items",
            "8",
            "--max-items",
            "40",
            "--out",
            str(cat_out),
            "--out-plot",
            str(traj_png),
        ]
    )
    assert rc_cat == 0
    cat_data = json.loads(cat_out.read_text(encoding="utf-8"))
    assert cat_data["checkpoint_id"] == "ckpt_00"
    assert 8 <= cat_data["n_items_administered"] <= 40
    assert traj_png.exists() and traj_png.stat().st_size > 0

    bench_out = tmp_path / "bench.json"
    rc_bench = main(
        [
            "benchmark",
            "--matrix",
            str(npz_path),
            "--se-threshold",
            "0.28",
            "--max-items",
            "40",
            "--out",
            str(bench_out),
        ]
    )
    assert rc_bench == 0
    bench_data = json.loads(bench_out.read_text(encoding="utf-8"))
    assert bench_data["n_test_checkpoints"] >= 2
    assert len(bench_data["comparisons"]) == 3
