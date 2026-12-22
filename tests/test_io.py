"""Unit tests for catsieve.io serialization, CSV/TSV, lm-eval, and HF ingestion."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from catsieve.io import (
    load_eval_matrix_npz,
    load_lm_eval_samples,
    load_long_table_csv,
    load_open_llm_leaderboard,
    load_wide_matrix_csv,
    records_to_eval_matrix,
    save_eval_matrix_npz,
)
from catsieve.types import CheckpointMeta, EvalContextFingerprint, EvalMatrix, ItemMeta

FIXTURES_LM_EVAL = Path(__file__).parent / "fixtures" / "lm_eval"


def test_npz_roundtrip_without_pickle(tmp_path: Path) -> None:
    responses = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.uint8)
    mask = np.array([[True, True, False], [True, False, True]], dtype=np.bool_)
    checkpoints = [
        CheckpointMeta(
            checkpoint_id="org/llama-3-8b",
            fingerprint=EvalContextFingerprint(
                model_family="llama",
                quantization="bfloat16",
                prompt_template_hash="h123",
                parser_version="strict-match",
                harness_version="lm-eval==0.4.4",
                num_fewshot=5,
                extra={"git_hash": "deadbeef"},
            ),
            reported_score=0.5,
            metadata={"step": 1000},
        ),
        CheckpointMeta(
            checkpoint_id="org/qwen-2-7b",
            fingerprint=EvalContextFingerprint(model_family="qwen", quantization="4bit"),
            reported_score=None,
        ),
    ]
    items = [
        ItemMeta(
            item_id="mmlu_algebra:0",
            domain="mmlu",
            subtask="mmlu_algebra",
            prompt_hash="p0",
            metadata={"source": "test"},
        ),
        ItemMeta(item_id="mmlu_algebra:1", domain="mmlu", subtask="mmlu_algebra"),
        ItemMeta(item_id="gsm8k:0", domain="gsm8k", subtask="gsm8k"),
    ]
    original = EvalMatrix(responses=responses, mask=mask, checkpoints=checkpoints, items=items)

    out_path = tmp_path / "nested" / "eval_matrix.npz"
    save_eval_matrix_npz(original, out_path)

    with np.load(out_path, allow_pickle=False) as archive:
        assert set(archive.files) == {"responses", "mask", "metadata_utf8"}
        for name in archive.files:
            assert archive[name].dtype != np.dtype("O")

    loaded = load_eval_matrix_npz(out_path)
    assert np.array_equal(loaded.responses, original.responses)
    assert np.array_equal(loaded.mask, original.mask)
    assert loaded.checkpoints == original.checkpoints
    assert loaded.items == original.items


def test_npz_load_rejects_missing_arrays(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.npz"
    np.savez(bad_path, responses=np.zeros((1, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="missing"):
        load_eval_matrix_npz(bad_path)


def test_long_table_csv_preserves_missingness_and_fingerprints(tmp_path: Path) -> None:
    tsv_path = tmp_path / "eval_long.tsv"
    tsv_path.write_text(
        "\n".join(
            [
                "checkpoint_id\titem_id\tpassed\tdomain\tsubtask\tmodel_family\tquantization\tnum_fewshot\ttag",
                "ckpt_a\tq1\t1\tmmlu\tmmlu_math\tllama\tbfloat16\t5\trun1",
                "ckpt_a\tq2\tfalse\tmmlu\tmmlu_math\tllama\tbfloat16\t5\trun1",
                "ckpt_a\tq3\tNA\tgsm8k\tgsm8k\tllama\tbfloat16\t5\trun1",
                "ckpt_b\tq1\t0.0\tmmlu\tmmlu_math\tqwen\t4bit\t0\trun2",
                "ckpt_b\tq3\ttrue\tgsm8k\tgsm8k\tqwen\t4bit\t0\trun2",
            ]
        ),
        encoding="utf-8",
    )

    mat = load_long_table_csv(
        tsv_path,
        fingerprint_cols=["model_family", "quantization", "num_fewshot", "tag"],
    )
    assert mat.n_checkpoints == 2
    assert mat.n_items == 3
    # ckpt_a/q3 has explicit NA and ckpt_b/q2 is absent -> 4/6 observed
    expected_mask = np.array([[True, True, False], [True, False, True]])
    expected_resp = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.uint8)
    assert np.array_equal(mat.mask, expected_mask)
    assert np.array_equal(mat.responses, expected_resp)
    assert mat.checkpoints[0].fingerprint.model_family == "llama"
    assert mat.checkpoints[0].fingerprint.quantization == "bfloat16"
    assert mat.checkpoints[0].fingerprint.num_fewshot == 5
    assert mat.checkpoints[0].fingerprint.extra == {"tag": "run1"}
    assert mat.checkpoints[1].fingerprint.num_fewshot == 0
    assert [it.domain for it in mat.items] == ["mmlu", "mmlu", "gsm8k"]
    assert [it.subtask for it in mat.items] == ["mmlu_math", "mmlu_math", "gsm8k"]


@pytest.mark.parametrize("bad_score", ["0.5", "2", "-1", "maybe", "inf"])
def test_long_table_csv_rejects_malformed_scores(tmp_path: Path, bad_score: str) -> None:
    csv_path = tmp_path / "bad_score.csv"
    csv_path.write_text(
        f"checkpoint_id,item_id,passed\nckpt_1,item_1,{bad_score}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="binary score"):
        load_long_table_csv(csv_path)


def test_long_table_csv_duplicate_handling(tmp_path: Path) -> None:
    csv_path = tmp_path / "dups.csv"
    csv_path.write_text(
        "\n".join(
            [
                "checkpoint_id,item_id,passed",
                "ckpt_1,item_1,0",
                "ckpt_1,item_1,1",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_long_table_csv(csv_path)

    mat_first = load_long_table_csv(csv_path, on_duplicate="first")
    assert int(mat_first.responses[0, 0]) == 0

    mat_last = load_long_table_csv(csv_path, on_duplicate="last")
    assert int(mat_last.responses[0, 0]) == 1

    mat_min = load_long_table_csv(csv_path, on_duplicate="min")
    assert int(mat_min.responses[0, 0]) == 0


def test_wide_matrix_csv_missingness_and_validation(tmp_path: Path) -> None:
    csv_path = tmp_path / "wide.csv"
    csv_path.write_text(
        "\n".join(
            [
                "checkpoint_id,item_a,item_b,item_c",
                "llama-7b,1,,0",
                "qwen-7b,NaN,1.0,NA",
                "mistral-7b,0,null,1",
            ]
        ),
        encoding="utf-8",
    )
    mat = load_wide_matrix_csv(
        csv_path,
        domain_map={"item_a": ("mmlu", "mmlu_law"), "item_b": "gsm8k"},
    )
    assert mat.n_checkpoints == 3
    assert mat.n_items == 3
    assert np.array_equal(
        mat.mask,
        np.array(
            [
                [True, False, True],
                [False, True, False],
                [True, False, True],
            ]
        ),
    )
    assert np.array_equal(
        mat.responses,
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8),
    )
    assert mat.items[0].domain == "mmlu"
    assert mat.items[0].subtask == "mmlu_law"
    assert mat.items[1].domain == "gsm8k"
    assert mat.items[2].domain == "default"
    assert [c.fingerprint.model_family for c in mat.checkpoints] == ["llama", "qwen", "mistral"]

    dup_header = tmp_path / "dup_header.csv"
    dup_header.write_text("checkpoint_id,item_a,item_a\nc1,1,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate column"):
        load_wide_matrix_csv(dup_header)

    bad_val = tmp_path / "bad_val.csv"
    bad_val.write_text("checkpoint_id,item_a\nc1,0.75\n", encoding="utf-8")
    with pytest.raises(ValueError, match="binary score"):
        load_wide_matrix_csv(bad_val)


def test_lm_eval_samples_fixture_ingestion() -> None:
    mat = load_lm_eval_samples(FIXTURES_LM_EVAL)
    assert mat.n_checkpoints == 4
    assert mat.n_items == 12
    assert mat.domains == ["gsm8k", "mmlu"]

    ckpt_by_id = {c.checkpoint_id: i for i, c in enumerate(mat.checkpoints)}
    item_by_id = {it.item_id: j for j, it in enumerate(mat.items)}

    assert set(ckpt_by_id) == {
        "EleutherAI/llama-synthetic-70m",
        "meta-llama/Llama-3.2-1B",
        "Qwen/Qwen2.5-1.5B",
        "mistralai/Mistral-7B-v0.3",
    }
    assert "mmlu_abstract_algebra:0" in item_by_id
    assert "gsm8k:0" in item_by_id

    # Missing items must have mask=False (4*12 - 2 = 46 observed)
    assert int(mat.mask.sum()) == 46
    qwen_idx = ckpt_by_id["Qwen/Qwen2.5-1.5B"]
    mistral_idx = ckpt_by_id["mistralai/Mistral-7B-v0.3"]
    assert not mat.mask[qwen_idx, item_by_id["mmlu_abstract_algebra:5"]]
    assert not mat.mask[mistral_idx, item_by_id["gsm8k:3"]]

    # Verify fingerprint extraction
    qwen_fp = mat.checkpoints[qwen_idx].fingerprint
    assert qwen_fp.model_family == "qwen"
    assert qwen_fp.quantization == "4bit"
    assert qwen_fp.num_fewshot == 5
    assert qwen_fp.harness_version == "lm-eval==0.4.4@abc1234"
    assert qwen_fp.parser_version == "none,strict-match"
    assert qwen_fp.prompt_template_hash != "unknown"
    assert qwen_fp.extra.get("dtype") == "float16"

    mistral_fp = mat.checkpoints[mistral_idx].fingerprint
    assert mistral_fp.model_family == "mistral"
    assert mistral_fp.quantization == "float16"
    assert mistral_fp.harness_version == "lm-eval==0.4.4@def5678"

    # Verify ItemMeta domain, subtask, prompt_hash
    aa_item = mat.items[item_by_id["mmlu_abstract_algebra:0"]]
    assert aa_item.domain == "mmlu"
    assert aa_item.subtask == "mmlu_abstract_algebra"
    assert aa_item.prompt_hash == "aa_hash_v1"

    # Default gsm8k filter priority chooses strict-match: doc_id=1 for llama-70m is 0
    llama70_idx = ckpt_by_id["EleutherAI/llama-synthetic-70m"]
    assert int(mat.responses[llama70_idx, item_by_id["gsm8k:1"]]) == 0

    # Explicit flexible-extract filter flips doc_id=1 for llama-70m to 1
    mat_flex = load_lm_eval_samples(FIXTURES_LM_EVAL, filter_name="flexible-extract")
    ckpt_flex = {c.checkpoint_id: i for i, c in enumerate(mat_flex.checkpoints)}
    item_flex = {it.item_id: j for j, it in enumerate(mat_flex.items)}
    llama70_flex = ckpt_flex["EleutherAI/llama-synthetic-70m"]
    assert int(mat_flex.responses[llama70_flex, item_flex["gsm8k:1"]]) == 1
    assert mat_flex.checkpoints[0].fingerprint.parser_version == "flexible-extract,none"


def test_lm_eval_custom_resolver_and_no_results_json(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "custom_ckpt"
    ckpt_dir.mkdir()
    sample_file = ckpt_dir / "samples_arc_challenge_2025-01-10T10-00-00.jsonl"
    sample_file.write_text(
        "\n".join(
            [
                '{"doc_id": 10, "acc": true, "filter": "none"}',
                '{"doc_id": 11, "acc": false, "filter": "none"}',
            ]
        ),
        encoding="utf-8",
    )
    mat = load_lm_eval_samples(
        ckpt_dir,
        domain_resolver={"arc_challenge": "science_reasoning"},
    )
    assert mat.n_checkpoints == 1
    assert mat.n_items == 2
    assert mat.checkpoints[0].checkpoint_id == "custom_ckpt"
    assert mat.checkpoints[0].fingerprint.harness_version == "unknown"
    assert mat.checkpoints[0].fingerprint.parser_version == "none"
    assert [it.item_id for it in mat.items] == ["arc_challenge:10", "arc_challenge:11"]
    assert all(it.domain == "science_reasoning" for it in mat.items)
    assert np.array_equal(mat.responses, np.array([[1, 0]], dtype=np.uint8))


def test_lm_eval_error_cases(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_lm_eval_samples(tmp_path / "does_not_exist")

    bad_dir = tmp_path / "bad_samples"
    bad_dir.mkdir()
    (bad_dir / "samples_gsm8k.jsonl").write_text('{"doc_id": 0, "other": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="metric_keys"):
        load_lm_eval_samples(bad_dir)

    with pytest.raises(ValueError, match="filter="):
        load_lm_eval_samples(FIXTURES_LM_EVAL, filter_name="nonexistent-filter")


def test_hf_records_to_eval_matrix_offline() -> None:
    records = [
        {
            "model": "meta-llama/Llama-3-8B",
            "doc_id": 0,
            "task": "mmlu_anatomy",
            "passed": 1,
            "precision": "bfloat16",
            "num_fewshot": 5,
        },
        {
            "model": "meta-llama/Llama-3-8B",
            "doc_id": 1,
            "task": "mmlu_anatomy",
            "passed": None,
            "precision": "bfloat16",
            "num_fewshot": 5,
        },
        {
            "model": "Qwen/Qwen2-7B",
            "doc_id": 0,
            "task": "gsm8k",
            "passed": True,
            "precision": "float16",
            "num_fewshot": 8,
        },
    ]
    mat = records_to_eval_matrix(records)
    assert mat.n_checkpoints == 2
    assert mat.n_items == 3
    assert [it.item_id for it in mat.items] == [
        "mmlu_anatomy:0",
        "mmlu_anatomy:1",
        "gsm8k:0",
    ]
    assert [it.domain for it in mat.items] == ["mmlu", "mmlu", "gsm8k"]
    assert np.array_equal(
        mat.mask,
        np.array([[True, False, False], [False, False, True]]),
    )
    assert mat.checkpoints[0].fingerprint.model_family == "llama"
    assert mat.checkpoints[0].fingerprint.quantization == "bfloat16"
    assert mat.checkpoints[0].fingerprint.num_fewshot == 5

    # Custom fingerprint extractor
    mat_custom = records_to_eval_matrix(
        records[:1],
        fingerprint_extractor=lambda r: EvalContextFingerprint(
            model_family="custom_fam",
            quantization=str(r["precision"]),
        ),
    )
    assert mat_custom.checkpoints[0].fingerprint.model_family == "custom_fam"

    # Rejects malformed binary value
    with pytest.raises(ValueError, match="binary score"):
        records_to_eval_matrix([{"model": "m1", "doc_id": 0, "task": "t", "passed": 0.4}])


def test_load_open_llm_leaderboard_missing_deps_and_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate missing optional HF packages
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match="catsieve\\[hf\\]"):
        load_open_llm_leaderboard()

    # Simulate mocked HF modules raising an offline/network error
    fake_datasets = types.ModuleType("datasets")
    fake_hf_hub = types.ModuleType("huggingface_hub")

    def _offline_load(*args: Any, **kwargs: Any) -> Any:
        raise OSError("Network unreachable")

    fake_datasets.load_dataset = _offline_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)

    with pytest.raises(RuntimeError, match="offline"):
        load_open_llm_leaderboard(tasks=("mmlu",))

    # Simulate mocked HF dataset happy path with max_checkpoints and checkpoint filtering
    sample_rows: dict[str, list[dict[str, Any]]] = {
        "mmlu": [
            {"model_name": "org/llama-a", "id": 0, "task": "mmlu_law", "acc": 1.0},
            {"model_name": "org/qwen-b", "id": 0, "task": "mmlu_law", "acc": 0.0},
            {"model_name": "org/mistral-c", "id": 0, "task": "mmlu_law", "acc": 1.0},
        ],
        "gsm8k": [
            {"model_name": "org/llama-a", "id": 1, "task": "gsm8k", "exact_match": 1},
            {"model_name": "org/qwen-b", "id": 1, "task": "gsm8k", "exact_match": None},
        ],
    }

    def _mock_load_dataset(
        repo_id: str,
        name: str | None = None,
        split: str = "train",
        token: str | None = None,
    ) -> list[dict[str, Any]]:
        assert repo_id == "HuggingFaceH4/open_llm_leaderboard"
        assert name in sample_rows
        return sample_rows[name]

    fake_datasets.load_dataset = _mock_load_dataset  # type: ignore[attr-defined]
    mat = load_open_llm_leaderboard(tasks=("mmlu", "gsm8k"), max_checkpoints=2)
    assert [c.checkpoint_id for c in mat.checkpoints] == ["org/llama-a", "org/qwen-b"]
    assert mat.n_items == 2
    # qwen-b has gsm8k:1 passed=None -> mask=False
    assert np.array_equal(mat.mask, np.array([[True, True], [True, False]]))
    assert np.array_equal(mat.responses, np.array([[1, 1], [0, 0]], dtype=np.uint8))
