"""Ingestion for Hugging Face Open LLM Leaderboard per-sample evaluation records."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from ..types import CheckpointMeta, EvalContextFingerprint, EvalMatrix, ItemMeta
from .matrix import (
    _assemble_eval_matrix,
    _infer_domain_from_task,
    _infer_model_family,
    _parse_binary_score,
)


def _default_record_fingerprint(
    record: Mapping[str, Any],
    checkpoint_id: str,
) -> EvalContextFingerprint:
    """Construct a best-effort EvalContextFingerprint from a leaderboard record."""
    raw_family = record.get("model_family")
    model_family = (
        str(raw_family).strip()
        if raw_family is not None and str(raw_family).strip()
        else _infer_model_family(checkpoint_id)
    )
    quantization = str(
        record.get("quantization")
        or record.get("precision")
        or record.get("dtype")
        or "unknown"
    )
    prompt_hash = str(record.get("prompt_template_hash") or "unknown")
    parser_ver = str(record.get("parser_version") or record.get("filter") or "unknown")
    harness_ver = str(record.get("harness_version") or "unknown")
    raw_fewshot = record.get("num_fewshot")
    num_fewshot = int(raw_fewshot) if raw_fewshot is not None and raw_fewshot != "" else None

    extra: dict[str, str] = {}
    for key in ("revision", "model_sha", "source"):
        val = record.get(key)
        if val is not None and str(val).strip():
            extra[key] = str(val).strip()

    return EvalContextFingerprint(
        model_family=model_family,
        quantization=quantization,
        prompt_template_hash=prompt_hash,
        parser_version=parser_ver,
        harness_version=harness_ver,
        num_fewshot=num_fewshot,
        extra=extra,
    )


def records_to_eval_matrix(
    records: Iterable[Mapping[str, Any]],
    checkpoint_col: str = "model",
    item_id_col: str = "doc_id",
    task_col: str | None = "task",
    passed_col: str = "passed",
    fingerprint_extractor: Callable[[Mapping[str, Any]], EvalContextFingerprint] | None = None,
    *,
    domain_col: str | None = "domain",
    on_duplicate: str = "error",
) -> EvalMatrix:
    """Normalize an iterable of per-sample dict records into a maskable EvalMatrix.

    Unobserved ``(checkpoint, item)`` pairs and missing/NA scores remain masked out
    (``mask=False``). Item identifiers are formatted as ``{task}:{doc_id}`` when
    ``task_col`` is present and not already prefixed.
    """
    ckpt_index: dict[str, int] = {}
    checkpoints: list[CheckpointMeta] = []
    item_index: dict[str, int] = {}
    items: list[ItemMeta] = []
    observations: list[tuple[int, int, int | None]] = []

    for idx, record in enumerate(records):
        if checkpoint_col not in record or record[checkpoint_col] is None:
            raise ValueError(f"Record {idx} missing checkpoint column {checkpoint_col!r}")
        ckpt_id = str(record[checkpoint_col]).strip()
        if not ckpt_id:
            raise ValueError(f"Record {idx} has empty {checkpoint_col!r}")

        if item_id_col not in record or record[item_id_col] is None:
            raise ValueError(f"Record {idx} missing item column {item_id_col!r}")
        raw_item_id = str(record[item_id_col]).strip()
        if not raw_item_id:
            raise ValueError(f"Record {idx} has empty {item_id_col!r}")

        if passed_col not in record:
            raise ValueError(f"Record {idx} missing score column {passed_col!r}")
        score = _parse_binary_score(record[passed_col], allow_missing=True)

        task_val = record.get(task_col) if task_col is not None else None
        task_str = str(task_val).strip() if task_val is not None else ""
        if task_str:
            item_id = (
                raw_item_id
                if raw_item_id.startswith(f"{task_str}:")
                else f"{task_str}:{raw_item_id}"
            )
            subtask = task_str
            inferred_domain = _infer_domain_from_task(task_str)
        else:
            item_id = raw_item_id
            subtask = str(record.get("subtask") or "default").strip() or "default"
            inferred_domain = "default"

        dom_val = record.get(domain_col) if domain_col is not None else None
        dom_str = str(dom_val).strip() if dom_val is not None else ""
        domain = dom_str or inferred_domain

        if ckpt_id not in ckpt_index:
            ckpt_index[ckpt_id] = len(checkpoints)
            fp = (
                fingerprint_extractor(record)
                if fingerprint_extractor is not None
                else _default_record_fingerprint(record, ckpt_id)
            )
            checkpoints.append(CheckpointMeta(checkpoint_id=ckpt_id, fingerprint=fp))

        if item_id not in item_index:
            item_index[item_id] = len(items)
            prompt_hash_raw = record.get("prompt_hash")
            items.append(
                ItemMeta(
                    item_id=item_id,
                    domain=domain,
                    subtask=subtask,
                    prompt_hash=str(prompt_hash_raw) if prompt_hash_raw else None,
                )
            )

        observations.append((ckpt_index[ckpt_id], item_index[item_id], score))

    return _assemble_eval_matrix(checkpoints, items, observations, on_duplicate=on_duplicate)


def _first_present(record: Mapping[str, Any], candidates: Sequence[str]) -> Any:
    for key in candidates:
        if key in record and record[key] is not None:
            return record[key]
    return None


def _normalize_hf_row(row: Mapping[str, Any], default_task: str) -> dict[str, Any]:
    """Map heterogeneous HF leaderboard detail row columns to canonical keys."""
    model = _first_present(row, ("model", "model_name", "checkpoint_id", "fullname"))
    doc_id = _first_present(row, ("doc_id", "id", "example_id"))
    task = _first_present(row, ("task", "subtask")) or default_task

    score_keys = ("passed", "exact_match", "acc", "acc_norm", "score")
    score_key = next((k for k in score_keys if k in row and row[k] is not None), None)
    if score_key is None:
        score_key = next((k for k in score_keys if k in row), None)

    if model is None or doc_id is None or score_key is None:
        raise ValueError(
            "Hugging Face record does not contain per-sample item fields "
            "(expected model, doc_id, and a binary score such as passed/acc/exact_match)."
        )

    normalized = dict(row)
    normalized["model"] = model
    normalized["doc_id"] = doc_id
    normalized["task"] = task
    normalized["passed"] = row[score_key]
    return normalized


def load_open_llm_leaderboard(
    repo_id: str = "HuggingFaceH4/open_llm_leaderboard",
    tasks: Sequence[str] = ("mmlu", "gsm8k"),
    checkpoints: Sequence[str] | None = None,
    max_checkpoints: int = 30,
    token: str | None = None,
) -> EvalMatrix:
    """Load per-sample Open LLM Leaderboard records from Hugging Face Hub.

    Requires optional ``datasets`` and ``huggingface-hub`` packages (lazy-imported).
    """
    if not tasks:
        raise ValueError("tasks must contain at least one task name")
    if max_checkpoints <= 0:
        raise ValueError("max_checkpoints must be positive")

    try:
        datasets_mod = importlib.import_module("datasets")
        importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise ImportError(
            "load_open_llm_leaderboard requires optional dependencies 'datasets' and "
            "'huggingface-hub'. Install them with: pip install 'catsieve[hf]'"
        ) from exc

    allowed_ckpts = set(checkpoints) if checkpoints is not None else None
    seen_ckpts: list[str] = []
    seen_ckpt_set: set[str] = set()
    normalized_records: list[dict[str, Any]] = []

    for task in tasks:
        try:
            try:
                ds = datasets_mod.load_dataset(repo_id, task, split="train", token=token)
            except ValueError:
                ds = datasets_mod.load_dataset(repo_id, split="train", token=token)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load dataset {repo_id!r} for task {task!r} from Hugging Face Hub. "
                "Verify network connectivity (not offline), repo_id, task name, and token."
            ) from exc

        for row in ds:
            row_task = row.get("task") or row.get("subtask")
            if row_task is not None and str(row_task) != task and not str(row_task).startswith(
                f"{task}_"
            ):
                continue
            norm = _normalize_hf_row(row, default_task=task)
            ckpt_id = str(norm["model"]).strip()
            if allowed_ckpts is not None and ckpt_id not in allowed_ckpts:
                continue
            if ckpt_id not in seen_ckpt_set:
                if len(seen_ckpts) >= max_checkpoints:
                    continue
                seen_ckpt_set.add(ckpt_id)
                seen_ckpts.append(ckpt_id)
            normalized_records.append(norm)

    if not normalized_records:
        raise ValueError(
            f"No matching per-sample records found in {repo_id!r} for tasks={tuple(tasks)!r}"
        )

    return records_to_eval_matrix(normalized_records)


def load_open_llm_leaderboard_details(
    author: str = "open-llm-leaderboard-old",
    tasks: Sequence[str] = (
        "harness_gsm8k_5",
        "harness_hendrycksTest-abstract_algebra_5",
        "harness_hendrycksTest-college_mathematics_5",
    ),
    checkpoints: Sequence[str] | None = None,
    max_checkpoints: int = 25,
    split: str = "latest",
    token: str | None = None,
) -> EvalMatrix:
    """Load per-sample item logs from per-model ``details_*`` Open LLM Leaderboard repos.

    Supports Hugging Face Hub detail repositories such as
    ``open-llm-leaderboard-old/details_<org>__<model>`` where each task is stored
    as a dataset config (e.g. ``harness_gsm8k_5``).
    """
    if not tasks:
        raise ValueError("tasks must contain at least one task config name")
    if max_checkpoints <= 0:
        raise ValueError("max_checkpoints must be positive")

    try:
        datasets_mod = importlib.import_module("datasets")
        hf_mod = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise ImportError(
            "load_open_llm_leaderboard_details requires optional dependencies 'datasets' and "
            "'huggingface-hub'. Install them with: pip install 'catsieve[hf]'"
        ) from exc

    api = hf_mod.HfApi(token=token)
    if checkpoints is not None:
        repo_ids = [
            ckpt if "/" in ckpt else f"{author}/details_{ckpt.replace('/', '__')}"
            for ckpt in checkpoints
        ][:max_checkpoints]
    else:
        try:
            discovered = list(
                api.list_datasets(
                    author=author,
                    search="details_",
                    limit=max_checkpoints * 4,
                )
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to list detail datasets under {author!r} on Hugging Face Hub."
            ) from exc
        repo_ids = [d.id for d in discovered if "/details_" in d.id]

    normalized_records: list[dict[str, Any]] = []
    loaded_ckpts = 0
    for ds_id in repo_ids:
        if loaded_ckpts >= max_checkpoints:
            break
        ckpt_name = ds_id.split("/details_", 1)[-1].replace("__", "/")
        ckpt_records: list[dict[str, Any]] = []
        for task_cfg in tasks:
            try:
                ds = datasets_mod.load_dataset(ds_id, task_cfg, split=split, token=token)
            except Exception:
                continue

            domain = "gsm8k" if "gsm8k" in task_cfg else (
                "mmlu" if "hendrycksTest" in task_cfg or "mmlu" in task_cfg else task_cfg
            )
            for row_idx, row in enumerate(ds):
                score_val = _first_present(row, ("acc", "acc_norm", "exact_match", "passed"))
                if score_val is None:
                    continue
                hashes = row.get("hashes")
                prompt_hash = "unknown"
                if isinstance(hashes, Mapping):
                    raw_hash = hashes.get("prompt_hash") or hashes.get("doc_hash")
                    prompt_hash = str(raw_hash or "unknown")
                ckpt_records.append(
                    {
                        "model": ckpt_name,
                        "doc_id": row.get("doc_id", row_idx),
                        "task": task_cfg,
                        "domain": domain,
                        "passed": int(bool(score_val))
                        if isinstance(score_val, bool)
                        else score_val,
                        "num_fewshot": row.get("num_effective_few_shots"),
                        "prompt_template_hash": prompt_hash,
                        "source": ds_id,
                    }
                )
        if ckpt_records:
            normalized_records.extend(ckpt_records)
            loaded_ckpts += 1

    if not normalized_records:
        raise ValueError(
            f"No matching per-sample records loaded from {author!r} for tasks={tuple(tasks)!r}"
        )

    return records_to_eval_matrix(normalized_records)
