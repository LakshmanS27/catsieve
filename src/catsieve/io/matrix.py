"""I/O helpers for EvalMatrix serialization and CSV/TSV tabular ingestion."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..types import CheckpointMeta, EvalContextFingerprint, EvalMatrix, ItemMeta

_MISSING_STRINGS = frozenset({"", "na", "n/a", "nan", "none", "null"})
_FINGERPRINT_FIELDS = frozenset(
    {
        "model_family",
        "quantization",
        "prompt_template_hash",
        "parser_version",
        "harness_version",
        "num_fewshot",
    }
)
_KNOWN_TASK_PREFIXES = (
    "mmlu_pro",
    "hendrycks_math",
    "minerva_math",
    "mmlu",
    "arc",
    "bbh",
    "truthfulqa",
    "gsm8k",
    "gpqa",
    "ifeval",
    "agieval",
    "hellaswag",
    "winogrande",
    "humaneval",
    "mbpp",
    "math",
)
_MODEL_FAMILY_PATTERNS: tuple[tuple[str, str], ...] = (
    ("codellama", "llama"),
    ("llama", "llama"),
    ("qwen", "qwen"),
    ("mixtral", "mixtral"),
    ("mistral", "mistral"),
    ("gemma", "gemma"),
    ("deepseek", "deepseek"),
    ("phi", "phi"),
    ("gpt", "gpt"),
    ("claude", "claude"),
    ("olmo", "olmo"),
    ("falcon", "falcon"),
    ("starcoder", "starcoder"),
    ("pythia", "pythia"),
    ("bloom", "bloom"),
    ("yi-", "yi"),
    ("/yi", "yi"),
    ("opt-", "opt"),
)
_VALID_DUPLICATE_POLICIES = frozenset({"error", "first", "last", "max", "min"})


def _parse_binary_score(value: Any, *, allow_missing: bool = False) -> int | None:
    """Parse a binary evaluation outcome (0/1 or bool) or return None if missing."""
    if value is None:
        if allow_missing:
            return None
        raise ValueError("Missing binary score value (None)")

    if isinstance(value, (bool, np.bool_)):
        return 1 if bool(value) else 0

    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in (0, 1):
            return iv
        raise ValueError(f"Expected binary score (0 or 1), got {value!r}")

    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if math.isnan(fv):
            if allow_missing:
                return None
            raise ValueError("Missing binary score value (NaN)")
        if not math.isfinite(fv):
            raise ValueError(f"Expected binary score (0 or 1), got {value!r}")
        if fv == 0.0:
            return 0
        if fv == 1.0:
            return 1
        raise ValueError(f"Expected binary score (0 or 1), got {value!r}")

    if isinstance(value, str):
        stripped = value.strip()
        lowered = stripped.lower()
        if lowered in _MISSING_STRINGS:
            if allow_missing:
                return None
            raise ValueError(f"Missing binary score value ({value!r})")
        if lowered in ("0", "0.0", "false"):
            return 0
        if lowered in ("1", "1.0", "true"):
            return 1
        try:
            fv = float(stripped)
        except ValueError as exc:
            raise ValueError(f"Expected binary score (0 or 1), got {value!r}") from exc
        if not math.isfinite(fv):
            raise ValueError(f"Expected binary score (0 or 1), got {value!r}")
        if fv == 0.0:
            return 0
        if fv == 1.0:
            return 1
        raise ValueError(f"Expected binary score (0 or 1), got {value!r}")

    raise ValueError(f"Expected binary score (0 or 1), got {value!r}")


def _infer_domain_from_task(task: str) -> str:
    """Infer a canonical benchmark domain from a task/subtask identifier."""
    cleaned = task.strip()
    if not cleaned:
        return "default"
    candidate = cleaned.removeprefix("leaderboard_")
    for prefix in _KNOWN_TASK_PREFIXES:
        if candidate == prefix or candidate.startswith(f"{prefix}_"):
            return prefix
    if "_" in candidate:
        return candidate.split("_", 1)[0]
    return candidate


def _infer_model_family(name: str) -> str:
    """Infer a model family tag from a checkpoint identifier or HF repo name."""
    lowered = name.lower()
    for needle, family in _MODEL_FAMILY_PATTERNS:
        if needle in lowered:
            return family
    return "unknown"


def _detect_delimiter(path: Path, delimiter: str | None) -> str:
    """Infer CSV vs TSV delimiter from explicit argument or file suffix."""
    if delimiter is not None:
        return delimiter
    if path.suffix.lower() in {".tsv", ".tab"}:
        return "\t"
    return ","


def _assemble_eval_matrix(
    checkpoints: list[CheckpointMeta],
    items: list[ItemMeta],
    observations: Iterable[tuple[int, int, int | None]],
    *,
    on_duplicate: str = "error",
) -> EvalMatrix:
    """Build a maskable EvalMatrix from indexed checkpoints, items, and observations."""
    if on_duplicate not in _VALID_DUPLICATE_POLICIES:
        raise ValueError(
            f"Unsupported on_duplicate policy {on_duplicate!r}; "
            f"expected one of {sorted(_VALID_DUPLICATE_POLICIES)}"
        )

    m = len(checkpoints)
    n = len(items)
    responses: NDArray[np.uint8] = np.zeros((m, n), dtype=np.uint8)
    mask: NDArray[np.bool_] = np.zeros((m, n), dtype=np.bool_)
    seen_pairs: set[tuple[int, int]] = set()

    for ckpt_idx, item_idx, score in observations:
        pair = (ckpt_idx, item_idx)
        if pair in seen_pairs:
            if on_duplicate == "error":
                raise ValueError(
                    f"Duplicate (checkpoint_id, item_id) pair: "
                    f"({checkpoints[ckpt_idx].checkpoint_id!r}, {items[item_idx].item_id!r})"
                )
            if on_duplicate == "first" or score is None:
                continue
            if not mask[ckpt_idx, item_idx] or on_duplicate == "last":
                responses[ckpt_idx, item_idx] = score
                mask[ckpt_idx, item_idx] = True
            elif on_duplicate == "max":
                responses[ckpt_idx, item_idx] = max(int(responses[ckpt_idx, item_idx]), score)
            elif on_duplicate == "min":
                responses[ckpt_idx, item_idx] = min(int(responses[ckpt_idx, item_idx]), score)
            continue

        seen_pairs.add(pair)
        if score is not None:
            responses[ckpt_idx, item_idx] = score
            mask[ckpt_idx, item_idx] = True

    return EvalMatrix(responses=responses, mask=mask, checkpoints=checkpoints, items=items)


def _normalize_fingerprint_col_map(
    fingerprint_cols: Sequence[str] | Mapping[str, str] | None,
    available_cols: Sequence[str],
) -> dict[str, str]:
    """Normalize fingerprint column specification into {csv_col: fingerprint_field}."""
    if fingerprint_cols is None:
        return {}
    if isinstance(fingerprint_cols, Mapping):
        mapping = {str(k): str(v) for k, v in fingerprint_cols.items()}
    else:
        mapping = {str(col): str(col) for col in fingerprint_cols}

    available_set = set(available_cols)
    missing = [col for col in mapping if col not in available_set]
    if missing:
        raise ValueError(f"Missing fingerprint column(s) in CSV/TSV: {missing}")
    return mapping


def _update_fingerprint_dict(
    fp_data: dict[str, Any],
    row: Mapping[str, str],
    col_map: Mapping[str, str],
) -> None:
    """Populate a mutable fingerprint dict from a row without overwriting set fields."""
    for csv_col, target_field in col_map.items():
        raw = row.get(csv_col, "").strip()
        if not raw:
            continue
        if target_field == "num_fewshot":
            if fp_data.get("num_fewshot") is None:
                try:
                    fp_data["num_fewshot"] = int(raw)
                except ValueError as exc:
                    raise ValueError(f"Invalid integer for num_fewshot: {raw!r}") from exc
        elif target_field in _FINGERPRINT_FIELDS:
            if fp_data.get(target_field, "unknown") == "unknown":
                fp_data[target_field] = raw
        else:
            extra = fp_data.setdefault("extra", {})
            extra.setdefault(target_field, raw)


def save_eval_matrix_npz(matrix: EvalMatrix, path: str | Path) -> None:
    """Save an EvalMatrix to compressed NPZ without Python object pickling.

    Metadata (checkpoints, items, fingerprints) is serialized as UTF-8 JSON bytes
    stored in a ``uint8`` array so the archive loads safely with ``allow_pickle=False``.
    """
    payload = {
        "format_version": 1,
        "checkpoints": [
            {
                "checkpoint_id": c.checkpoint_id,
                "fingerprint": c.fingerprint.to_dict(),
                "reported_score": c.reported_score,
                "metadata": c.metadata,
            }
            for c in matrix.checkpoints
        ],
        "items": [
            {
                "item_id": it.item_id,
                "domain": it.domain,
                "subtask": it.subtask,
                "prompt_hash": it.prompt_hash,
                "metadata": it.metadata,
            }
            for it in matrix.items
        ],
    }
    meta_bytes = np.frombuffer(json.dumps(payload).encode("utf-8"), dtype=np.uint8)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        np.savez_compressed(
            handle,
            responses=np.asarray(matrix.responses, dtype=np.uint8),
            mask=np.asarray(matrix.mask, dtype=np.bool_),
            metadata_utf8=meta_bytes,
        )


def load_eval_matrix_npz(path: str | Path) -> EvalMatrix:
    """Load an EvalMatrix from an NPZ archive created by ``save_eval_matrix_npz``."""
    src = Path(path)
    with np.load(src, allow_pickle=False) as archive:
        required = ("responses", "mask", "metadata_utf8")
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError(f"Invalid EvalMatrix NPZ archive {src}: missing {missing}")
        responses = np.array(archive["responses"], dtype=np.uint8)
        mask = np.array(archive["mask"], dtype=np.bool_)
        raw_bytes = np.asarray(archive["metadata_utf8"], dtype=np.uint8).tobytes()

    payload = json.loads(raw_bytes.decode("utf-8"))
    checkpoints = [
        CheckpointMeta(
            checkpoint_id=str(c["checkpoint_id"]),
            fingerprint=EvalContextFingerprint.from_dict(c.get("fingerprint", {})),
            reported_score=c.get("reported_score"),
            metadata=dict(c.get("metadata", {})),
        )
        for c in payload["checkpoints"]
    ]
    items = [
        ItemMeta(
            item_id=str(it["item_id"]),
            domain=str(it.get("domain", "default")),
            subtask=str(it.get("subtask", "default")),
            prompt_hash=it.get("prompt_hash"),
            metadata=dict(it.get("metadata", {})),
        )
        for it in payload["items"]
    ]
    return EvalMatrix(responses=responses, mask=mask, checkpoints=checkpoints, items=items)


def load_long_table_csv(
    path: str | Path,
    checkpoint_col: str = "checkpoint_id",
    item_col: str = "item_id",
    score_col: str = "passed",
    domain_col: str | None = "domain",
    subtask_col: str | None = "subtask",
    fingerprint_cols: Sequence[str] | Mapping[str, str] | None = None,
    *,
    delimiter: str | None = None,
    on_duplicate: str = "error",
) -> EvalMatrix:
    """Load a long-format CSV/TSV into a maskable EvalMatrix.

    Unobserved ``(checkpoint_id, item_id)`` pairs and empty/NA/NaN score cells
    remain masked out (``mask=False``) and are never silently imputed as ``0``.
    """
    src = Path(path)
    sep = _detect_delimiter(src, delimiter)

    with src.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=sep)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV/TSV file (missing header): {src}")

        fieldnames = list(reader.fieldnames)
        required = [checkpoint_col, item_col, score_col]
        missing_cols = [col for col in required if col not in fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required column(s) {missing_cols} in {src}")

        fp_col_map = _normalize_fingerprint_col_map(fingerprint_cols, fieldnames)
        has_domain = domain_col is not None and domain_col in fieldnames
        has_subtask = subtask_col is not None and subtask_col in fieldnames

        ckpt_index: dict[str, int] = {}
        ckpt_fp_dicts: list[dict[str, Any]] = []
        item_index: dict[str, int] = {}
        item_meta_dicts: list[dict[str, str]] = []
        observations: list[tuple[int, int, int | None]] = []

        for row_num, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Row {row_num} in {src} has extra unmapped columns")
            ckpt_id = (row.get(checkpoint_col) or "").strip()
            item_id = (row.get(item_col) or "").strip()
            if not ckpt_id:
                raise ValueError(f"Empty {checkpoint_col!r} at row {row_num} in {src}")
            if not item_id:
                raise ValueError(f"Empty {item_col!r} at row {row_num} in {src}")

            score = _parse_binary_score(row.get(score_col), allow_missing=True)

            if ckpt_id not in ckpt_index:
                ckpt_index[ckpt_id] = len(ckpt_fp_dicts)
                ckpt_fp_dicts.append({"model_family": _infer_model_family(ckpt_id)})
            c_idx = ckpt_index[ckpt_id]
            if fp_col_map:
                _update_fingerprint_dict(ckpt_fp_dicts[c_idx], row, fp_col_map)

            if item_id not in item_index:
                item_index[item_id] = len(item_meta_dicts)
                item_meta_dicts.append({"domain": "default", "subtask": "default"})
            i_idx = item_index[item_id]

            if has_domain and domain_col is not None:
                dom_val = (row.get(domain_col) or "").strip()
                if dom_val and item_meta_dicts[i_idx]["domain"] == "default":
                    item_meta_dicts[i_idx]["domain"] = dom_val
            if has_subtask and subtask_col is not None:
                sub_val = (row.get(subtask_col) or "").strip()
                if sub_val and item_meta_dicts[i_idx]["subtask"] == "default":
                    item_meta_dicts[i_idx]["subtask"] = sub_val

            observations.append((c_idx, i_idx, score))

    checkpoints = [
        CheckpointMeta(
            checkpoint_id=cid,
            fingerprint=EvalContextFingerprint.from_dict(ckpt_fp_dicts[idx]),
        )
        for cid, idx in ckpt_index.items()
    ]
    items = [
        ItemMeta(
            item_id=iid,
            domain=item_meta_dicts[idx]["domain"],
            subtask=item_meta_dicts[idx]["subtask"],
        )
        for iid, idx in item_index.items()
    ]
    return _assemble_eval_matrix(checkpoints, items, observations, on_duplicate=on_duplicate)


def _resolve_item_domain_subtask(
    item_id: str,
    domain_map: Mapping[str, str | tuple[str, str]]
    | Callable[[str], str | tuple[str, str]]
    | None,
) -> tuple[str, str]:
    """Resolve (domain, subtask) for a wide-matrix column name."""
    if domain_map is None:
        return "default", "default"
    spec = domain_map(item_id) if callable(domain_map) else domain_map.get(item_id, "default")
    if isinstance(spec, tuple):
        if len(spec) != 2:
            raise ValueError(f"Expected (domain, subtask) tuple for {item_id!r}, got {spec!r}")
        return str(spec[0]) or "default", str(spec[1]) or "default"
    return str(spec) or "default", "default"


def load_wide_matrix_csv(
    path: str | Path,
    checkpoint_col: str = "checkpoint_id",
    domain_map: Mapping[str, str | tuple[str, str]]
    | Callable[[str], str | tuple[str, str]]
    | None = None,
    *,
    delimiter: str | None = None,
) -> EvalMatrix:
    """Load a wide binary CSV/TSV matrix where empty/NaN/NA cells map to ``mask=False``."""
    src = Path(path)
    sep = _detect_delimiter(src, delimiter)

    with src.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter=sep)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Empty CSV/TSV file (missing header): {src}") from exc

        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate column names in wide matrix header: {src}")
        if checkpoint_col not in header:
            raise ValueError(f"Missing checkpoint column {checkpoint_col!r} in {src}")

        ckpt_col_idx = header.index(checkpoint_col)
        item_col_indices = [idx for idx in range(len(header)) if idx != ckpt_col_idx]
        item_ids = [header[idx].strip() for idx in item_col_indices]
        if any(not iid for iid in item_ids):
            raise ValueError(f"Blank item_id column name in wide matrix header: {src}")

        items = []
        for iid in item_ids:
            dom, sub = _resolve_item_domain_subtask(iid, domain_map)
            items.append(ItemMeta(item_id=iid, domain=dom, subtask=sub))

        checkpoints: list[CheckpointMeta] = []
        seen_ckpts: set[str] = set()
        response_rows: list[list[int]] = []
        mask_rows: list[list[bool]] = []

        for row_num, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"Row {row_num} in {src} has {len(row)} columns, expected {len(header)}"
                )
            ckpt_id = row[ckpt_col_idx].strip()
            if not ckpt_id:
                raise ValueError(f"Empty {checkpoint_col!r} at row {row_num} in {src}")
            if ckpt_id in seen_ckpts:
                raise ValueError(f"Duplicate checkpoint_id {ckpt_id!r} at row {row_num} in {src}")
            seen_ckpts.add(ckpt_id)

            checkpoints.append(
                CheckpointMeta(
                    checkpoint_id=ckpt_id,
                    fingerprint=EvalContextFingerprint(model_family=_infer_model_family(ckpt_id)),
                )
            )
            resp_row: list[int] = []
            mask_row: list[bool] = []
            for col_idx in item_col_indices:
                score = _parse_binary_score(row[col_idx], allow_missing=True)
                if score is None:
                    resp_row.append(0)
                    mask_row.append(False)
                else:
                    resp_row.append(score)
                    mask_row.append(True)
            response_rows.append(resp_row)
            mask_rows.append(mask_row)

    n_items = len(items)
    n_ckpts = len(checkpoints)
    if n_ckpts == 0:
        responses = np.zeros((0, n_items), dtype=np.uint8)
        mask = np.zeros((0, n_items), dtype=np.bool_)
    else:
        responses = np.asarray(response_rows, dtype=np.uint8)
        mask = np.asarray(mask_rows, dtype=np.bool_)

    return EvalMatrix(responses=responses, mask=mask, checkpoints=checkpoints, items=items)
