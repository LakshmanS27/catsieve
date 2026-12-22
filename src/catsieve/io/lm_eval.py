"""Ingestion for EleutherAI lm-evaluation-harness (--log_samples) outputs."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..types import CheckpointMeta, EvalContextFingerprint, EvalMatrix, ItemMeta
from .matrix import (
    _assemble_eval_matrix,
    _infer_domain_from_task,
    _infer_model_family,
    _parse_binary_score,
)

_TIMESTAMP_SUFFIX_RE = re.compile(
    r"_\d{4}-\d{2}-\d{2}T\d{2}[-:]\d{2}[-:]\d{2}(?:\.\d+)?$"
)
_FILTER_PRIORITY: tuple[str, ...] = ("strict-match", "none", "flexible-extract")


@dataclass
class _CheckpointSource:
    """Resolved sample and results files belonging to one checkpoint."""

    default_id: str
    sample_files: list[Path] = field(default_factory=list)
    results_files: list[Path] = field(default_factory=list)


def _find_sample_files_in_dir(directory: Path) -> list[Path]:
    """Return sorted ``samples_*.jsonl`` files directly inside ``directory``."""
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.name.startswith("samples_") and p.suffix == ".jsonl"
    )


def _find_results_files_in_dir(directory: Path) -> list[Path]:
    """Return sorted ``results*.json`` files directly inside ``directory``."""
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and p.suffix == ".json"
        and (p.name == "results.json" or p.name.startswith("results_"))
    )


def _collect_checkpoint_sources(
    paths_or_dirs: (
        str | Path | Sequence[str | Path] | Mapping[str, str | Path | Sequence[str | Path]]
    ),
) -> list[_CheckpointSource]:
    """Resolve input files, directories, or explicit checkpoint mapping into sources."""
    if isinstance(paths_or_dirs, Mapping):
        sources: list[_CheckpointSource] = []
        for ckpt_id, target in paths_or_dirs.items():
            sub_targets = [target] if isinstance(target, (str, Path)) else list(target)
            sample_files: list[Path] = []
            results_files: list[Path] = []
            for item in sub_targets:
                p = Path(item)
                if not p.exists():
                    raise FileNotFoundError(f"Path does not exist: {p}")
                if p.is_file():
                    sample_files.append(p)
                    for rf in _find_results_files_in_dir(p.parent):
                        if rf not in results_files:
                            results_files.append(rf)
                elif p.is_dir():
                    found_samples = sorted(p.rglob("samples_*.jsonl"))
                    if not found_samples:
                        raise FileNotFoundError(f"No samples_*.jsonl files found under {p}")
                    sample_files.extend(found_samples)
                    for rf in sorted(p.rglob("results*.json")):
                        if (rf.name == "results.json" or rf.name.startswith("results_")) and (
                            rf not in results_files
                        ):
                            results_files.append(rf)
            if not sample_files:
                raise FileNotFoundError(f"No sample files found for checkpoint {ckpt_id!r}")
            sources.append(
                _CheckpointSource(
                    default_id=str(ckpt_id),
                    sample_files=sorted(dict.fromkeys(sample_files)),
                    results_files=sorted(dict.fromkeys(results_files)),
                )
            )
        return sources

    items = [paths_or_dirs] if isinstance(paths_or_dirs, (str, Path)) else list(paths_or_dirs)
    if not items:
        raise ValueError("paths_or_dirs must not be empty")

    dir_groups: dict[Path, _CheckpointSource] = {}
    ordered_dirs: list[Path] = []

    def _register_dir(directory: Path) -> _CheckpointSource:
        resolved = directory.resolve()
        if resolved not in dir_groups:
            dir_groups[resolved] = _CheckpointSource(
                default_id=directory.name or str(directory),
                results_files=_find_results_files_in_dir(directory),
            )
            ordered_dirs.append(resolved)
        return dir_groups[resolved]

    for entry in items:
        p = Path(entry)
        if not p.exists():
            raise FileNotFoundError(f"Path does not exist: {p}")
        if p.is_file():
            src = _register_dir(p.parent)
            if p not in src.sample_files:
                src.sample_files.append(p)
        elif p.is_dir():
            direct_samples = _find_sample_files_in_dir(p)
            if direct_samples:
                src = _register_dir(p)
                for sf in direct_samples:
                    if sf not in src.sample_files:
                        src.sample_files.append(sf)
            else:
                nested = sorted(p.rglob("samples_*.jsonl"))
                if not nested:
                    raise FileNotFoundError(f"No samples_*.jsonl files found under {p}")
                for sf in nested:
                    src = _register_dir(sf.parent)
                    if sf not in src.sample_files:
                        src.sample_files.append(sf)

    return [dir_groups[d] for d in ordered_dirs]


def _load_merged_results(results_files: Sequence[Path]) -> dict[str, Any]:
    """Load and merge one or more lm-eval ``results_*.json`` payloads."""
    merged: dict[str, Any] = {
        "results": {},
        "configs": {},
        "n-fewshot": {},
        "task_hashes": {},
    }
    for rf in results_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        for dict_key in ("results", "configs", "n-fewshot", "task_hashes", "versions"):
            val = data.get(dict_key)
            if isinstance(val, dict):
                merged.setdefault(dict_key, {}).update(val)
        for scalar_key in (
            "checkpoint_id",
            "model_name",
            "model_name_sanitized",
            "model_source",
            "model_args",
            "lm_eval_version",
            "git_hash",
        ):
            if scalar_key in data and data[scalar_key] not in (None, ""):
                merged[scalar_key] = data[scalar_key]
    return merged


def _infer_task_name(sample_file: Path, known_tasks: Sequence[str]) -> str:
    """Extract task name from a ``samples_{task}_{timestamp}.jsonl`` filename."""
    stem = sample_file.stem
    if stem.startswith("samples_"):
        stem = stem[len("samples_") :]

    matching = [t for t in known_tasks if stem == t or stem.startswith(f"{t}_")]
    if matching:
        return max(matching, key=len)

    stripped = _TIMESTAMP_SUFFIX_RE.sub("", stem)
    return stripped or sample_file.stem


def _parse_model_args(model_args: Any) -> dict[str, str]:
    """Parse lm-eval ``model_args`` string or mapping into key-value pairs."""
    if isinstance(model_args, Mapping):
        return {str(k).strip(): str(v).strip() for k, v in model_args.items()}
    if not isinstance(model_args, str) or not model_args.strip():
        return {}
    parsed: dict[str, str] = {}
    for part in model_args.split(","):
        piece = part.strip()
        if not piece or "=" not in piece:
            continue
        key, value = piece.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


def _is_truthy_arg(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes"}


def _extract_quantization(parsed_args: Mapping[str, str]) -> str:
    """Extract quantization or dtype identifier from parsed ``model_args``."""
    if _is_truthy_arg(parsed_args.get("load_in_4bit")):
        return "4bit"
    if _is_truthy_arg(parsed_args.get("load_in_8bit")):
        return "8bit"
    for key in ("quantization", "quant_method", "quantize"):
        val = parsed_args.get(key)
        if val and val.lower() not in {"none", "false"}:
            return val
    for flag in ("gptq", "awq", "fp8"):
        if _is_truthy_arg(parsed_args.get(flag)):
            return flag
    for dtype_key in ("dtype", "torch_dtype"):
        val = parsed_args.get(dtype_key)
        if val and val.lower() not in {"none", "auto"}:
            return val
    return "unknown"


def _extract_num_fewshot(
    results_data: Mapping[str, Any],
    tasks: Sequence[str],
) -> tuple[int | None, str | None]:
    """Extract uniform num_fewshot if consistent across tasks, else per-task JSON."""
    n_fewshot_map = results_data.get("n-fewshot")
    configs_map = results_data.get("configs")
    per_task: dict[str, int] = {}

    for task in tasks:
        raw_val: Any = None
        if isinstance(n_fewshot_map, Mapping) and task in n_fewshot_map:
            raw_val = n_fewshot_map[task]
        elif isinstance(configs_map, Mapping) and isinstance(configs_map.get(task), Mapping):
            raw_val = configs_map[task].get("num_fewshot")
        if raw_val is not None:
            per_task[task] = int(raw_val)

    if not per_task:
        return None, None
    unique_vals = set(per_task.values())
    if len(unique_vals) == 1:
        return next(iter(unique_vals)), None
    return None, json.dumps(per_task, sort_keys=True)


def _extract_prompt_template_hash(
    task_hashes: Mapping[str, Any],
    tasks: Sequence[str],
) -> str:
    """Summarize ``task_hashes`` for loaded tasks into a deterministic hash string."""
    relevant = {t: str(task_hashes[t]) for t in tasks if t in task_hashes and task_hashes[t]}
    if not relevant:
        return "unknown"
    unique_hashes = set(relevant.values())
    if len(unique_hashes) == 1:
        return next(iter(unique_hashes))
    digest = hashlib.sha256(json.dumps(relevant, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:16]


def _select_filter_rows(
    rows: list[dict[str, Any]],
    *,
    filter_name: str | Mapping[str, str] | None,
    task: str,
    sample_file: Path,
) -> tuple[list[dict[str, Any]], str | None, bool]:
    """Select sample rows for a single filter when multiple filters exist per doc_id.

    Returns ``(selected_rows, chosen_filter, matched_explicit_filter)``.
    """
    distinct_filters: list[str] = []
    for r in rows:
        flt = r.get("filter")
        if flt is not None:
            flt_str = str(flt)
            if flt_str not in distinct_filters:
                distinct_filters.append(flt_str)

    target_filter: str | None = (
        filter_name.get(task) if isinstance(filter_name, Mapping) else filter_name
    )

    if target_filter is not None:
        filtered = [r for r in rows if r.get("filter") == target_filter]
        if filtered:
            return filtered, target_filter, True
        if len(distinct_filters) == 1 and not isinstance(filter_name, Mapping):
            return rows, distinct_filters[0], False
        if rows:
            raise ValueError(
                f"No rows with filter={target_filter!r} found for task {task!r} in {sample_file}"
            )
        return [], target_filter, False

    if len(distinct_filters) <= 1:
        chosen = distinct_filters[0] if distinct_filters else None
        return rows, chosen, False

    chosen = next(
        (cand for cand in _FILTER_PRIORITY if cand in distinct_filters),
        distinct_filters[0],
    )
    return [r for r in rows if str(r.get("filter", "")) == chosen], chosen, False


def _extract_sample_metric(
    row: Mapping[str, Any],
    metric_keys: Sequence[str],
    *,
    sample_file: Path,
    line_num: int,
) -> tuple[str, int | None]:
    """Extract the first matching binary metric from an lm-eval sample JSON object."""
    nested_metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else None
    for key in metric_keys:
        if key in row and row[key] is not None:
            return key, _parse_binary_score(row[key], allow_missing=True)
        if nested_metrics is not None and key in nested_metrics and nested_metrics[key] is not None:
            return key, _parse_binary_score(nested_metrics[key], allow_missing=True)

    raise ValueError(
        f"None of metric_keys={tuple(metric_keys)} found at {sample_file}:{line_num}"
    )


def _compute_reported_score(
    results_data: Mapping[str, Any],
    task_metric_choices: Mapping[str, tuple[str, str | None]],
) -> float | None:
    """Compute unweighted mean reported score across loaded tasks when available."""
    results_map = results_data.get("results")
    if not isinstance(results_map, Mapping) or not task_metric_choices:
        return None

    scores: list[float] = []
    for task, (metric_key, flt) in task_metric_choices.items():
        task_res = results_map.get(task)
        if not isinstance(task_res, Mapping):
            continue
        candidate_keys = []
        if flt is not None:
            candidate_keys.append(f"{metric_key},{flt}")
        candidate_keys.extend([metric_key, f"{metric_key},none"])
        for ck in candidate_keys:
            val = task_res.get(ck)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scores.append(float(val))
                break
    if not scores:
        return None
    return float(sum(scores) / len(scores))


def _resolve_checkpoint_ids(
    sources: Sequence[_CheckpointSource],
    results_list: Sequence[Mapping[str, Any]],
    *,
    explicit_ids: bool,
) -> list[str]:
    """Pick unique, readable checkpoint identifiers across all loaded checkpoints."""
    if explicit_ids:
        return [s.default_id for s in sources]

    explicit_from_results = [r.get("checkpoint_id") for r in results_list]
    if all(isinstance(x, str) and x.strip() for x in explicit_from_results) and len(
        set(explicit_from_results)
    ) == len(sources):
        return [str(x).strip() for x in explicit_from_results]

    model_names = [r.get("model_name") for r in results_list]
    if all(isinstance(x, str) and x.strip() for x in model_names) and len(set(model_names)) == len(
        sources
    ):
        return [str(x).strip() for x in model_names]

    dir_ids = [s.default_id for s in sources]
    if len(set(dir_ids)) == len(sources):
        return dir_ids

    return [f"{s.default_id}#{idx}" for idx, s in enumerate(sources)]


def _resolve_domain(
    task: str,
    domain_resolver: Callable[[str], str] | Mapping[str, str] | None,
) -> str:
    """Resolve benchmark domain for an lm-eval task."""
    if domain_resolver is None:
        return _infer_domain_from_task(task)
    if callable(domain_resolver):
        return str(domain_resolver(task)) or "default"
    return str(domain_resolver.get(task, _infer_domain_from_task(task))) or "default"


def load_lm_eval_samples(
    paths_or_dirs: (
        str | Path | Sequence[str | Path] | Mapping[str, str | Path | Sequence[str | Path]]
    ),
    metric_keys: Sequence[str] = ("exact_match", "acc", "acc_norm", "bypass"),
    domain_resolver: Callable[[str], str] | Mapping[str, str] | None = None,
    *,
    filter_name: str | Mapping[str, str] | None = None,
) -> EvalMatrix:
    """Load EleutherAI ``lm-eval-harness`` per-sample JSONL outputs into an EvalMatrix.

    Reads ``samples_*.jsonl`` and optional paired ``results_*.json`` metadata across
    checkpoints or directories. Item identifiers follow ``{task}:{doc_id}``, and
    unobserved checkpoint-item pairs remain masked out (``mask=False``).
    """
    if not metric_keys:
        raise ValueError("metric_keys must contain at least one metric name")

    explicit_ids = isinstance(paths_or_dirs, Mapping)
    sources = _collect_checkpoint_sources(paths_or_dirs)
    results_list = [_load_merged_results(src.results_files) for src in sources]
    checkpoint_ids = _resolve_checkpoint_ids(sources, results_list, explicit_ids=explicit_ids)

    item_index: dict[str, int] = {}
    items: list[ItemMeta] = []
    checkpoints: list[CheckpointMeta] = []
    observations: list[tuple[int, int, int | None]] = []
    explicit_filter_matched = False

    for ckpt_idx, (src, res_data, ckpt_id) in enumerate(
        zip(sources, results_list, checkpoint_ids, strict=True)
    ):
        known_tasks = list(
            {
                *res_data.get("results", {}).keys(),
                *res_data.get("configs", {}).keys(),
            }
        )
        task_hashes = res_data.get("task_hashes", {})
        if not isinstance(task_hashes, Mapping):
            task_hashes = {}

        loaded_tasks: list[str] = []
        observed_filters: set[str] = set()
        task_metric_choices: dict[str, tuple[str, str | None]] = {}

        for sample_file in src.sample_files:
            raw_rows: list[tuple[int, dict[str, Any]]] = []
            with sample_file.open("r", encoding="utf-8") as handle:
                for line_num, line in enumerate(handle, start=1):
                    text = line.strip()
                    if not text:
                        continue
                    obj = json.loads(text)
                    if not isinstance(obj, dict):
                        raise ValueError(f"Expected JSON object at {sample_file}:{line_num}")
                    raw_rows.append((line_num, obj))

            if not raw_rows:
                continue

            first_task = raw_rows[0][1].get("task")
            task = str(first_task) if first_task else _infer_task_name(sample_file, known_tasks)
            if task not in loaded_tasks:
                loaded_tasks.append(task)

            selected_rows, chosen_filter, matched_explicit = _select_filter_rows(
                [r for _, r in raw_rows],
                filter_name=filter_name,
                task=task,
                sample_file=sample_file,
            )
            explicit_filter_matched = explicit_filter_matched or matched_explicit
            if chosen_filter:
                observed_filters.add(chosen_filter)

            domain = _resolve_domain(task, domain_resolver)
            prompt_hash_raw = task_hashes.get(task)
            prompt_hash = str(prompt_hash_raw) if prompt_hash_raw else None

            # Map line numbers back only for error reporting on selected rows.
            line_lookup = {id(obj): ln for ln, obj in raw_rows}
            for row in selected_rows:
                if "doc_id" not in row or row["doc_id"] is None:
                    raise ValueError(
                        f"Missing 'doc_id' at {sample_file}:{line_lookup.get(id(row), '?')}"
                    )
                item_id = f"{task}:{row['doc_id']}"
                used_metric, score = _extract_sample_metric(
                    row,
                    metric_keys,
                    sample_file=sample_file,
                    line_num=line_lookup.get(id(row), 0),
                )
                task_metric_choices.setdefault(task, (used_metric, chosen_filter))

                if item_id not in item_index:
                    item_index[item_id] = len(items)
                    items.append(
                        ItemMeta(
                            item_id=item_id,
                            domain=domain,
                            subtask=task,
                            prompt_hash=prompt_hash,
                        )
                    )
                observations.append((ckpt_idx, item_index[item_id], score))

        model_name = str(res_data.get("model_name") or ckpt_id)
        parsed_args = _parse_model_args(res_data.get("model_args"))
        pretrained_name = parsed_args.get("pretrained", "")
        model_family = _infer_model_family(f"{model_name} {pretrained_name}")
        quantization = _extract_quantization(parsed_args)

        lm_eval_ver = res_data.get("lm_eval_version")
        git_hash = res_data.get("git_hash")
        if lm_eval_ver and git_hash:
            harness_version = f"lm-eval=={lm_eval_ver}@{git_hash}"
        elif lm_eval_ver:
            harness_version = f"lm-eval=={lm_eval_ver}"
        elif git_hash:
            harness_version = f"lm-eval@{git_hash}"
        else:
            harness_version = "unknown"

        parser_version = ",".join(sorted(observed_filters)) if observed_filters else "unknown"
        prompt_template_hash = _extract_prompt_template_hash(task_hashes, loaded_tasks)
        num_fewshot, fewshot_by_task = _extract_num_fewshot(res_data, loaded_tasks)

        extra: dict[str, str] = {}
        if res_data.get("model_name"):
            extra["model_name"] = str(res_data["model_name"])
        if res_data.get("model_source"):
            extra["model_source"] = str(res_data["model_source"])
        if parsed_args.get("dtype") and quantization != parsed_args.get("dtype"):
            extra["dtype"] = parsed_args["dtype"]
        if git_hash:
            extra["git_hash"] = str(git_hash)
        if fewshot_by_task is not None:
            extra["num_fewshot_by_task"] = fewshot_by_task

        fingerprint = EvalContextFingerprint(
            model_family=model_family,
            quantization=quantization,
            prompt_template_hash=prompt_template_hash,
            parser_version=parser_version,
            harness_version=harness_version,
            num_fewshot=num_fewshot,
            extra=extra,
        )
        checkpoints.append(
            CheckpointMeta(
                checkpoint_id=ckpt_id,
                fingerprint=fingerprint,
                reported_score=_compute_reported_score(res_data, task_metric_choices),
                metadata={
                    "tasks": sorted(loaded_tasks),
                    "n_sample_files": len(src.sample_files),
                },
            )
        )

    if isinstance(filter_name, str) and observations and not explicit_filter_matched:
        raise ValueError(f"No samples matched requested filter_name={filter_name!r}")

    return _assemble_eval_matrix(checkpoints, items, observations, on_duplicate="error")
