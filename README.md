# CatSieve

**CatSieve** is a Python package for **2-Parameter Item Response Theory (2PL IRT) item sieving** and **Computerized Adaptive Testing (CAT)** on LLM evaluation suites.

It reads historical checkpoint-by-item pass/fail logs (EleutherAI `lm-evaluation-harness`, `HuggingFaceH4/open_llm_leaderboard`, or CSV/NPZ matrices) to:
1. **Sieve out broken and dead-weight benchmark items:** Fits a regularized 2PL IRT model via alternating EM over Gauss–Hermite quadrature (`L-BFGS-B` M-step in slope–intercept space) to detect inverted/negative-discrimination (`a <= 0`), low-signal, floor/ceiling saturated, and context-unstable (Differential Item Functioning, BH-FDR controlled) questions.
2. **Replace exhaustive CI runs with adaptive early-stopping CAT:** Uses online Laplace-updated capability estimation ($\hat{\theta} \pm \text{SE}(\hat{\theta})$), maximum Fisher-information item selection, domain stratification, Sympson–Hetter exposure control, and random safety probes—halting once $\text{SE}(\hat{\theta}) < \tau$ and projecting expected full-suite accuracy with 95% confidence bounds.

## Installation

```bash
uv pip install -e ".[all,dev]"
```

Core runtime dependencies are minimal (`numpy`, `scipy`). Optional extras enable Hugging Face dataset loading (`[hf]`), Matplotlib plots (`[viz]`), and pandas tables (`[pandas]`).

## Quickstart

```python
from catsieve import (
    CATEngine,
    MatrixReplayEvaluator,
    SelectorConfig,
    StoppingConfig,
    load_lm_eval_samples,
    run_sieve,
)

# 1. Load per-sample eval logs (with explicit missingness mask & context fingerprints)
matrix = load_lm_eval_samples(["runs/ckpt_1", "runs/ckpt_2", "..."])

# 2. Run two-pass 2PL IRT Sieve & DIF audit -> calibrated active ItemBank
report, bank = run_sieve(matrix)
print(report.to_markdown())

# 3. Evaluate a new checkpoint adaptively with early stopping
engine = CATEngine(
    bank,
    selector_config=SelectorConfig(random_probe_rate=0.08),
    stopping_config=StoppingConfig(se_threshold=0.18, max_items=100),
)
result = engine.run(MatrixReplayEvaluator(test_matrix, checkpoint_idx=0))
print(result.summary())
```

## CLI

```bash
catsieve ingest --lm-eval runs/ckpt_* --out eval_matrix.npz
catsieve sieve --matrix eval_matrix.npz --out-bank bank.json --out-markdown report.md --max-exposure 0.25
catsieve run-cat --bank bank.json --matrix heldout.npz --se-threshold 0.18
catsieve benchmark --matrix eval_matrix.npz --se-threshold 0.18 --out bench.json
```
