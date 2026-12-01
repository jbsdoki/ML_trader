# AGENTS.md — guide for AI agents working on ML_Trader

This file is the project brief for coding agents. Prefer it over reconstructing context from chat history. For human operators, also see `README.md`, `runbook.md`, and `data_store/readme.md`.

---

## What this project is

**ML_Trader** is a Python research/automation stack for equities:

1. Ingest **Alpaca-only OHLCV bars** and **news text** (Finnhub / NewsAPI) into **SQLite**
2. Score articles with **FinBERT**
3. Build features (daily and **month-end monthly**)
4. Train **XGBoost regressors** (daily open-to-close; monthly ~21-session forward return)
5. Map predictions to discrete actions via a **symmetric τ policy**
6. **Walk-forward backtest** with round-trip costs (Phase 1)
7. **Alpaca paper trading** (Phase 2 — stubs only)

**Data-source policy:** numeric market bars = **Alpaca only** (`bars.source_api` must be `alpaca`; enforced in `storage.bars_repo.require_alpaca_source_api` / `upsert_bars` and CLIs). News/text for the LLM path may use multiple article vendors.

It is **not** a packaged pip installable app. Library code lives under `src/`; CLIs under `scripts/` add `src` to `sys.path`.

---

## Environment and setup

- **Preferred env:** `conda env create -f environment.yml` → `conda activate ml_trader` (Python **3.11**).
- Or: `pip install -r requirements.txt` inside an activated env.
- **Dev/tests:** `pip install -r requirements-dev.txt` (pulls `requirements.txt` + pytest).
- **Secrets:** copy `.env.example` → `.env` (never commit `.env`). Scripts load dotenv when available.
- **DB path:** default `./data_store/ml_trader.db`. Override with env `ML_TRADER_DATA_DIR` (directory containing `ml_trader.db`).
- **Working directory:** run scripts and pytest from the **repository root**.
- **OS:** developed on Windows; `scripts/run_pipeline.sh` needs Git Bash / WSL / Linux.

Key deps: `pandas`, `numpy`, `PyYAML`, `python-dotenv`, `alpaca-py`, `finnhub-python`, `exchange_calendars`, `scikit-learn`, `xgboost`, `torch`, `transformers`. NewsAPI may need a separate `pip install "newsapi-python>=0.2.7"`.

---

## Import and path conventions

- Library imports are **top-level package names under `src/`**, not `src.*`:
  - `from storage.database import connect`
  - `from features.monthly_forward_frame import build_monthly_forward_frame`
  - `from policy.threshold import pred_to_action`
  - `from backtest.walkforward import iter_monthly_walk_forward_splits`
- `pytest.ini` sets `pythonpath = src`.
- Scripts under `scripts/` insert `src` onto `sys.path` themselves.
- Do **not** install the repo as a package unless the project later adds packaging.

---

## Repository layout

| Path | Role |
|------|------|
| `src/data_retrieval/` | Alpaca bars (sole OHLCV); Finnhub/NewsAPI news text; optional unused FMP fundamentals helper. |
| `src/pipelines/` | Orchestration: `ingest_pipeline.py` (`IngestConfig`, `run_ingest_pipeline`). |
| `src/storage/` | SQLite: `database.py`, `schema.py`, `articles_repo`, `bars_repo`, `sentiment_repo`. |
| `src/sentiment/` | FinBERT scorer. |
| `src/features/` | NYSE sessions, daily frames, inference helpers, **`monthly_forward_frame.py`**. |
| `src/models/` | `XGBoostRegressorModel`, classifiers, factory. |
| `src/policy/` | `threshold.py` (pred→{-1,0,1}), `sizing.py` ($100 signed notional). |
| `src/backtest/` | `walkforward.py`, `simulator.py` (net return + cost bps). |
| `src/execution/` | **Stubs** for Alpaca orders / idempotency (Phase 2). |
| `scripts/` | CLI entrypoints (ingest, sentiment, daily/monthly train-predict-backtest). |
| `testing/` | pytest suite mirroring `src/` + `integration/` + `data_store/`. |
| `data_store/` | Runtime DB + models (gitignored except `readme.md`). |
| `docs/` | Architecture notes / PlantUML diagrams. |
| `tools/` | Local tools (e.g. PlantUML jar); mostly gitignored. |
| `config.yaml` | Ingest-only YAML example. |
| `runbook.md` | Operator command order. |
| `citations.txt` | User notes / citations (not code). |

---

## SQLite schema (application tables)

Defined in `src/storage/schema.py`:

| Table | Keys / notes |
|-------|----------------|
| `articles` | PK `dedupe_key`; news metadata + `published_at` ISO. |
| `bars` | PK `(source_api, symbol, bar_interval, bar_ts)`; OHLCV. **Writes and CLI reads require `source_api=alpaca`.** |
| `article_sentiment` | PK `(dedupe_key, model_id)`; FinBERT scores; FK to articles. |

Upserts use **`INSERT OR IGNORE`** / conflict-safe patterns — re-ingest should not duplicate rows.

There is **no** required `model_predictions` table yet (optional per roadmap).

---

## Two ML paths (do not confuse)

### Daily (older / still supported)

- Features: daily bars + sentiment (`daily_sentiment_bars`, `training_frame`).
- Label: **open-to-close** return (`target_return_oc`).
- Scripts: `train_daily_xgb.py`, `predict_daily.py`, optional `build_daily_features.py`.
- Default sentiment mode: **`open_cutoff`** (articles from prior session close to target session open).

### Monthly (v1 product target)

- Features: **month-end NYSE session** anchors; **prior calendar month** bar-return stats + sentiment aggregates (`monthly_forward_frame.py`).
- Label: close-to-close return over next **`forward_sessions`** NYSE sessions (default **21**).
- Scripts: `train_monthly_xgb.py`, `predict_monthly.py`, `backtest_monthly.py`.
- Feature columns (order-stable): `default_monthly_training_feature_columns()`.
- Train writes model JSON + sidecar **`*.meta.json`** (feature list, `forward_sessions`, etc.).
- Predict default: `require_forward_return=False` so latest month-end can score without future bars; `--labeled-only` requires labels.
- Backtest: walk-forward **6–12** train months, history cap ~**366** days, τ sweep `{0,0.005,0.01,0.02}`, **10 bps** round-trip when `action != 0`.

**Policy (shared):**

- Long if `pred > +τ`, short if `pred < −τ`, flat if `-τ ≤ pred ≤ +τ`.
- Sizing helper: **$100** signed notional (`signed_notional_from_action`).

---

## Operational pipeline (typical order)

From repo root (see `runbook.md` for flags):

1. `python scripts/run_ingest.py --symbols AAPL --start ... --end ... --interval 1d`  
   (or `--config config.yaml`; bars only from Alpaca when `alpaca` in sources)
2. `python scripts/run_sentiment.py --symbols AAPL --limit 500`
3. Daily path: `train_daily_xgb.py` → `predict_daily.py`  
   Monthly path: `train_monthly_xgb.py` → `backtest_monthly.py` / `predict_monthly.py`

**Critical alignment:** training and predict must use `--bar-source alpaca` and the same `--model-id` (usually `finbert`). Non-Alpaca `--bar-source` values are rejected.

Exit codes of note: ingest can return **2** on partial source errors while still writing data.

---

## Testing

```bash
python -m pytest testing
```

Focused examples:

```bash
python -m pytest testing/src/features -v
python -m pytest testing/src/policy -v
python -m pytest testing/src/backtest -v
python -m pytest testing/src/scripts/test_monthly_scripts.py -v
```

Conventions:

- Tests live under `testing/` (not next to `src/` modules).
- Mirror packages: `testing/src/<area>/test_*.py`.
- Shared fixtures in `testing/conftest.py` (`sqlite_conn`, sample article/bars frames).
- CLI smoke tests often monkeypatch `storage.database.connect` to a **file-backed** temp DB.
- Prefer unit tests with synthetic bars/sessions over live API calls.
- Do not require network or real API keys in CI/unit tests.

---

## Coding conventions for agents

Follow existing style in neighboring files. Project-specific preferences (also in user rules):

1. **One file at a time** unless the user asks for multi-file work; ask before continuing to more files.
2. Prefer **small functions**; break work into helpers, then a thin orchestrator. Ask before adding a “master” wrapper if calling helpers directly is clearer.
3. **QWERTY-safe** identifiers/comments — no emoji or exotic symbols in code.
4. Comments: explain **what the module/file does** and non-obvious invariants (lookahead, session calendars, cost units). Avoid noisy narration.
5. Match import style, typing (`from __future__ import annotations`), and logging patterns already used (`logging` + optional module file loggers under storage/data_retrieval).
6. Do **not** commit `.env`, credentials, or bulk `data_store/**` artifacts.
7. Do **not** invent docs/markdown the user did not ask for (except when they request files like this one).
8. Git: only commit when explicitly asked; never force-push or rewrite history without clear request.
9. Keep diffs focused — no drive-by refactors or unrelated formatting churn.

---

## Lookahead and calendar rules (easy to break)

- Features must use only information available **at or before** the decision/anchor time.
- Monthly features: **prior calendar month** only relative to the month-end anchor.
- Labels: forward returns need bars at the exit session; missing horizon → drop row when `require_forward_return=True`.
- Session math uses **`exchange_calendars` XNYS**, not naive calendar days. Prefer helpers in `features/nyse_session.py` and monthly frame helpers.
- Daily sentiment default window: prior session **close** ≤ `published_at` < target session **open**.

---

## Product roadmap (locked choices)

Plan file (outside repo, Cursor plans): `trading_decisions_roadmap_*.plan.md`. Locked v1 choices:

| Topic | Choice |
|-------|--------|
| Horizon | ~21 trading days forward return |
| Train rows | One per (symbol, month-end) |
| Policy | Symmetric τ band → {-1,0,1}; τ grid in backtest |
| Cost | 10 bps round-trip combined |
| Train window | 6–12 monthly rows; ≤1y history |
| Sizing | $100 notional |
| Phase 1 | Monthly frame + train + predict + backtest |
| Phase 2 | Alpaca paper, dry-run default |

### Implemented vs stubs (as of this file)

**Implemented (core library + scripts + tests):**

- `src/policy/*`, `src/backtest/*`, `src/features/monthly_forward_frame.py`
- `scripts/train_monthly_xgb.py`, `predict_monthly.py`, `backtest_monthly.py`
- Daily ingest → sentiment → train/predict path

**Incomplete / stubs:**

- `src/execution/*`, `scripts/paper_trade.py` (empty / Phase 2)
- Predict shim gaps vs plan: decisions **CSV**, explicit **$100 notional** column on predict CLI, full **arbitrary as-of date T** feature parity (month-end recipe is primary today)
- Optional `model_predictions` table
- README “Next steps” may lag code (monthly backtest already exists)

**Next work (plan-aligned):**

1. Validate monthly train/backtest on a **fuller** real DB (≥6–12 month-end rows).
2. Finish **predict_shim** (CSV + sizing + as-of docs).
3. Phase 2: paper execution + NYSE/risk guardrails + execution logs.

---

## Common pitfalls

| Symptom | Likely cause |
|---------|----------------|
| `No training rows` | Missing Alpaca bars, missing FinBERT scores, or insufficient history for 21-session labels |
| Rejected `--bar-source` / upsert | Only `alpaca` is allowed for OHLCV |
| Tiny monthly train/test (e.g. 2+1 rows) | DB history too short for month-end + forward horizon |
| `test_corr_pred_y=nan` | Fewer than 2 test rows or zero variance |
| Sentiment empty | `run_sentiment` not run, or `model_id` mismatch |
| Import errors | Not running from repo root / `src` not on path |
| Live API failures in tests | Tests should mock; never require `.env` for unit tests |
| Confusing daily vs monthly | Different labels, features, and scripts — do not mix feature columns |

---

## Diagrams and external tools

- Architecture PlantUML / PNGs may live under `docs/diagrams/` or `tools/*.puml`.
- Rendering PlantUML needs a **JDK** (`java -jar tools/plantuml.jar ...`). Java is not required for the trading pipeline.
- Optional: `conda install -c conda-forge openjdk` inside `ml_trader` for local diagram renders.

---

## Safety / compliance for agents

- Never commit API keys or print full secrets.
- Prefer paper/dry-run for any broker work; Phase 2 is not ready.
- Do not provide exploit/malware content; this repo is for personal research trading automation.
- Do not run destructive git commands unless the user explicitly requests them.

---

## Quick command cheat sheet

```bash
# Tests
python -m pytest testing
python -m pytest testing/src/scripts/test_monthly_scripts.py -v

# Ingest + sentiment
python scripts/run_ingest.py --symbols AAPL --start 2024-01-01 --end 2025-12-31 --interval 1d
python scripts/run_sentiment.py --symbols AAPL --limit 2000

# Monthly ML
python scripts/train_monthly_xgb.py --symbols AAPL --model-id finbert --bar-source alpaca --save-model data_store/xgb_monthly.json
python scripts/backtest_monthly.py --symbols AAPL --model-id finbert --bar-source alpaca
python scripts/predict_monthly.py --model data_store/xgb_monthly.json --symbols AAPL --bar-source alpaca --tau 0.01

# Daily ML
python scripts/train_daily_xgb.py --symbols AAPL --model-id finbert --bar-source alpaca --save-model data_store/xgb_daily.json
python scripts/predict_daily.py --model data_store/xgb_daily.json --mode latest_bar --symbols AAPL --bar-source alpaca
```

When unsure, prefer reading the module docstring and neighboring tests over inventing new APIs.
