# Compliance Planner

Turns a business scenario ("a broker wants to let retail clients run their own Python strategies through its API")
into a compliance plan grounded in 16 SEBI / NSE documents (~600 pages). Every step, prohibition and
open question cites **document + page + an exact quote**, and the rule currently in force wins when documents
conflict.

![architecture](docs/figures/architecture.png)

* **Any model, by config only.** OpenAI-compatible (`api: openai`: OpenAI, Gemini, Groq, OpenRouter, vLLM, Ollama...)
  and Anthropic Messages (`api: anthropic`) models are entries in [`config/models.yaml`](config/models.yaml).
* **`optimize`** picks the cheapest model per pipeline step that meets a quality bar, under a hard spending cap,
  and writes [`config/selected.yaml`](config/selected.yaml) + [`reports/optimize.csv`](reports/optimize.csv).
* **Production behaviour.** Per-model RPM/TPM limits (exact sliding window), retries with backoff, timeouts,
  fallback chains, circuit breakers, per-request cost cap and total budget enforced *before* each call, and
  clean typed errors. Tested with 60 parallel requests under injected provider failures.
* **Typed Python client** (`pip install ./client`), sync + async, typed exceptions, retries.

---

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env              # put GEMINI_API_KEY / GROQ_API_KEY / NVIDIA_API_KEY in it (never commit it)
python -m planner serve           # http://localhost:8000
```

or with Docker:

```bash
docker compose up --build         # reads .env; serves on :8000
docker compose --profile fake up  # no keys needed: planner on :8001 backed by fake models with injected failures
```

```bash
curl -s localhost:8000/v1/plan -H 'content-type: application/json' \
  -d '{"scenario": "A research analyst wants to sell a black-box algo to retail clients.", "max_cost_usd": 0.05}'
```

### API

`POST /v1/plan` `{"scenario": str, "max_cost_usd"?: float}` -> `200`

```jsonc
{
  "plan": [{"step": "...", "why": "...", "citations": [{"document": "01_SEBI_...pdf", "page": 3, "quote": "..."}]}],
  "not_allowed": [{"what": "...", "alternative": "nearest allowed option", "citations": [...]}],
  "open_questions": [{"question": "...", "why_unclear": "..."}],
  "documents_relied_on": [{"document": "11_...", "instead_of": "10_...", "reason": "11 replaces 10"}],
  "usage": {"cost_usd": 0.0041, "input_tokens": 9120, "output_tokens": 2210, "latency_ms": 11800,
            "models": [{"step": "analyze", "model": "..."}, {"step": "draft", "model": "..."}, {"step": "verify", "model": "..."}]}
}
```

Errors are always `{"error": {"type", "message"}}` (plus `"usage"` with the money already spent, if any):

| status | type | when |
|---|---|---|
| 422 | `invalid_request` | bad body (scenario < 10 chars, negative cap, ...) |
| 402 | `budget_exceeded` | the next call would cross the request cap or the process budget; refused **before** spending |
| 429 | `rate_limited` | every model in the step's chain is rate limited / out of quota (`Retry-After` set) |
| 502 | `upstream_error` | every model in the chain failed |
| 504 | `upstream_timeout` | every model in the chain timed out |

`GET /v1/usage` returns process-wide spend and token totals; `GET /healthz`.

---

## Configuring models and keys

Each entry in `config/models.yaml`:

```yaml
- id: flash-lite-3.5                     # name used everywhere else
  api: openai                            # or anthropic
  base_url: https://generativelanguage.googleapis.com/v1beta/openai
  api_key_env: GEMINI_API_KEY            # name of the env var; keys never live in files
  model: gemini-3.5-flash-lite
  price_per_million_tokens: {input: 0.30, output: 2.50}
  limits: {requests_per_minute: 15, tokens_per_minute: 250000}
  # optional: timeout_s, max_output_tokens, extra_body (sent as-is, e.g. reasoning_effort),
  #           roles: [analyze, verify, judge]   # restrict a model to some steps
```

Add, remove or swap models by editing this file, then re-run `optimize`. Models whose key variable is unset are
skipped (the next model in the fallback chain is used). No code changes are needed for a new provider.

Environment (see [`.env.example`](.env.example)):

| variable | default | meaning |
|---|---|---|
| `PLANNER_TOTAL_BUDGET_USD` | unset (no cap) | hard cap on total spend of the process |
| `PLANNER_MAX_COST_PER_REQUEST_USD` | `0.05` | default and maximum per-request cap |
| `PLANNER_MAX_RETRIES` | `3` | attempts per model before falling back |
| `PLANNER_BACKOFF_BASE_S` | `1.0` | exponential backoff base (jittered; `Retry-After` honoured) |
| `PLANNER_MAX_CONCURRENCY` | `64` | pipelines run at once; RPM/TPM limits apply per model |
| `PLANNER_MODELS_FILE` / `PLANNER_SELECTED_FILE` | `config/models.yaml` / `config/selected.yaml` | |

---

## How it works

1. **Ingest** (`python -m planner ingest`). PDFs are read page by page (PyMuPDF); DOCX files have no pages, so they
   are cut into ~3,000-character pseudo-pages (flagged `page_estimated`). Pages are split into overlapping chunks.
   [`config/documents.yaml`](config/documents.yaml) records each document's issuer, date and **status**: who
   supersedes or amends whom (e.g. NSE circular 11 replaces 10; the 2026 RA amendment 14 replaces 13 for call
   recordings; corrigendum 08 amends 05/06; FAQ 09 is guidance only). This is curated once, from the documents'
   own text, because "what is in force" cannot be guessed reliably from similarity scores. Ingest also embeds
   every chunk with `BAAI/bge-small-en-v1.5` (fastembed, local ONNX on CPU, no API key) into `data/index/`.
2. **Analyze** (LLM, optional): turns the scenario into 3–6 regulatory search queries.
3. **Retrieve** (hybrid): BM25 with domain synonyms *and* dense embeddings, over all queries, fused by reciprocal
   rank (RRF, k=60; Cormack et al. 2009). The excerpts are then ordered so the strongest documents sit at the start
   and end of the context, not the middle (Liu et al., *Lost in the Middle*, TACL 2024). Superseded text is
   down-weighted and, whenever it is retrieved, the matching passage of the replacing document is added, so the
   drafter sees both and the status labels in its context.
4. **Draft** (LLM): returns JSON. It may cite only the numbered excerpts it was given. If the quote check (step 5)
   drops more than a third of its citations, the request is redrafted once by the next model in the chain and the
   answer with more verified claims is kept (a FrugalGPT-style cascade, Chen et al. 2023).
5. **Quote check** (deterministic): every quote is fuzzy-matched against the cited page; a quote found on another
   page is repaired, a quote found nowhere is dropped, and a claim left without any citation is removed. The
   quote in the answer is replaced by the exact source text.
6. **Verify** (LLM, optional): a second model checks each remaining claim against its quotes; unsupported claims
   are moved to `open_questions` rather than silently deleted.

## Optimizer

```bash
python -m planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

The search space is one model (or *skip*) per step: with *M* models, (M+1)·M·(M+1) combinations. Running them all
would cost more than the system's whole deployment, so the optimizer:

1. health-checks every model (out-of-quota or failing models are reported, not mistaken for bad models);
2. runs a **baseline**: the most expensive model in every step, on the full eval set;
3. **screens drafters** alone on a small stratified subset (drafting dominates quality and cost);
4. measures the **uplift** of adding the cheapest analyzer / verifier to the best drafters;
5. **prunes** combinations whose optimistic quality (screened drafter + uplifts + slack) is below the bar;
6. **confirms in order of estimated cost** (token profile measured so far × configured prices), giving up on a drafter after 4 clear misses: subset first,
   then the full set; the first that clears the bar with no errors is selected.

Money is capped twice: before each evaluation the projected cost (×1.3) must fit in the remaining budget, and the
cost ledger refuses any individual call that would cross `--budget-usd`. A response cache makes re-runs and
combinations sharing a prefix free. Everything adapts to whatever `models.yaml` contains.

`reports/optimize.csv` has one row per evaluation: models per step, quality, accuracy, citation recall,
hallucination rate, measured cost per answer, p50/p95 latency, errors, spend.

## Evaluation

```bash
python -m planner eval --eval eval/scenarios.jsonl --judge gpt-oss-120b   # or --judge none (offline scorer)
```

[`eval/scenarios.jsonl`](eval/scenarios.jsonl): 23 scenarios (11 plan, 8 with not-allowed items, 4 the documents
do not settle, 4 where an amended/replaced rule must win). Each lists key points (with the source page), the
documents that must be cited, and documents that must not be relied on as current.

| metric | how it is measured |
|---|---|
| **accuracy** | share of the scenario's key points the answer covers (LLM judge; keyword fallback) |
| **citation recall** | share of required documents cited |
| **hallucination rate** | share of claims that are unsupported: no citation, quote not on the cited page (strict, no repair), judged unsupported by the grader, or relying only on a superseded document. A failed answer counts as hallucinated. |
| **quality** | 0.6·accuracy + 0.2·citation recall + 0.2·(1 − hallucination rate) |
| **cost per answer** | measured provider tokens × configured prices (judge excluded) |
| **latency p50/p95** | wall time per answer, sum of model calls + local work |

## Results (real models, free tiers)

Write-up: [`docs/writeup.pdf`](docs/writeup.pdf). Raw data: [`reports/optimize.csv`](reports/optimize.csv),
[`config/selected.yaml`](config/selected.yaml), [`reports/eval.csv`](reports/eval.csv),
[`reports/eval_summary.json`](reports/eval_summary.json), [`reports/eval_answers.json`](reports/eval_answers.json).

**Selected:** draft with `nim-glm-5.3-flash` (NVIDIA NIM), no analyze/verify step; fallbacks in `selected.yaml`.
Judge: `nim-nemotron-3.5-super`, a judge-only model, so no candidate grades itself (it shares a family with one
candidate, Nemotron Lightning). Retrieval was tuned on these same 23 scenarios; there is no held-out set yet.

| Full eval, 23 scenarios | Quality | Accuracy | Citation recall | Hallucination | $/answer | p50 latency |
|---|---|---|---|---|---|---|
| Baseline: `nim-kimi-k3.1-pro` in every step | 0.862 | 0.789 | 0.942 | 0.0% | $0.04436 | 155 s |
| **Selected: `nim-glm-5.3-flash` draft only** | **0.881** | **0.809** | **0.986** | 0.8% | **$0.00183** | 187 s |

Cost per answer fell 95.9% (24×) at similar quality (+0.02 on 23 scenarios, one run, is within noise); latency is the trade-off. The search spent $0.095 of the $5
cap (cached responses from two earlier attempts that stopped when the Groq judge hit its daily quota).

![quality vs cost](docs/figures/pareto.png)

**Retrieval** (share of eval key points whose annotated source page reaches the model; no LLM involved,
[`reports/retrieval_recall.csv`](reports/retrieval_recall.csv)):

| Method | 14 chunks | 20 | 24 | 28 |
|---|---|---|---|---|
| BM25 + synonyms | 51% | 60% | – | 63% |
| **Hybrid BM25 + bge-small (used, 24)** | 62% | 72% | **75%** | 79% |
| + MiniLM cross-encoder reranker | 62% | 67% | 75% | 78% |

Rerankers gave no gain for ~6 s of CPU per request, so they are not used.

**Load** ([`reports/`](reports/), `scripts/load_test.py`): 60 parallel requests against simulated 40-RPM providers went from
41/60 OK with 66 provider rate-limit violations (token bucket) to 60/60 OK and 0 violations (sliding-window log);
per-request costs and the ledger agree to $10^-5.

### Research this design draws on

- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion*: fusing BM25 and dense rankings.
- Anthropic (2024), *Contextual Retrieval*: hybrid BM25 + embeddings cut retrieval failures by 49%.
- Liu et al. (TACL 2024), *Lost in the Middle*: strongest excerpts at the start and end of the context.
- Magesh et al. (2025), legal RAG tools still hallucinate in >17% of answers: hence the deterministic quote check.
- Dhuliawala et al. (ACL Findings 2024), *Chain-of-Verification*: the optional verify step.
- Chen et al. (2023), *FrugalGPT*; Ong et al. (2024), *RouteLLM*: cheap-first cascades and routing.
- Zheng et al. (NeurIPS 2023), *LLM-as-a-judge*: self-preference bias, so the judge is never a candidate.
- Es et al. (2024), *Ragas*; Gao et al. (2023), *ALCE*: context recall and citation metrics.


## Tests

```bash
pip install -r requirements-dev.txt
pytest -q tests                     # 28 tests, offline (fake LLM transport), ~7 s
pytest -q client/tests              # client package: 10 tests
python scripts/load_test.py --fake -n 60 --fake-rpm 40           # load test with a provider-side RPM limit
python scripts/load_test.py --fake -n 50 --error-rate 0.1 --rate-429 0.05
python scripts/load_test.py --url http://localhost:8000 -n 25    # against a running service (spends money)
```

Covered: limiter (strict sliding window, token accounting), ledger under 500 concurrent reservations (never over
budget, exact totals), router (retry, fallback on 429, daily-quota detection + circuit, timeouts, budget refused
before any HTTP call, invalid-JSON fallback, reasoning-token billing), quote verification (exact / wrong page /
invented), retrieval (superseded ranks below its replacement), API contract (200 shape, 422, 402 with zero spend,
total budget, clean 502 on outage, 30 parallel requests with injected failures and exact cost totals).

## Client

```python
from compliance_planner_client import PlannerClient, AsyncPlannerClient, BudgetExceededError

with PlannerClient("http://localhost:8000", max_retries=3) as c:
    r = c.plan("A fintech wants one API key shared by all its users at a broker.", max_cost_usd=0.05)
    for s in r.plan:
        print(s.step, [f"{x.document} p.{x.page}" for x in s.citations])

async with AsyncPlannerClient("http://localhost:8000") as c:
    r = await c.plan("...")
```

Exceptions: `BudgetExceededError` (402, not retried), `RateLimitedError` (429), `TimeoutError` (504 / client
timeout), `ServerError` (5xx / connection), `InvalidRequestError` (422, not retried); all subclass
`PlannerAPIError` and carry `status`, `type`, `retry_after` and the spend already incurred (`usage`).

## Repository layout

```
planner/          corpus.py retrieval.py pipeline.py verify.py prompts.py server.py optimize.py
  llm/            providers.py (OpenAI / Anthropic over httpx) router.py limits.py errors.py
  evaluation/     scorer.py runner.py
  testing/        fake_llm.py (OpenAI-compatible fake with failure injection)
config/           models.yaml selected.yaml pipeline.yaml documents.yaml models.fake*.yaml
data/             documents/ (16 source docs)  index/ (pages + chunks)
eval/             scenarios.jsonl build_scenarios.py
client/           compliance_planner_client/ + tests
scripts/          load_test.py make_figures.py
reports/          optimize.csv, eval outputs, load test results
docs/             writeup.pdf, figures/
```
