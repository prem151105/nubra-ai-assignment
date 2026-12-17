# Compliance Planner

Turns a business scenario ("a broker wants to let retail clients run their own Python strategies through its API")
into a compliance plan grounded in 16 SEBI / NSE documents (~600 pages). Every step, prohibition and
open question cites **document + page + an exact quote**, and the rule currently in force wins when documents
conflict.

![architecture](docs/figures/architecture.png)

**System design:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): layers, request path, gateway, adapters,
failure handling and the design decisions behind them.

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
cp .env.example .env              # put your keys in it (never commit it); read by both commands below
python -m planner serve           # http://localhost:8000
```

or with Docker:

```bash
docker compose up --build         # reads .env; serves on :8000
docker compose run --rm --user root planner python -m planner optimize --min-quality 0.8 --budget-usd 5
docker compose restart planner    # serve with the newly selected models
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
  "usage": {"cost_usd": 0.0041, "input_tokens": 9120, "output_tokens": 2210, "latency_ms": 11800,
            "models": [{"step": "analyze", "model": "..."}, {"step": "draft", "model": "..."}, {"step": "verify", "model": "..."}]}
}
```

Where a newer rule replaces an older one, the step's `why` ends with the document relied on, e.g.
`[Relied on 11_NSE_..., not 10_NSE_...: 11 replaces 10.]`.

Errors are always `{"error": {"type", "message"}}` (plus `"usage"` with the money already spent, if any):

| status | type | when |
|---|---|---|
| 422 | `invalid_request` | bad body (scenario < 10 chars, negative cap, ...) |
| 402 | `budget_exceeded` | the next call would cross the request cap or the process budget; refused **before** spending |
| 429 | `rate_limited` | every model in the step's chain is rate limited / out of quota (`Retry-After` set) |
| 502 | `upstream_error` | every model in the chain failed |
| 503 | `service_unavailable` | no model in a step's chain has its API key set; the message names the variables |
| 404 / 405 | `not_found` / `method_not_allowed` | unknown path or wrong HTTP method |
| 504 | `upstream_timeout` | every model in the chain timed out, or the request passed `PLANNER_REQUEST_TIMEOUT_S` |

`GET /v1/models` lists the configured models (without keys) and the model chain per step; `GET /v1/usage` returns
process-wide spend and token totals; `GET /health` is the liveness check. Every response carries an `X-Request-ID`
(send your own to correlate), and every log line for a request includes it.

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

**Any provider, any key.** The variable named in `api_key_env` is what you put in `.env`; the name is yours to
choose. Give a list to use spare keys: a key that is rejected or out of quota is replaced by the next one, and when a
model has no working key left the step falls back to the next model in its chain.

```yaml
- id: claude-haiku                       # Anthropic Messages API
  api: anthropic
  base_url: https://api.anthropic.com/v1
  api_key_env: [ANTHROPIC_KEY_1, ANTHROPIC_KEY_2]
  model: <model name>
  price_per_million_tokens: {input: 1.0, output: 5.0}
  limits: {requests_per_minute: 50, tokens_per_minute: 50000, max_concurrent: 8}   # max_concurrent optional
- id: local-llama                        # Ollama, vLLM, LM Studio...: OpenAI-compatible, no key
  api: openai
  base_url: http://localhost:11434/v1     # from Docker: http://host.docker.internal:11434/v1
  api_key_env: ""
  model: llama3.1
  price_per_million_tokens: {input: 0, output: 0}
  limits: {requests_per_minute: 600, tokens_per_minute: 1000000}
```

**Only the section 4.1 fields are needed.** Everything else has a default that works for paid models: timeout
180 s, output limit 4,096 tokens, per-request cap $0.50. If a model rejects an optional request field (newer models
refuse `temperature`, or want `max_completion_tokens` instead of `max_tokens`), the adapter drops or renames it,
retries once and remembers it for that model.

**Replacing every model works too.** Until `optimize` has run on the new list, names in the old `selected.yaml` that no
longer exist are ignored with a warning, and the cheapest configured model is used. A model without a price or limits
is refused at startup, because it would slip past the cost caps. With Docker, `config/` is mounted: edit `models.yaml`,
then `docker compose restart planner` (after changing `.env`: `docker compose up -d`).

Environment (see [`.env.example`](.env.example)):

| variable | default | meaning |
|---|---|---|
| `PLANNER_TOTAL_BUDGET_USD` | unset (no cap) | hard cap on total spend of the process |
| `PLANNER_MAX_COST_PER_REQUEST_USD` | `0.50` | default and maximum per-request cap; fits a $3/$15 model with the default settings |
| `PLANNER_MAX_RETRIES` | `3` | attempts per model before falling back |
| `PLANNER_BACKOFF_BASE_S` | `1.0` | exponential backoff base (jittered; `Retry-After` honoured) |
| `PLANNER_MAX_CONCURRENCY` | `64` | pipelines run at once; RPM/TPM limits apply per model |
| `PLANNER_REQUEST_TIMEOUT_S` | `600` | wall-time ceiling for one request; then 504, reservations released |
| `AS_OF_DATE` | today | answer with the rules in force on this date |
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

   The source files contain traps that plain text extraction gets wrong, so ingest also:
   - **drops struck-out text** in document 16, a tracked-changes copy where about a third of the words are deletions;
   - **restores text with no text layer** in document 03 (parts of C.3, C.4, E.3 and I.h are visible but not
     extractable), read once with OCR by `scripts/ocr_scan.py` and committed as `data/ocr_lines.json`;
   - **drops repealed wording** quoted in the footnotes of documents 13 and 14, keeping the notes that give dates.

   Page numbers in citations are PDF page indexes. "In force" means in force on `AS_OF_DATE` (default: today): later
   documents are ignored and cannot supersede anything yet. This works at document level, not clause level.
2. **Analyze** (LLM, optional): turns the scenario into 3–6 regulatory search queries.
3. **Retrieve** (hybrid): BM25 with domain synonyms *and* dense embeddings, over all queries, fused by reciprocal
   rank (RRF, k=60; Cormack et al. 2009). The excerpts are then ordered so the strongest documents sit at the start
   and end of the context, not the middle (Liu et al., *Lost in the Middle*, TACL 2024). Superseded text is
   down-weighted and, whenever it is retrieved, the matching passage of the replacing document is added, so the
   drafter sees both and the status labels in its context. When an *amended* page is retrieved, the page that amends
   it is added too, from hand-checked page links in `documents.yaml`. Finally up to 8 chunks are added for the
   regulatory topics the scenario touches ([`config/query_expansion.yaml`](config/query_expansion.yaml): "hidden
   logic" also searches "black box algo research analyst"), on top of the scenario's own hits so they never push any
   out. Recall of annotated source pages: 81.5% → 91.4% on the 23 scenarios, unchanged at 91.3% on the held-out 8.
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
python -m planner eval --eval eval/scenarios.jsonl --judge nim-nemotron-3.5-super   # or --judge none (offline scorer)
```

[`eval/scenarios.jsonl`](eval/scenarios.jsonl): 23 scenarios (11 plan, 8 with not-allowed items, 4 the documents
do not settle, 4 where an amended/replaced rule must win). Each lists key points (with the source page), the
documents that must be cited, and documents that must not be relied on as current.
[`eval/heldout.jsonl`](eval/heldout.jsonl) has 8 more, written from the documents before the last round of changes and
used only for reporting.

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
Judge: `nim-nemotron-3.5-super`, judge-only, so no candidate grades itself (it shares a family with one candidate,
Nemotron Lightning). The judge was not checked against human grading.

| | Quality | Accuracy | Citation recall | Hallucination | $/answer | p50 latency |
|---|---|---|---|---|---|---|
| Baseline: `nim-kimi-k3.1-pro` in every step (23) | 0.888 | 0.828 | 0.957 | 0.0% | $0.04584 | 213 s |
| **Selected: `nim-glm-5.3-flash` draft only (23)** | **0.867** | **0.798** | **0.964** | 2.1% | **$0.00194** | 109 s |
| Same, repeated without cached answers (23) | 0.865 | 0.789 | 0.964 | 0.8% | $0.00197 | 133 s |
| Same, held-out scenarios (8) | 0.888 | 0.813 | 1.000 | 0.0% | $0.00172 | 105 s |

Cost per answer fell 95.8% (24×) for 0.02 less quality, still above the 0.8 bar. The baseline is pinned with
`--baseline nim-kimi-k3.1-pro`: the automatic choice (most expensive healthy model) was Gemini Flash 3.5, whose free
daily quota ran out partway. The table replays cached answers collected over several attempts, because the free tier
often refused Kimi; the final run itself spent $0.452 of the $5 cap at list prices. The optimizer gives up on a drafter
after 4 clear misses, so "cheapest" means cheapest among the combinations tried.

![quality vs cost](docs/figures/pareto.png)

**Retrieval** (share of key points whose annotated source page is retrieved, scenario text only, no LLM;
`python scripts/measure_retrieval.py`, [`reports/retrieval_recall.csv`](reports/retrieval_recall.csv)):

| Method (max chunks before linked pages) | 14 | 20 | 24 | 28 |
|---|---|---|---|---|
| BM25 + synonyms, 23 scenarios | 59% | 62% | 63% | 63% |
| **Hybrid BM25 + bge-small, 23 scenarios (24 used)** | 72% | 80% | **81%** | 81% |
| BM25, held-out | 78% | 83% | 83% | 83% |
| **Hybrid, held-out** | 87% | 91% | **91%** | 91% |

Two small cross-encoder rerankers gave no gain at 24 chunks for ~6 s of CPU per request, so they are not used. That
test predates a correction of ten wrong page notes in the eval set
([`reports/retrieval_rerankers_old_annotations.csv`](reports/retrieval_rerankers_old_annotations.csv)).

**Load** ([`reports/`](reports/), `scripts/load_test.py`): 60 parallel requests against simulated 40-RPM providers went from
41/60 OK with 66 provider rate-limit violations (token bucket) to 60/60 OK and 0 violations (sliding-window log);
per-request costs and the ledger agree to $10^-5.

**Real providers** ([`reports/load_real_providers.json`](reports/load_real_providers.json), 15 Dec, NVIDIA's GLM
partly down): the brief's 3 scenarios gave 2 answers via fallback models and 1 clean 504 at the request deadline;
25 parallel requests gave 0 provider 429s, 10 answers and 15 clean 504s, with no reservation left. Before the fixes
of that day the same runs hung for 10+ minutes or returned misleading 402s (see the write-up, section 6).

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
pytest -q tests                     # 65 tests, offline (fake LLM transport), ~25 s
pytest -q client/tests              # client package: 11 tests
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

Exceptions: `BudgetExceededError` (402), `RateLimitedError` (429), `TimeoutError` (504 / client timeout),
`ServerError` (5xx / connection), `InvalidRequestError` (422); all subclass `PlannerAPIError` and carry `status`,
`type`, `retry_after` and the spend already incurred (`usage`).

**The client never pays twice.** A plan costs money, so only failures that cannot have been charged are retried:
429, 503 and connection errors before the request reached the server. 502, 504 and client-side timeouts are not
resent. The default timeout (660 s) is longer than the server's deadline (600 s), so the server always answers or
returns a clean 504 first.

## Repository layout

```
planner/          corpus.py retrieval.py pipeline.py verify.py server.py optimize.py config.py
  prompts/        analyze.txt draft.txt verify.txt (edit without touching code)
  llm/            adapters.py (OpenAI-compatible / Anthropic) router.py (gateway) limits.py errors.py
  evaluation/     scorer.py runner.py
  testing/        fake_llm.py (OpenAI-compatible fake with failure injection)
config/           models.yaml selected.yaml pipeline.yaml documents.yaml models.fake*.yaml
data/             documents/ (16 source docs)  index/ (pages + chunks)
eval/             scenarios.jsonl build_scenarios.py
client/           compliance_planner_client/ + tests
scripts/          load_test.py make_figures.py
reports/          optimize.csv, eval outputs, load test results
docs/             ARCHITECTURE.md, writeup.pdf, figures/
```
