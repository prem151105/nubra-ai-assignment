# Architecture

The Compliance Planner turns a business scenario into a cited compliance plan, using only 16 SEBI/NSE
documents. It is built around three goals from the brief: **answers backed by a source**, **cost as low as that
quality allows**, and **keeps working under load and provider failure**. Every component below serves one of
these.

## 1. Three parts

```mermaid
flowchart LR
  subgraph A["A. Prepare once (offline)"]
    D[16 PDFs / DOCX] --> I[Ingest<br/>extract · OCR merge · drop struck-out and repealed text]
    I --> X[(Index<br/>pages · 1,157 chunks · BM25 · embeddings)]
    M[documents.yaml<br/>status · supersession · amended pages] --> X
  end
  subgraph B["B. Answer each request (online)"]
    C[Client library] --> S[FastAPI server]
    S --> P[Pipeline]
    P --> G[LLM gateway<br/>router]
    G --> AD[Adapters<br/>openai · anthropic]
    AD --> PR[(Any provider)]
  end
  subgraph C2["C. Pick models (offline CLI)"]
    E[eval/scenarios.jsonl] --> O[Optimizer]
    O --> SEL[config/selected.yaml<br/>reports/optimize.csv]
  end
  X --> P
  SEL --> P
  O --> P
```

| Part | When | Code |
|---|---|---|
| A. Prepare | `python -m planner ingest`, and at Docker build | `corpus.py`, `embeddings.py`, `scripts/ocr_scan.py`, `config/documents.yaml` |
| B. Answer | every `POST /v1/plan` | `server.py`, `pipeline.py`, `retrieval.py`, `verify.py`, `llm/` |
| C. Choose models | `python -m planner optimize` | `optimize.py`, `evaluation/` |

## 2. Layers of the online path

```
 HTTP          server.py         validation, request IDs, deadline, budget per request, error mapping
 Pipeline      pipeline.py       analyze → retrieve → draft → quote check → (escalate) → verify
 Retrieval     retrieval.py      BM25 + local embeddings, RRF, status weighting, supersession links
 Gateway       llm/router.py     one door for every model call: chain, retries, fallback, circuit breaker
 Controls      llm/limits.py     RPM/TPM sliding window, concurrency slots, cost ledger (reserve → settle)
 Adapters      llm/adapters.py   protocol translation only: OpenAI Chat Completions, Anthropic Messages
 Config        config/*.yaml     models, prices, limits, keys (by env name), chosen model per step
```

Each layer only talks to the one below it. Nothing above the adapters knows which provider is used; nothing
outside `config/` names a model, a URL or a price.

## 3. The request path

| # | Step | LLM? | What it does | Why |
|---|---|---|---|---|
| 1 | Analyze | optional, cheap | scenario → actors, activities, 3–6 search queries | better queries; the optimizer switched it off because it did not help |
| 2 | Retrieve | no | BM25 + `bge-small` embeddings over every query, fused by reciprocal rank (k=60); superseded text weighted ×0.35 and paired with its replacement; an amended page pulls in the page that amends it; then up to 8 chunks for the regulatory topics the scenario touches (`config/query_expansion.yaml`), added on top so they never push out what the scenario found | free, fast, deterministic; "rule in force wins" is data, not a prompt; plain words ("hidden logic") reach rules worded differently ("black box algo") |
| 3 | Draft | yes | JSON plan / not allowed / open questions, citing numbered excerpts with exact quotes; told today's date so passed deadlines read as rules in force; hedged (below) | the one hard step: the only place a strong model may be needed |
| 4 | Quote check | no | each quote fuzzy-matched on its cited page; wrong page repaired, untraceable quote dropped, uncited claim removed | code cannot invent a match: the main hallucination defence |
| 5 | Escalate | conditional | if more than a third of citations were dropped, or fewer than 3 cited claims are left, the next model in the chain redrafts once and the fuller answer is kept | cheap first, strong only when needed; a weak fallback cannot return a thin answer (FrugalGPT-style) |
| 6 | Verify | optional, cheap | an LLM checks each claim against its quotes; unsupported claims move to open questions | catches real quotes used for the wrong claim |

The answer then names the document it relied on wherever a newer rule replaced an older one.

## 4. The LLM gateway

Every model call goes through `Router.call(step, chain, ...)`, so the rules below cannot be bypassed.

```
order chain: models with a free concurrency slot first (spill-over), quality order otherwise
hedge: if the first model has not answered after hedge_after_s (120 s), run the rest of the chain
       in parallel and take the first valid answer; the loser is cancelled, its prompt still charged
for model in chain (selected model, then its fallbacks):
    skip if no usable key, circuit open, or its worst-case cost does not fit what is left
    for attempt in 1..N:
        reserve worst-case cost        ── refuses before spending (402 if nothing fits)
        wait for RPM / TPM window and a concurrency slot
        adapter.complete()             ── on 401/403/quota: next key of this model, same call
                                       ── on 400 naming a field (temperature, max_tokens): drop or rename it, retry
        settle real cost, release the rest
        on 429/5xx: back off (exponential, jitter, Retry-After) and retry
        on timeout or daily quota: go straight to the next model
return typed error: 429 rate_limited · 504 upstream_timeout · 502 upstream_error · 503 no keys
```

| Concern | Mechanism | Where |
|---|---|---|
| Rate limits | exact sliding-window log per model, requests **and** tokens; optional `max_concurrent` | `limits.py`, `router.py` |
| Cost caps | reserve worst case under a lock, settle with provider-reported tokens; per-request cap and total budget | `limits.py` (`CostLedger`) |
| Provider failure | retries with backoff, fallback chain, circuit breaker on failure rate, half-open probe | `router.py` |
| Bad or exhausted key | `api_key_env` may list several keys; a dead key is replaced by the next | `adapters.py` |
| Hung provider | hedged request after 120 s, per-attempt timeout, no retry of a timed-out model, 600 s request deadline | `router.py`, `server.py` |
| Bursts | spill-over to models with free `max_concurrent` slots, so 25 requests use the chain's whole capacity | `router.py` |
| Paying twice | the client waits longer than the server deadline and never resends a request that may have been charged | `client/` |
| Cost totals | every charged call, including timed-out and cancelled ones, is in the request's own usage; 504s report it | `router.py`, `server.py` |
| Invalid output | JSON validated; a broken answer counts as a failed attempt and falls back | `router.py`, `pipeline.py` |

## 5. Adapters: any model through configuration

```python
class ModelAdapter(ABC):
    def build_request(self, system, user, max_tokens, json_mode) -> Request: ...   # provider-specific
    def parse_response(self, data) -> (text, input_tokens, output_tokens): ...       # provider-specific
    async def complete(...)   # shared: HTTP, timeouts, error classification, key rotation

@register("openai")    class OpenAICompatibleAdapter     # OpenAI, Gemini, Groq, NVIDIA NIM, OpenRouter, vLLM, Ollama
@register("anthropic") class AnthropicAdapter            # Anthropic Messages API
```

A model is an entry in `config/models.yaml`; `api:` picks the adapter. A new provider that speaks one of these
protocols needs no code. A new protocol is one subclass and one `@register("name")`.

## 6. Data the system relies on

| File | Content | Who edits it |
|---|---|---|
| `config/models.yaml` | models: protocol, URL, key variable(s), price, limits | the operator |
| `config/selected.yaml` | model chain per step, written by `optimize` | the optimizer |
| `config/documents.yaml` | each document's issuer, date, status, what it replaces or amends, amended pages | hand-checked from the documents |
| `config/pipeline.yaml` | retrieval depth, token limits, escalation threshold | the operator |
| `planner/prompts/*.txt` | the three system prompts | the operator |
| `data/index/` | pages, chunks, embeddings | built by `ingest` |
| `data/ocr_lines.json` | text recovered by OCR where a PDF has no text layer | `scripts/ocr_scan.py` |

## 7. Model selection (`optimize`)

Testing every combination is too expensive (12 models → 968 combinations), so the search is staged: health-check
every model, screen each drafter alone on a 6-scenario subset, measure what an analyze or verify step adds, prune
combinations that cannot reach the bar even optimistically, then confirm the survivors cheapest-first on the full
set. A drafter that clearly misses four times is given up. Spend is projected before each evaluation and capped
per call by the same ledger the service uses. The result is `selected.yaml` (model + fallbacks per step) and
`optimize.csv` (every combination tried).

## 8. Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| One gateway for every call | limits, retries, costs live in one place | a little indirection |
| Raw HTTP, no vendor SDKs | SDKs retry on their own and break cost and rate accounting | two small adapters to maintain |
| Retrieval without an LLM | free, fast, deterministic, testable | relies on good synonyms and the index |
| Supersession in a data file | 16 documents: a hand-checked map is exact and easy to change live | must be updated when a document is added |
| Code checks quotes before any LLM does | a string match cannot hallucinate | misses claims that misuse a real quote (the verify step's job) |
| Page-level chunks (~190 words), not one clause each | citations need pages; several documents (Word files, the redline) have no reliable clause numbering | a chunk can hold two rules; amended pages are linked whole |
| Strong model only where needed | drafting dominates quality; other steps are cheap or off | latency of one larger call |

## 9. Known limits

* Concurrency caps are per model; several models on one free account can still exceed the account's limit.
* The judge used in evaluation was not checked against human grading.
* Free-tier latency is high (p50 about 2 minutes) and providers have outages; the fallback chain and the request
  deadline bound the damage but cannot make a slow provider fast.
