# RAG CI/CD — GitHub Actions, Docker and an evaluation gate

A question-answering service over equipment manuals, built around the delivery pipeline: every change is linted, unit-tested, built into container images, started with Docker Compose, smoke-tested, and **scored against a golden question set before it can ship**. Images go to GitHub Container Registry, and a deploy workflow rolls out to Azure Container Apps with an automatic rollback if the live checks fail.

[![ci](https://github.com/srikanthot/rag-cicd-github-actions-docker/actions/workflows/ci.yml/badge.svg)](https://github.com/srikanthot/rag-cicd-github-actions-docker/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![docker](https://img.shields.io/badge/docker-compose-2496ED) ![azure](https://img.shields.io/badge/deploy-Azure%20Container%20Apps-0078D4)

![UI](docs/ui.png)

## Pipeline

```mermaid
flowchart LR
  PR[push / PR] --> T[lint + format<br/>pytest, 90% coverage<br/>py3.11 and 3.12]
  PR --> A[pip-audit<br/>report only]
  T --> C[build API + UI images]
  C --> S[docker compose up<br/>wait for healthchecks]
  S --> SM[smoke test]
  SM --> G{evaluation gate<br/>golden set}
  G -- fail --> X[block merge]
  G -- pass on main --> R[release: push images to GHCR<br/>SHA + main tags, SBOM, provenance]
  R --> D[deploy workflow<br/>manual, staging / production]
  D --> L{smoke + eval gate<br/>on the live URL}
  L -- fail --> RB[roll back to previous image]
```

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | push to main, pull requests | Ruff lint and format check, tests with a 90% coverage floor on Python 3.11 and 3.12, dependency audit, image builds, Compose smoke test, evaluation gate |
| `release.yml` | CI succeeded on main, or a `v*` tag | Builds and pushes `api` and `ui` images to `ghcr.io/<repo>/…` with SBOM and provenance attestations |
| `deploy.yml` | manual (`workflow_dispatch`) | Azure login over OIDC (no stored secret), updates the Container App image, runs the smoke test and evaluation gate against the live URL, restores the previous image on failure |
| `dependabot.yml` | weekly | Updates for pip packages, GitHub Actions and Docker base images |

## The evaluation gate

`ragservice/evalgate.py` sends each question in `evals/golden.jsonl` to `/api/chat` and grades the reply:

- **answer cases** must be grounded, contain every required value (e.g. `65 A`, `2 feet 7 inches`) and cite the expected manual;
- **refuse cases** (a rating that isn't in any manual, off-topic questions) must *not* be answered.

The gate fails if the pass rate drops below 90% **or any case marked critical fails**, whatever the overall rate. It writes a table of failures to the job summary and a JSON report as a build artifact. It uses only the standard library, so the same command runs in CI, against a local stack, or against a deployment.

Current results with the local provider:

| Set | Cases | Result |
|---|---|---|
| Golden (`evals/golden.jsonl`, blocking) | 26 | 26/26, no critical failures |
| Held-out (`evals/holdout.jsonl`, report only) | 14 | 13/14 |

The held-out set was written after the golden set was passing. Its first run was 12/14: it answered "PPE category 3" (no such category in the manual) because the number check looked at all retrieved text, where "Step 3" matched. The check now requires the question's numbers to appear in the chunk the answer is built from. The remaining miss is a safe one: "how far should the operator stand during remote racking" is refused at relevance 0.49 against a 0.50 threshold.

## The service

`ragservice/` is a FastAPI app with two interchangeable providers:

| | `RAG_PROVIDER=local` (default) | `RAG_PROVIDER=azure` |
|---|---|---|
| Retrieval | BM25 over `data/corpus.jsonl`, section headings weighted, a small synonym map | Azure AI Search: keyword + vector, optional semantic ranker |
| Answer | Extractive: the best-matching sentences, each with its source number | Azure OpenAI with a cite-every-fact prompt |
| Links | none | Signed Blob Storage URL opened at the cited page |
| Needs | nothing | Azure OpenAI and AI Search (Storage optional) |

The local provider exists so the exact image that ships can be tested in CI with no cloud account or API cost. Both providers return a relevance score in 0–1, so one grounding gate works for both:

- the top-ranked chunk must clear `SCORE_THRESHOLD` (default 0.5);
- every number in the question (a kVA rating, a voltage, a model number) must appear in that chunk, so "2500 kVA" is refused instead of being answered from the 750 kVA row.

Endpoints: `GET /health` (liveness, used by the container healthcheck), `GET /ready` (index reachable and non-empty; 503 otherwise), `POST /api/chat`. Logs are one JSON object per line with a request id that is also returned in the `x-request-id` header.

The bundled corpus is synthetic: passages from five fictional Contoso Energy manuals (pad-mounted transformer, switchgear, fuse selection, electrical safety, standby generator), written by `scripts/build_corpus.py`.

## Run it

```bash
# containers (API on :8000, UI on :8501)
docker compose up --build

# or directly
pip install -e ".[dev,ui]"
uvicorn --factory ragservice.api:app_factory --port 8000
API_URL=http://localhost:8000 streamlit run ui/app.py

# checks
scripts/smoke.sh http://localhost:8000
python -m ragservice.evalgate --base-url http://localhost:8000
pytest --cov
```

### Azure

```bash
cp .env.example .env            # set RAG_PROVIDER=azure and the Azure values
pip install -e ".[azure]"
python -m ragservice.ingest_azure --pdf-dir ./manuals --recreate   # creates the index and uploads chunks
docker compose up --build
```

`ingest_azure` creates the index (HNSW vector field, optional semantic configuration), chunks each PDF page with overlap, embeds the chunks and uploads them in batches. Chunk ids are deterministic, so a re-run updates documents in place. For the deploy workflow, set the GitHub environment variables listed at the top of `.github/workflows/deploy.yml`, and point `EVAL_CASES` at a case file written for the documents in your index.

## Layout

```
ragservice/
  api.py            FastAPI app, request ids, JSON logs
  rag.py            rewrite -> retrieve -> gate -> generate -> cite
  gating.py         relevance threshold + number grounding
  providers/        local.py (BM25, extractive) and azure.py (AI Search, OpenAI, Blob SAS)
  evalgate.py       golden-set release gate
  ingest_azure.py   PDF -> chunks -> embeddings -> Azure AI Search
data/               corpus.jsonl, synonyms.json
evals/              golden.jsonl (blocking), holdout.jsonl (report only)
docker/             api.Dockerfile (multi-stage, non-root), ui.Dockerfile
ui/app.py           Streamlit chat with citations
scripts/            smoke.sh, build_corpus.py
```
