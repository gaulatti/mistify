# Mistify: Unified AI Helpers

Mistify is a set of modular AI helpers for text analysis, clustering, classification, translation, and more. It provides a unified FastAPI service and reusable components for building advanced language and content workflows.

For detailed documentation, please visit the [Mistify Wiki](https://github.com/gaulatti/mistify/wiki).

## Features

- **Language Detection**: FastText-based, supports 176 languages, confidence scores
- **Content Classification**: Zero-shot (DistilBART), custom labels, GPU-accelerated
- **Translation**: Seamless M4T v2, Helsinki-NLP fallback, 100+ language pairs
- **Text Clustering**: Entity-aware, topic-gated, alias discovery, graph-based
- **Unified Analysis**: Combine detection, translation, and classification in one call
- **Durable Recorded Media Operations**: Authenticated, resumable transcription,
  diarization, and source-grounded summary orchestration
- **Modular API**: Use endpoints independently or compose for advanced workflows

## API Endpoints

Mistify exposes a unified FastAPI service with endpoints for each helper:

- `/detect` — Language detection
- `/classify` — Content classification
- `/translate` — Translation
- `/cluster` — Text clustering
- `/embed` — Generate sentence embeddings
- `/health` — Health check
- `/metrics` — private bearer-authenticated Prometheus metrics for monitoring
- `/media/operations` — private durable recorded-media submission and status API

> **Note:** `/analyze` is not exposed as an HTTP endpoint. Use the gRPC `AnalyzePosts` method for unified multi-step analysis.

Mistify also exposes gRPC on port `50000` for async operation submission and callback delivery:

Async operations use a Redis-backed at-least-once delivery contract. A worker
atomically moves each operation to an in-flight list, and removes it only after
the configured callback acknowledges the result. Exhausted callback attempts
return the original operation to the pending queue; interrupted in-flight work
is recovered when Mistify starts. Consumers must therefore keep callback
handling idempotent.

Recorded-media operations persist their lifecycle and each processing stage in
Redis. A restarted worker skips successful stages, retries only the failed
stage, and reuses terminal results when callback delivery is replayed. See
[MEDIA_OPERATIONS.md](MEDIA_OPERATIONS.md) for the request, output, retention,
and processor-adapter contracts.

Production stdout uses Docker's rotating local `json-file` driver. Operators
can follow enqueue, processing, callback retry, acknowledgment, requeue, and
startup recovery events with `docker logs -f mistify`; payload bodies and
credentials are not logged.

The retained CDK stack intentionally owns no CloudWatch Logs resources or
application log-writer grants. Deploying that stack removes the legacy
`/services/mistify` group; rollback and verification steps are documented in
[`infrastructure/README.md`](infrastructure/README.md).

**Mistify operations:**
- `mistify.operations.MistifyOperations/AnalyzePosts`
- `mistify.operations.MistifyOperations/DetectLanguage`
- `mistify.operations.MistifyOperations/ClassifyContent`
- `mistify.operations.MistifyOperations/TranslateText`
- `mistify.operations.MistifyOperations/EmbedText`
- `mistify.operations.MistifyOperations/ClusterPost`

**Monitor callback (called by Mistify):**
- `mistify.operations.MonitorIngest/ReceiveAnalysisResult`

For detailed API documentation, including request/response examples, please see the [API Documentation on the Wiki](https://github.com/gaulatti/mistify/wiki/Text-Clustering-API-Documentation).

## Monitoring

Mistify exposes comprehensive Prometheus metrics on the private `/metrics`
endpoint when `METRICS_BEARER_TOKEN` is configured. Scrapers must send
`Authorization: Bearer <token>`; missing or invalid credentials return `401`.
When the token is unconfigured, `/metrics` returns `404` and the rest of the
service remains available.

- **Request metrics**: Requests per minute, latency, errors
- **Processing metrics**: Posts analyzed per minute, batch sizes
- **GPU metrics**: Memory usage, utilization, anomaly detection
- **Failure tracking**: Timeouts, errors, retries by operation
- **Async workflow metrics**: gRPC submissions, Redis queue depth/events,
  worker outcomes, callback dependency attempts, retries, media queue age,
  and bounded media stage/outcome measurements

For detailed metrics documentation and example queries, see [METRICS.md](METRICS.md).

## MCP

Mistify carries a Model Context Protocol endpoint at `POST /mcp` with three
tools: `list_helpers`, `get_health` and `run_helper`. Callers sign in through
Pompeii with a bearer credential (a JWT or a `pmp_pat_` personal access token), and
`run_helper` writes only after a dry run and an exact confirm text. The
endpoint, its OAuth sign-in proxy (`/.well-known/oauth-authorization-server`,
`/oauth/*`) and its `mistify_mcp_*` metrics are described in
[docs/mcp.md](docs/mcp.md). The endpoint uses the official `mcp` SDK in stateless
JSON mode. Until the Pompeii Authorize client and the sign-in settings are
injected, credentials are refused `503` and the sign-in proxy answers `503`; the
owner items are listed in that document.

## Getting Started

### Prerequisites

- Python 3.8+
- Docker (for containerized deployment)

### Installation

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/gaulatti/mistify.git
    cd mistify
    ```

2.  **Install dependencies:**

    ```bash
    uv sync --frozen
    ```

    The required models will be downloaded automatically on first use. For a full offline installation, please refer to the [documentation on the wiki](https://github.com/gaulatti/mistify/wiki).

### Testing

Community splitting stops when a partition makes no progress or the existing
recursion depth limit is reached. Cohesive groups remain intact, even above
`big_community_size`; low-cohesion groups retain the existing singleton result.
`tests/test_clustering_recursion.py` covers both paths and the clustering worker
without loading model weights.

The suite under `tests/` is fixture-driven: it uses fakes for every model and
never contacts a network service, a model hub, or production.

```bash
# The required suite — the same command CI runs as a deployment gate.
uv run pytest -m "not slow"

# Everything, including model-dependent tests.
uv run pytest

# Only the model-dependent tests (downloads weights; not run in CI).
uv run pytest -m slow

# With coverage, as CI reports it (Linux; on macOS use the container script below).
uv run pytest -m "not slow" --cov
```

**On macOS arm64, run the suite with Python 3.11**, not 3.10:

```bash
uv run --python 3.11 pytest -m "not slow"
```

The lockfile resolves scipy 1.15.3 for Python 3.10 and 1.17.1 for 3.11+, and the
3.10 wheel fails to load on recent macOS arm64 (`__DATA/__thread_bss has a
zero-fill section type, but offset field is not zero`). That takes sklearn,
sentence-transformers and transformers down with it, so five test modules fail
collection for reasons unrelated to the code under test. Python 3.11 uses the
working wheel and the whole suite passes locally with real dependencies. CI
remains the gate and runs 3.10.

**Measure coverage on macOS in a Linux container.** `--cov` cannot be used
locally on macOS arm64: collection fails at `import torch`
(`NameError: name '_C' is not defined`), and importing torch early only exposes
a second failure, a PyO3 module initialised twice from `tokenizers`. Run the
required suite under coverage in a disposable Linux Python 3.10 container
instead, the same interpreter CI uses:

```bash
scripts/coverage-container.sh            # prints the term-missing report
scripts/coverage-container.sh tests/test_operations_queue.py   # extra pytest arguments
```

The script needs a running Docker daemon and streams the working tree into the
container (no bind mount), so it works with Colima and Docker Desktop alike. The
container, its virtualenv and its caches are discarded on exit. It reports
coverage; it does not change what CI measures, and CI remains authoritative.

Coverage counts branches as well as statements and measures every file under
`src/` except the protoc-generated gRPC stubs (omitted in `pyproject.toml`).
Coverage is gated: `fail_under = 99.9` in `[tool.coverage.report]` fails
`pytest --cov` below that total. The only uncovered statement is the retained,
unreachable `translator_model_name is None` guard in `src/helpers/models.py`.
Change the floor deliberately, in the PR that changes coverage; never lower it
to admit untested code.

Mark any test that needs real model weights or takes a long time with
`@pytest.mark.slow`. Unknown markers are rejected (`--strict-markers`), so a
typo fails rather than silently running the test in the required gate. There
are currently no `slow` tests; the CI job prints the live list in its run
summary so opted-out tests stay visible.

`test_translation.py` at the repository root is a hand-run diagnostic script
with no assertions. It is deliberately outside `testpaths` and is not part of
any suite; run it directly with `uv run python test_translation.py`.

#### CI and the deployment gate

`.github/workflows/tests.yml` runs the required suite on every pull request and
is called by both deployment workflows, so **a deployment cannot proceed after a
required test failure**:

| Workflow | Gate |
| --- | --- |
| `tests.yml` | `pull_request`, `workflow_call`, `workflow_dispatch` |
| `deploy.yml` | `build-and-push` and `deploy` both `need` `required-tests` |
| `build-base.yml` | `build-and-push-base` `needs` `required-tests`, and the app build and deploy chain from it |

The job installs Python 3.10 and the locked dependencies with
`uv sync --frozen`, references **no repository secrets**, and sets
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `LOAD_MODELS_ON_STARTUP=false`
so an accidental model download fails loudly instead of quietly slowing the
gate. Only the uv package cache is cached, keyed on `uv.lock`; model weights
(`~/.cache/huggingface`) are never cached.

### Running with Docker

The easiest way to run Mistify is with Docker. The Docker build pre-downloads all models, ensuring offline operation.

1.  **Build the Docker image:**

    ```bash
    docker build -t mistify-service .
    ```

2.  **Run the container:**
    ```bash
    docker run --memory=12g -e HTTP_PORT=$HTTP_PORT -p $HTTP_PORT:$HTTP_PORT -p $GRPC_PORT:$GRPC_PORT mistify-service
    ```

### Running with Docker Compose (Watch)

For local development with automatic syncing/rebuilds:

1. **Start the service:**

    ```bash
    docker compose up --build
    ```

2. **In another terminal, start watch mode:**

    ```bash
    docker compose watch
    ```

The API will be available on `http://localhost:$HTTP_PORT`.

### Running Locally

You can also run the FastAPI server directly with Uvicorn.

```bash
uv run python -m src.server
```

## Configuration

Configure the service using the following environment variables:

- `LANGUAGE_DETECTOR`: Language detector, `lid176` (default) or `glotlid` (GlotLID-v3, 2,000+ labels). Both are CPU fastText models; neither is placed on the GPU. An unknown value stops startup.
- `FASTTEXT_MODEL_PATH`: Path to the `lid176` model (default: `lid.176.bin`)
- `GLOTLID_MODEL_PATH`: Path to the GlotLID-v3 model when `LANGUAGE_DETECTOR=glotlid` (default: `glotlid_v3.bin`)

### Language detector (GlotLID-v3)

`glotlid` emits `<iso639-3>_<Script>` labels. `ScriptMergingDetector` sums probabilities of labels that differ only by script and returns plain language codes, so `/detect` keeps its `languages`/`probabilities` shape and top-k behaviour. Every label resolves to one explicit outcome (`src/helpers/language_detector.py::resolve_label`): a language the translator supports, a mutually intelligible supported relative (`UNSUPPORTED_TRANSLATION_FALLBACKS`), or declined (the original text is kept, as for `UNTRANSLATABLE_LANGUAGES`). `tests/test_language_detector.py` asserts this over the service's complete language inventory in every script shape, and a `slow` test asserts it over the downloaded model's full label list.

The model is downloaded on first start exactly like `lid.176.bin` (to `GLOTLID_MODEL_PATH`) from `https://huggingface.co/cis-lmu/glotlid/resolve/main/model_v3.bin`. CI never downloads it. Offline install: fetch `model_v3.bin` once, place it at `GLOTLID_MODEL_PATH` (for example in the image or a volume), and it is loaded without network access. To run the full-label check: `GLOTLID_MODEL_PATH=/path/model_v3.bin uv run pytest -m slow tests/test_language_detector.py`.
- `MIN_SCORE`: Minimum confidence score for classification (default: `0.30`)
- `MIN_MARGIN`: Minimum margin between top two scores (default: `0.10`)
- `TRANSFORMERS_OFFLINE`: Set to `1` to enforce offline mode for Hugging Face models (default in Docker).
- `HTTP_PORT`: HTTP server port used by FastAPI and Docker/Compose port mapping.
- `GRPC_PORT`: gRPC port used by the service listener and Docker/Compose mapping (default: `50000`).
- `METRICS_BEARER_TOKEN`: Required secret for the private `/metrics` endpoint.
  Production deployments source it from the GitHub Actions secret with the
  same name; the central `gaulatti/prometheus` scraper must hold that token.
- `MEDIA_OPERATION_BEARER_TOKEN`: Required secret for `/media/operations`.
- `EMBED_BEARER_TOKEN`: Secret for `/embed` (gaulatti/mistify#62). Unset answers `503` (route off); a missing or wrong `Authorization: Bearer` answers `401`. Callers outside this host must hold it.
  When blank or absent, all media-operation routes are hidden with `404`. It is
  a local/test override only. This change does not enable production; that
  requires a separate Secrets Manager-owned configuration integration rather
  than a workflow environment secret.
- `MEDIA_INPUT_ROOT`: Root beneath which immutable `file://` media sources may
  be read (default: `/media`). Sources outside this root are rejected.
- `MEDIA_MAX_BYTES`: Maximum accepted media size (default: `536870912`).
- `MEDIA_MAX_DURATION_SECONDS`: Maximum accepted duration (default: `14400`).
- `MONITOR_GRPC_CALLBACK_TARGET`: gRPC target (host:port) where Mistify sends `AnalyzePosts` results back to monitor (default: `localhost:50055`).
- `DOCKER_PLATFORM`: Optional Docker platform override for Compose builds/runs (default: `linux/amd64`). Useful on Apple Silicon when base images are amd64-only.
- `LOAD_MODELS_ON_STARTUP`: Set to `false` to start the API without eagerly loading models (fast boot; model-backed endpoints can return `503` until models are loaded by your runtime strategy).
- `TRANSLATION_ENABLED`: Set to `false` to skip loading translation models at startup (faster boot; `/translate` and translation in `/analyze` will return fallback/unavailable behavior).

## Pull request verification

Local agent review uses the shared `clouseau` skill with the developer's
authenticated coding harness and the `.clouseau-local.json` recipe; it needs no
CI provider keys. `AGENTS.md` owns the rule: run it against the final committed
change before opening a PR, repair findings, and publish the passing signed
receipt in the initial ready PR body. Never push directly to `main`.

Every PR runs:

- the required pytest suite (`-m "not slow"`) under coverage.py with branch measurement, using `.github/clouseau-coverage.rc` (no line exclusions) and Python 3.10 from the lockfile,
- the infrastructure build, tests and CDK synthesis,
- the workflow-contract tests in `.github/tests`.

The Clouseau gate is changed-line coverage (`coverage.mode: changed_lines` in
`.github/clouseau.json`) over every production Python file in `src`
(`coveragepy` format): every line and branch a PR adds or modifies must be
covered, and repository-wide line and branch coverage must not fall below the
base revision's, which CI measures by running the same suite on the base commit.
The base revision is the PR base on pull requests and `github.event.before` on a
push to `main` (the "Verify main" run). A push whose before revision is unusable
(a branch-creating push with an all-zero SHA, or a revision missing from the
checkout) fails with an explicit error rather than falling back to another gate.
New behaviour needs a test in `tests/`, never a coverage pragma. A PR that does
not meet the gate stays in human review and is merged by the owner rather than
automatically. The
existing `tests.yml` workflow remains the deployment gate and is unchanged.

A PR carrying an authenticated local review stamp is verified by the pinned
Clouseau engine without AI credentials; unstamped PRs use the CI reviewer.
Passing reviews receive a bot approval and native auto-merge. Unresolved
product-direction questions go to the owner, and changes to review controls need
the owner's `/approve-intent <head SHA>` comment. See [the purpose
contract](.github/clouseau.md). The CI engine is resolved from protected
Clouseau `main` at the start of each run (see
[automatic Clouseau CI upgrades](https://github.com/gaulatti/clouseau/blob/main/docs/automatic-ci-upgrades.md)).

CI needs these repository secrets: `DEEPSEEK_API_KEY` and `TYPESAFE_API_KEY` for
the CI reviewer, and `DEPLOYMENT_TOKEN` (a token with contents write access
from an identity other than `github-actions[bot]`) for automatic repairs.
