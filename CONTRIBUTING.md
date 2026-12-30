# Contributing to openextract

```bash
git clone https://github.com/Mellow-Artificial-Intelligence/openextract.git
cd openextract
uv sync --dev

uv run pytest               # offline; 100% coverage is enforced
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

Rust (from `rust/`; CI fails below 85% line coverage):

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
rustup component add llvm-tools-preview
cargo install cargo-llvm-cov --locked --version 0.9.4
cargo llvm-cov --locked --fail-under-lines 85
```

Create a branch from `main`, keep the change focused, and open a pull request. PRs
need a code owner's approval and a green `CI` check.

## Design

openextract is one small primitive: schema + model + source → a validated instance
of that schema. Keep it that way.

- **Add control without adding concepts.** Pydantic fields and validators express
  meaning and constraints, `instructions` guide one call, `media_type` overrides
  detection, and `Model` holds provider settings. A new public option needs a
  concrete need that none of these can serve.
- **Leave orchestration to the caller.** Fetching policy, preprocessing, batching,
  concurrency, and per-item result handling are ordinary Python around `extract`.
- **Speak HTTP directly.** Model requests use HTTPX. Do not add provider SDKs or
  other runtime dependencies.
- **Share code only when behavior is the same.** Keep provider differences explicit
  in their own builders and readers.

## Layout

| Module | Responsibility |
| --- | --- |
| `_extract.py` | `extract` and `extract_async`: resolve, load, request, validate, retry |
| `models.py` | `Model`, the provider table, and `resolve` |
| `_content.py` | Text, paths, URLs, and bytes become content with a media type. Encodings and adapted schemas are cached on that content for one extraction |
| `_providers.py` | General structured-output APIs |
| `_decisions.py` | Decisions APIs for closed-set schemas |
| `_openrouter_extractions.py` | OpenRouter's typed field API |
| `_schemas.py` | JSON Schema adapted to provider dialects |
| `_transport.py` | POST with bounded retries |
| `_diagnostics.py` | Every error message |

The three adapter modules share one interface: `request(schema, model, content,
instructions)` returns a path and a JSON body, and `parse(schema, model, payload)`
returns the validated result. To support a new API, add it to `API` and the provider
table in `models.py`, write its builder and reader, and register them.

## Tests

Tests check contracts through `extract` and `extract_async`, not the shape of private
helpers. The `provider` fixture in `tests/conftest.py` answers every HTTPX request
from a queue and records what was sent; `run` calls both entry points so one test
covers sync and async. Real HTTP is blocked, provider variables are cleared, and
retry delays are skipped.

`tests/fixtures/parity/` holds shared cases for media detection and provider
request encoding. `tests/test_parity.py` and `rust/tests/test_parity.rs` both
read those files, so a change that lands in only one implementation fails CI.
The Rust crate package does not include the repository-root fixtures; those
tests skip when the directory is absent, and `cargo package --locked` still
succeeds.

For a new adapter, cover the request body, media encoding, unsupported inputs,
refusals, and truncated output, and update the provider table and input-format
matrix in the README. `tests/test_provider_matrix.py` fails when that matrix
drifts from the adapters. Add a `ROUTES` entry for a new provider or API, and a
`FORMATS` entry plus matrix column for a new input format.

## Live provider checks

`tests/test_live.py` holds 62 opt-in cases that call real providers and can incur
charges: seven frozen invoices (PDF, PNG, JPEG, multi-page, and scanned) through four
routes in sync and async, plus strict-type and tagged-union checks. Each compares
every field with retries disabled.

| Route | Credentials |
| --- | --- |
| OpenAI Responses | `OPENAI_API_KEY` |
| Gemini | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Gemini through OpenRouter | `OPENROUTER_API_KEY` |

```bash
# Everything. uv loads .env; the library and pytest never do.
uv run --env-file .env pytest --live -m live --no-cov -v

# One provider and one fixture, in both modes.
uv run --env-file .env pytest --live -m live --no-cov -k "openrouter_gemini and degraded_scanned_pdf" -v
```

Without `--live` these cases are skipped even when credentials are present. With it,
a missing key fails the selected case and names the variable to set.

## Invoice extraction eval

[`tests/fixtures/invoices/EVAL.md`](tests/fixtures/invoices/EVAL.md) is the
copy-pasteable recipe that scores those same seven invoices field by field
(`exact` / `mismatch` / `missing` / `type_invalid`). It reuses the live harness
models and fixtures. Default `pytest` does not run it.

```bash
uv run --env-file .env python scripts/eval_invoices.py --live --output /tmp/invoice-eval.json
```

The write-up records models, fixtures, and how to date a snapshot. One run is
not a universal accuracy claim, and this repository does not publish invented
scores.

## Releases

Bump `version` in `pyproject.toml` and `rust/Cargo.toml` to the same value. Rust CI
fails when they differ. Run `uv lock`, then from `rust/` run `cargo check` and commit
`Cargo.lock` if the crate's own version in the lockfile changed. Move the
`[Unreleased]` notes in `CHANGELOG.md` into a dated section.

Merging the version bump does not publish. After that commit is on `main`, add the
`CARGO_REGISTRY_TOKEN` repository secret if it is not there yet, then push a tag
`v<version>` that points at that commit:

```bash
git checkout main
git pull
git tag vX.Y.Z
git push origin vX.Y.Z
```

`.github/workflows/release.yml` runs on that tag. The tag name must match `version`
in `pyproject.toml` and `rust/Cargo.toml`, and the tagged commit must be on `main`.
The workflow waits until the CI workflow for that commit has passed, then builds
the Python distributions in a job that only has contents read access. A later
job downloads those files, checks the SHA-256 digest, and signs build provenance
for the wheel and source distribution. The publishing job downloads the same
artifact ID, checks the digest again, publishes to PyPI, and creates the GitHub
release. After the Rust workflow for that commit has passed, it publishes the
`openextract` crate with `cargo publish --locked`. CLI archives are built in
jobs that only have contents read access. Another job downloads those archives
and signs their provenance, then a later upload job attaches them with
`SHA256SUMS`.
The targets are `x86_64-unknown-linux-musl`,
`aarch64-unknown-linux-musl`, `x86_64-apple-darwin`, `aarch64-apple-darwin`, and
`x86_64-pc-windows-msvc`. Linux archives are static musl binaries. The Windows
archive is built with the static CRT.

Do not push the tag before the version bump is on `main`. Pushing `v<version>` is
what starts the release. PyPI trusted publishing is already configured for this
workflow; the only release secret is `CARGO_REGISTRY_TOKEN`.

Publishing the crate reads that secret. Create a crates.io API token that is
allowed to publish a new crate (the first release creates `openextract`) and add
it before pushing the tag. The workflow checks that the secret is present before
it publishes to PyPI or creates the GitHub release. If the secret is missing, the
run fails, names the secret, and publishes nothing. Add the secret, then re-run
the workflow.

Check the finished release on PyPI, at
`https://crates.io/crates/openextract/<version>`, and on the GitHub release
`v<version>` (five archives and `SHA256SUMS`). `sha256sum --ignore-missing -c SHA256SUMS`
checks the archives you downloaded. Verify build provenance for the Python
distributions and CLI archives with the commands in [SECURITY.md](SECURITY.md).

Pull requests that change `rust/`, `.github/scripts/package-cli.sh`, or
`.github/workflows/release.yml` run the same packaging script for
`x86_64-unknown-linux-musl`, then check the archive contents, `SHA256SUMS`,
and `openextract --list-providers`. That job does not publish and does not
use release secrets.

## Dependencies

`[tool.uv] exclude-newer` in `pyproject.toml` refuses any package version published
after that date, which protects against short-lived compromised releases.
Python dependencies are never upgraded automatically. To upgrade, move the date to at least
24 hours ago, run `uv lock --upgrade`, and open a pull request.

Cargo updates under `rust/` arrive as grouped weekly Dependabot pull requests.
The Dependency audit workflow scans both lockfiles for known advisories.

The `package` CI job builds the wheel and source distribution, installs each with
only the locked runtime dependencies, and runs `scripts/check_package.py`. That
script fails when the wheel, the installed package, or the installed runtime outgrows
its limit, or when the set of dependencies changes, then imports the package and
runs a first extraction with networking blocked. Raise a limit only in a pull request
that shows the measurements and the reason.

The `test-minimum` CI job installs each `[project.dependencies]` entry at the
lower bound declared in `pyproject.toml` and runs the offline test suite. Keep
those bounds as simple `name>=version` requirements so the job can read them.
