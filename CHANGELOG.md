# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Breaking changes are called out explicitly in the relevant release section.
Deprecations should be listed with the replacement path and expected removal
timing when that is known.

## [Unreleased]

### Added
- Shared fixtures in `tests/fixtures/parity/` drive Python and Rust tests for
  media detection and provider request encoding, so the two implementations
  stay aligned. The Rust crate package omits those repository-root files; the
  parity tests skip when they are absent.
- Bedrock Converse sends DOC, DOCX, XLS, and XLSX as document blocks, matching
  the formats the API accepts. PPT, PPTX, and OpenDocument stay unsupported.
- DeepSeek as a built-in provider (`deepseek:`) in the Python library and the
  Rust crate. Requests use the Responses API with JSON Schema output over plain
  HTTP. Chat Completions `json_schema` is not used, because that endpoint
  accepts only `text` and `json_object`. Text and PNG, JPEG, GIF, and WebP
  images are encoded; PDFs and other files are rejected locally.
- The standalone Rust CLI can write shell completion scripts generated from its
  clap definition: `openextract --completions bash|zsh|fish|powershell`.
  `elvish` is also accepted. Completions do not require a model, schema, or API
  key. Existing flags and arguments are unchanged.
- Mistral OCR (`api="mistral-ocr"`) accepts the image formats Mistral documents
  for `/v1/ocr`: JPEG, PNG, AVIF, TIFF, GIF, HEIF, HEIC, BMP, and WebP. Images
  are sent as `image_url`; PDFs still use `document_url`.
- An opt-in invoice extraction eval (`scripts/eval_invoices.py`) scores the
  frozen fixtures field by field using the existing live harness models.
  Default pytest stays offline. See `tests/fixtures/invoices/EVAL.md`.
- Bedrock Converse accepts inline video in MKV, MOV, MP4, WebM, 3GP, FLV, MPEG,
  MPG, and WMV. Empty clips are rejected before any model request. The adapter
  rejects other video types and payloads whose base64 encoding is 25 MB or
  larger, matching the Converse
  [`VideoSource`](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_VideoSource.html)
  limit. Python now types `.3gp` and `.3gpp` files as `video/3gpp`.
- Together AI as a built-in provider (`together:`) over plain HTTP. Extraction
  uses Chat Completions JSON Schema by default, accepts `stop` and `eos` finish
  reasons, and encodes text, images, and WAV. PDF and MP3 inputs are rejected
  locally. The key is read from `TOGETHER_API_KEY`.
- The README documents which adapters encode which input formats. A test fails
  when that matrix drifts from the implementation.
- The README (and the PyPI long description it feeds) and the docs site
  introduce the Rust CLI: `cargo install --path rust`, a field example, and a
  link to `rust/README.md`. A Rust CI badge sits with the Python one. crates.io
  and prebuilt release binaries are described as coming with the next release,
  without links to artifacts that are not published yet.
- `examples/recipes.py`: copy-paste patterns for splitting a long document,
  running `extract_async` with a concurrency cap, and continuing when one item
  fails. The PDF splitter is illustrative and needs `pypdf`, which this package
  does not depend on. openextract will not grow a batch framework.
- Rust CI runs the test suite on `windows-latest`, the same OS the release
  workflow uses to build the Windows binary.
- Dependabot opens weekly pull requests for GitHub Actions. Python dependencies
  stay on the manual `exclude-newer` embargo.
- Python CI runs the offline test suite on `macos-latest` and `windows-latest`
  as well as Ubuntu. Lint and the package smoke job stay on Ubuntu.
- Rust CI measures line coverage with `cargo llvm-cov` on Ubuntu and fails
  below 85%. The floor sits slightly under the 86.69% measured after tests for
  schema validation, `--field` shorthand, CLI usage errors, and typed
  OpenRouter metadata.
- Pull requests that change the Rust crate, CLI packaging script, or release
  workflow build a Linux musl CLI archive, check its contents and checksum,
  and run the packaged binary. The check does not publish and needs no secrets.
- A weekly Dependency audit workflow scans the locked Rust and Python graphs
  for known security advisories. Dependabot also opens grouped weekly pull
  requests for Cargo updates under `rust/`.
- Python CI runs the offline test suite against the minimum `httpx` and
  `pydantic` versions declared in `pyproject.toml`, on Python 3.12 and 3.13.
  The job reads those floors from the package metadata.

### Changed
- Empty sources are rejected before any model request in the Python library
  and the Rust crate/CLI. A source is empty when the loaded content has no
  bytes, or when text is only whitespace. Non-text payloads with any bytes
  are still sent. Python raises `ValueError`; Rust returns `InvalidConfig`
  (CLI exit code `2`).
- Validation retries reuse the loaded source encoding and adapted request schema
  from the first attempt. Request bodies stay the same, and the cached encoding
  is dropped when the extraction finishes.
- Together reuses the Chat Completions builder and readers. Installed size is
  111,470 bytes. The package cap is 120,000 bytes so the open DeepSeek provider
  and Bedrock document support can land without another emergency bump.
  `package_bytes` includes METADATA, which embeds the README.
- The wheel size cap is 42,000 bytes. DeepSeek plus the current `main` adapters
  measure 40,952 bytes.
- Text sources are decoded from a byte order mark when one is present, then
  from a charset declared on `media_type` or the URL `Content-Type`, then as
  UTF-8. Invalid sequences raise `ValueError` in Python and `InvalidConfig` in
  Rust instead of being replaced with U+FFFD. UTF-16 and UTF-32 files that
  start with a BOM are recognized as text. Pass
  `media_type="text/plain; charset=windows-1252"` (or the matching charset)
  for legacy encodings that have no BOM. Rust `Content` now stores the
  declared `charset`, and `Content::text()` returns `Result` so a decode
  failure cannot be ignored.
- The Rust crate updates `jsonschema` from 0.29 to 0.67, with `base64` 0.23,
  `httpdate` 1.0.4, `thiserror` 2.0.24, and `tokio` 1.55. Local validation
  error messages, draft detection, and format checks stay the same. The
  minimum supported Rust version remains 1.88.
- `extract_async` reads local files in a worker thread, so a slow disk read
  does not block the event loop. Missing files and other read errors still
  raise the same exceptions as `extract`. Cancelling the call while a file is
  being read raises `CancelledError` without waiting for the read to finish.
- Vulnerability reports go to GitHub private vulnerability reporting
  (Security, then Report a vulnerability) instead of maintainer email.
- The release workflow now requires the `CARGO_REGISTRY_TOKEN` repository
  secret before publishing to PyPI or creating the GitHub release. A missing
  crates.io credential fails the run without publishing.

### Fixed
- Python types `.webp` paths as `image/webp` even when the system MIME table
  omits that extension, matching Unix and the Rust crate. Windows otherwise
  fell through to sniffing and could treat a `.webp` file as text.
- Reading a directory path raises `IsADirectoryError` on Windows, matching
  POSIX, instead of `PermissionError`.
- Explicit `media_type` values are classified by the lowercase type and subtype.
  Case, surrounding space, and parameters such as `charset` no longer make a
  supported type look unsupported. The Python library and the Rust crate apply
  the same rule.
- Gemini prompt blocks and early generation stops now report `blockReason` or
  `finishReason`, plus any blocked safety categories, in both the Python library
  and the Rust crate. These failures still fail immediately without a validation
  retry. Error messages omit candidate text, finish messages, and other document
  content.
- HEIC, HEIF, AVIF, and M4A files are classified from their ISO-BMFF `ftyp`
  brands in both the Python library and the Rust crate. Those files share the
  MP4 container, so leading-byte detection previously labeled them `video/mp4`.
  Other `ftyp` files stay `video/mp4`.
- The Rust CLI writes `--output` through a temporary file and rename, so a
  failed write no longer truncates an existing result file. `--output` is
  rejected when it refers to the input document or schema file, including
  equivalent paths, symlinks, and hard links.

### Security
- After the release build jobs finish, separate jobs sign GitHub artifact
  attestations for the Python wheel and source distribution and for each CLI
  archive. Users can verify a downloaded file with `gh attestation verify`.
- Python source-URL downloads must finish within 30 seconds. HTTPX's 30 second
  timeout still applies to each connect, read, write, and pool wait, and a
  separate deadline now covers the whole download, including redirects. A
  server that sends data slowly can no longer keep the download open
  indefinitely. The error is `ExtractionError` and does not include the URL.
- Locked `serde`, `serde_core`, and `serde_derive` move from yanked 1.0.229 to
  1.0.230. The yank is not a RustSec advisory. Manifest constraints are
  unchanged.
- Python source-URL downloads match the Rust port. The body is streamed and
  capped at 50 MiB, including when `Content-Length` is missing or smaller than
  the body. A declared length above the cap is rejected before the body is
  read. At most three redirects are followed, and only to the same host and
  port. An `http` to `https` upgrade on the default ports is allowed.
  Credentialed targets, other schemes, `https` to `http` downgrades, other
  ports, and redirect loops are rejected. A redirect to another host that
  previously succeeded now raises `ExtractionError`.

## [2.5.1] - 2026-12-04

### Added
- First release that publishes the Rust crate to crates.io and attaches
  prebuilt `openextract` CLI binaries to the GitHub release. v2.5.0 was tagged
  before that workflow existed, so that release has neither. The archives are
  Linux x86_64 and aarch64 (static musl), macOS x86_64 and arm64, and Windows
  x86_64, plus `SHA256SUMS`. Publishing the crate uses the
  `CARGO_REGISTRY_TOKEN` repository secret. A missing secret fails that job
  only; the PyPI publish still completes.

## [2.5.0] - 2026-11-25

### Added
- Rust port under `rust/`: an async library crate and a standalone `openextract` CLI.
  The CLI prints JSON on stdout and diagnostics on stderr, and calls every provider
  over plain HTTP with rustls. Rust CI pins the toolchain, checks the 1.88 MSRV,
  and keeps the crate version in lockstep with this package.

### Changed
- Rust source-URL downloads are capped at 50 MiB. `Content-Length` is checked
  before the body is read, and the body is streamed so a missing or short header
  cannot exceed the cap. Redirects are limited to three and must stay on the
  original host and port, including a rejection of credentialed targets,
  `file:` URLs, and redirect loops.

## [2.4.0] - 2026-11-18

### Changed
- Redesigned the landing page around a 3D walkthrough of a single extraction, from
  source document through schema to typed result.

## [2.3.0] - 2026-11-18

### Added
- Gemini spreadsheet selection through `Model(settings={"spreadsheetMetadata": ...})`
  for XLSX, XLS, and ODS inputs, without new dependencies or extraction arguments.
- Value equality, immutability, and a readable `repr` on `OpenRouterField`.

### Changed
- Simplified adapter boundaries, retry loops, header resolution, and error formatting
  internally, with no change to the public extraction API.

## [2.2.0] - 2026-11-16

### Added
- Gemini Decisions through the `gemini-decisions:` prefix or
  `Model(api="gemini-decisions")`, filling `bool`, `Literal`, and `Enum` schemas
  from text, images, and PDFs.
- Mistral document annotations through `Model(api="mistral-ocr")`, for typed
  extraction from PDFs, including scans.
- `Model(output_mode="json_schema")` for Anthropic Messages, using native JSON
  outputs instead of a forced tool call. Tool calling remains the default.
- Office and OpenDocument inputs for Gemini `generateContent`.

### Changed
- Rebuilt the internals around three adapter families that share one interface,
  with about a sixth less source and no change to the public API.
- The README now covers everything the separate example guides did, and those
  guides are removed. The first-extraction examples use `openai:gpt-6.1-sol`
  ahead of the December 11, 2026 shutdown of `gpt-5`.
- A few Decisions error messages are reworded. Exception classes and attributes
  are unchanged.

### Fixed
- Office and OpenDocument paths and URLs are recognized by their extension on
  every platform, instead of depending on the operating system's media type table.

## [2.1.0] - 2026-11-11

### Added
- OpenRouter Extractions support in `extract` and `extract_async`, selected
  automatically for known models using the `openrouter:` prefix. Flat Pydantic
  schemas map to native typed fields, with optional access to confidence scores,
  source spans, and other provider metadata through `include_metadata=True`.

## [2.0.0] - 2026-11-10

### Changed
- Simplified the GitHub Pages site to a compact, responsive layout with
  installation, one self-contained extraction example, and documentation links.
- Made the first extraction self-contained with an inline fictional invoice, a
  supplied text fixture, single-provider setup, and matching README and landing
  page examples checked offline.

### Changed (breaking)
- Plain string sources are now document text, encoded to UTF-8 automatically.
  HTTP(S) strings remain URLs; use `pathlib.Path` or another `os.PathLike` for
  local files. Raw bytes remain supported. This applies to sync and async calls
  across general and Decisions adapters.
- Replaced Pydantic AI and every provider SDK dependency with direct HTTPX
  adapters. Pydantic remains the schema and validation interface. Install plain
  `openextract`; provider extras have been removed.
- Configured Pydantic AI model objects are no longer accepted. Use
  `openextract.Model` for API selection, custom endpoints, keys, headers,
  generation settings, timeouts, and retry budgets.
- Provider support is explicit: Responses, Chat Completions, Anthropic Messages,
  Gemini, local Ollama, Cohere V2 Chat, Bedrock Converse, and the existing OpenAI
  and OpenRouter Decisions APIs. Bedrock uses bearer tokens or caller-supplied
  HTTPX authentication; AWS SDK credential discovery and signing are not bundled.
- Model HTTP requests retry transient errors twice by default; general extraction
  retries Pydantic validation once. Refusals and incomplete output fail immediately.

### Added
- Saved seven synthetic invoice fixtures and expected results, with offline
  checksum/data checks and a 56-case opt-in provider matrix over OpenAI, Gemini,
  Anthropic, and Gemini through OpenRouter. `pytest --live` enables actual API
  calls; normal tests block unmocked HTTPX transports and CI excludes live tests.
- Optional `Model(output_mode="json_schema")` for compatible Chat Completions
  endpoints, including Gemini through OpenRouter. Uses a strict `response_format`
  schema instead of a forced extraction tool; tool calling remains the default.
- Provider details on `ModelError`: HTTP status, error code, provider name, and
  normalized/native finish reasons when available. Error messages include selected
  upstream messages with known credentials redacted.
- Optional `client` argument on `extract` and `extract_async`, supporting reusable
  caller-owned HTTPX clients without closing them or using them for source URLs.
- HTTP request/response contract tests covering all adapters, retries, errors,
  schema validation, and custom configuration without live provider requests.

### Deprecated
- `ProviderNotInstalledError` remains importable for compatibility, but HTTP
  adapters never raise it.

### Fixed
- Convert nested tagged unions to supported strict JSON Schema for OpenAI
  Responses and Chat Completions JSON Schema output, preserving Pydantic's final
  discriminator validation.
- Validate decoded tool inputs as JSON so strict dates, decimals, and other
  JSON-representable types work consistently across general adapters. Add six
  opt-in live schema regression cases alongside the 56 invoice checks.
- Make operational errors readable and actionable with labeled provider details,
  field validation summaries, attempt counts, and recovery suggestions. Preserve
  structured error attributes and chained diagnostics, redact known credentials,
  and omit raw values from validation summaries and retry feedback.
- Surface provider error envelopes and Chat Completions generation failures in
  HTTP 200 responses as `ModelError`, preserving reasons such as
  `MALFORMED_FUNCTION_CALL` rather than reporting a generic schema failure.
- Accept complete forced Chat Completions tool calls with `finish_reason="stop"`,
  as observed with direct OpenAI calls. Refusals, truncated output, and responses
  without the expected extraction tool call remain rejected.

## [1.2.0] - 2026-10-25

### Added
- OpenAI Decisions support through `openai-decisions:gpt-6-luna` in `extract`
  and `extract_async`, for `bool`, `Literal`, and `Enum` schemas over text and
  images. Uses `OPENAI_API_KEY` without an additional provider SDK.

### Changed
- Restyled the GitHub Pages site using Mellow's palette, typography, and line
  artwork, with a shorter introduction, one code example, and collapsible reference.

## [1.1.1] - 2026-10-15

### Changed
- `pydantic-ai-slim` is now capped below 3, so a future major release cannot
  reach installs before openextract is tested against it.

## [1.1.0] - 2026-10-15

### Added
- `extract` and `extract_async` accept OpenRouter decision models such as
  `openrouter:typesafe/jev-1.14`. They fill schemas made of `bool`, `Literal`,
  and `Enum` fields from text or images through OpenRouter's Decisions API.

## [1.0.0] - 2026-09-22

### Removed (breaking)
- openextract is now a single function. The public API is `extract`,
  `extract_async`, and four exceptions: `ExtractionError`, `ModelError`,
  `SchemaValidationError`, and `ProviderNotInstalledError`.
- Removed agents, remote agents, and `openextract.auth`; swarms and reducers;
  extraction styles; `Extractor` / `AsyncExtractor` sessions; `extract_many*`
  batching; `extract_with_usage*` / `extract_with_result*`; `RetryPolicy` and
  built-in retries (provider SDKs retry on their own); page selection,
  citations, confidence, and windowing; the `openextract` CLI; the `pdf`
  extra; and the `python-dotenv` dependency.
- Removed `ExtractionInput`, `ExtractionResult`, `ExtractProgress`, `Usage`,
  `total_usage`, `Citation`, `citations_by_field`, `filter_citations`,
  `field_confidence`, `schema_from_json`, `InputFileError`,
  `InputTooLargeError`, `UrlFetchError`, and `RemoteAgentError`. A failed URL
  fetch now raises `ExtractionError`, and a missing local file raises
  `FileNotFoundError`.
- Removed URL SSRF host validation, the input size limit, and every
  `OPENEXTRACT_*` environment variable. See `SECURITY.md`.

### Changed (breaking)
- The signature is `extract(schema, model, source, instructions=None, *,
  media_type=None)`. `input_file` is renamed to `source`, and file-like objects
  are no longer accepted (pass `bytes` instead).
- `media_type` is now optional for `bytes` too. It is inferred from the file
  extension, then the URL's `Content-Type`, then the content's leading bytes.

## [0.15.0] - 2026-09-18

### Added
- Optional `language` on extract APIs, sessions, batch, and swarm
  (`str | None = None`). A BCP-47-ish tag or plain name (`en`, `es`, `fr`)
  appends a short instruction that the document’s primary language is that
  value and field values should preserve that language/script (do not
  translate unless the schema or instructions ask). `None` (default) is
  unchanged. Empty values raise `ValueError`. CLI `--language TAG`.
- Optional `pages` on extract APIs, sessions, batch, and swarm
  (`Sequence[int] | None = None`). Default `None` keeps every page. When set,
  only those 1-based PDF pages are considered for local parse-then-window and
  citation grounding (`direct` parses when `pages` is set). Out-of-range
  numbers are ignored; if none remain, `ValueError`. Invalid values raise
  `ValueError` at call time. CLI `--pages RANGE` accepts compact syntax such
  as `1-3,5,8` (empty/invalid tokens exit `1`). No extra package. Boxes are
  still never invented.
- CLI `--out PATH` writes the JSON / JSONL / `repr` payload to a file
  instead of stdout (create/overwrite). Progress, warnings, and errors stay
  on stderr. The parent directory must already exist (exit `1` otherwise).
  Default (flag omitted) is unchanged stdout. Single-file and
  batch/directory runs both apply.
- CLI `--schema` accepts a JSON Schema file path (`.json`, or an existing file
  that parses as a JSON Schema object) in addition to `module:ClassName`.
  Missing files, invalid JSON, and non-object schemas exit `1` with a clear
  error. Agent-declared schemas and swarm flags are unchanged.
- `style='form'` (`ExtractionStyle.FORM`) for forms, receipts, and other
  labeled key-value documents. Same media path as `direct`, with
  labeled-field instructions (keep labels/values as written; null for
  missing fields; preserve nested sections; do not summarize). PDFs reuse
  the local parse-then-window path so fields across pages merge, matching
  `table`. No extra package. Boxes are still never invented (`cite=True`
  for parser-backed citations). CLI `--style form`. Example:
  `examples/advanced/extraction_styles.py`.
- `style='table'` (`ExtractionStyle.TABLE`) for invoices, statements, and
  other line-item documents. Same media path as `direct`, with row-oriented
  instructions. PDFs reuse the local parse-then-window path so rows across
  pages merge. No extra package. Boxes are still never invented (`cite=True`
  for parser-backed citations). CLI `--style table`. Example:
  `examples/documents/line_item_extraction.py`.
- CLI directory inputs: pass a folder of files to extract as a batch via the
  existing `extract_many` path. Non-recursive by default; `--recursive` walks
  subdirectories. Hidden names and files with no guessed MIME type are
  skipped (or included when `--media-type` is set). JSON/JSONL and `--cite`
  use the same batch shapes as an explicit file list.
- `on_progress` on `extract*` / sessions / batch / swarm reports parse-window
  progress for long documents. The callback receives `ExtractProgress`
  (`current`, `total`, `page`, `pages`) immediately before each window is
  sent to the model. Default `None` is unchanged (silent). CLI `--progress`
  now writes `progress: window N/M (page P)` on stderr for a single input;
  batch per-item completion lines are unchanged.
- Heuristic field **confidence** on `Citation` when `cite=True`. Grounding
  stamps `confidence` (`[0, 1]`) and `match` (`exact`, `numeric`, `fuzzy`,
  `value`, `page`, or `quote`) from quote/value match strength against the
  local parse (or quote↔value agreement when there is no parse). This is
  **not** a model-provided probability; model `confidence` payloads are
  ignored. `Citation.as_dict()` is `{field, quote, page, bbox, confidence,
  match}` (`null` when unstamped). CLI `--cite` adds `confidence` / `match`
  when present. ExtractBench `as_field_citation()` is unchanged (no extra
  keys). Default `cite=False` is unchanged. Boxes are still never invented.
- Optional additive `cite_min_confidence` on extract APIs, sessions, batch,
  and swarm (`float | None = None`). Default `None` keeps every citation.
  When `cite=True` and a `[0, 1]` threshold is set, citations whose
  heuristic `confidence` (the local grounding score, not a model payload) is
  `None` or below the threshold are dropped after grounding. Extracted field
  values and `match` labels on kept cites are unchanged. Invalid values
  raise `ValueError` at call time. CLI `--cite-min-confidence FLOAT` (only
  meaningful with `--cite`). ExtractBench `as_field_citation()` is unchanged.
  Default `cite=False` is unchanged.

### Changed
- Usage parsing only follows attributes that are actually defined, so
  auto-vivifying test doubles no longer explode `_usage_from_result` into a
  multi-minute (or hung) walk. CI test jobs time out at 5 minutes and rematch
  once on failure or cancellation (timeout / runner eviction), not failure
  only.
- CLI `--cite` JSON/JSONL citations serialize via `Citation.as_dict()`
  (`{field, quote, page}` plus optional `bbox`).
- `SchemaValidationError` messages list each failing field path and expected
  type (for example `lines[0].qty: expected int, got str`) instead of dumping
  the raw Pydantic error. Additive `.errors` holds `{field, expected, received}`
  mappings.

## [0.14.0] - 2026-09-12

### Added
- `Citation.as_dict()` returns a JSON-stable `{field, quote, page, bbox}`
  payload (`bbox` is a list of four floats or `null`). Boxes stay
  parser-backed; `as_field_citation()` ExtractBench mapping is unchanged.
- CLI `--cite` requests per-field citations via the same `cite=True` library
  path (parse-then-extract when the PDF extra is available). JSON and JSONL
  include a `citations` array of `{field, quote, page}` objects with optional
  `bbox`. An injected agent still raises `ValueError`, as in the library.
- Example and guide notes for `cite=True`:
  `examples/advanced/extract_with_citations.py` shows `extract_with_usage` /
  `extract_many_with_results`. Citation docs spell out parser-backed boxes
  (never invented) and the ExtractBench `FieldCitation` mapping.
- `SwarmResult.citations` when `cite=True`: reduced per-field spans that
  support `output`. `first` keeps the leading agent's citations; `merge` and
  `vote` keep the first citation whose agent's field value equals `output`.
  Per-agent citations stay on each `ExtractionResult`. `extract_swarm*` still
  returns the schema instance.

### Changed
- ExtractBench docs: latest smoke notes that `0.13.1+` includes page/word
  grounding fixes (#220); the published 6-doc numbers remain the pre-fix
  `0.13.0` run (page F1 0.24). A fresh smoke has not been published; the
  gate is still unmet until that run.
- Docs: citation guidance in the guide and agent contract now covers page
  remap, value-backfill, and parser-backed boxes (`openextract[pdf]`).

### Fixed
- Release publish accepts hatchling wheels that emit Metadata-Version 2.5
  (`pypa/gh-action-pypi-publish` v1.14.2 / Twine 7). 0.13.1 build succeeded
  but PyPI upload failed on the older action pin.

## [0.13.1] - 2026-09-11

### Fixed
- ExtractBench page/word grounding: one-page windows remap model `page=1` /
  missing pages onto the document page the prompt actually contained, and
  citation grounding locates evidence from the extracted field value when the
  quote is paraphrased or the hinted page is wrong. Parser boxes now match
  numeric/punctuation variants (`$1,234.00` vs `1234`) and prefer the value
  span. Model field paths that drop array indexes (`qty` → `lines[0].qty`) are
  rebound onto the extracted output. Boxes are still never invented.

### Removed
- ExtractBench per-SHA smoke lab log (`docs/extractbench-smokes.md`). Latest
  6-doc smoke status now lives in `docs/extractbench.md`.

### Security
- Bump locked `pyasn1` from 0.6.3 to 0.6.4 to address CVE-2026-59884
  (unbounded BER tag parsing / DoS). (#217)

## [0.13.0] - 2026-09-04

### Changed
- ExtractBench per-file timeout is ``max(1800, window-pool wait)`` for a
  long-doc window count, and timeout retries are
  disabled. Veralto (41) and long (66) are not killed at 1800s × 3.
- ExtractBench window-pool wait is
  ``timeout × (ceil(windows / concurrency) + 2)``, not
  ``timeout × (batches + 1)``. Pueblo's 11-window run is not killed at
  960s. A pool timeout merges finished windows (and in-flight ones that
  complete quickly) instead of discarding them, then returns immediately
  instead of waiting on cancelled workers. Hung windows are still not
  retried; empty-tool-call / output-retry failures are retried at the
  window (pydantic-ai ``output_retries=3``, plus one extra attempt) so
  Veralto is not killed by a 1-retry cap.
- Empty-text / scanned PDFs (Bianco) are rendered to compact grayscale page
  images (long edge ≤ 768px) locally and never uploaded for OpenRouter
  document-parse (400 rate-limit). Boxes stay parser-backed; none are
  invented when the scan has no word spans.
- OpenRouter usage falls back to provider ``prompt_tokens`` /
  ``completion_tokens`` when pydantic-ai ``RequestUsage.extract`` leaves
  zeros (live GLM-5.3-flash / W14). Counts are never invented.
- Parse-then-extract windows page-indexed PDF text under a 12k-character
  budget (was 80k) and one page per window, and splits a single oversized page so
  each model call fits GLM-class context. Slide decks that fit 80k as one
  prompt (Veralto) now split. Citations are collected from every window before
  reduce, then missing pages are backfilled from parse values (including
  ``1,234`` / ``1234.0`` forms). Bounding boxes remain parser-backed only.
- PDF parse takes a process-wide lock. pypdfium2 is not thread-safe; concurrent
  ExtractBench workers no longer crash native PDFium.
- Usage capture asks OpenRouter for native usage via both `openrouter_usage`
  and `extra_body.usage`, then reads `prompt_tokens` / `native_tokens_*` from
  `result.usage`, nested `details`, `response`, and `all_messages`. Default-zero
  pydantic-ai `input_tokens` is still skipped. Counts are never invented.

## [0.12.0] - 2026-08-31

### Added
- Opt-in per-field provenance: `cite=True` on extract APIs, sessions, batch, and
  swarms asks the model for source spans without changing `extract()`'s return
  type. New public `Citation` (`field`, `quote`, `page`, optional normalized
  `bbox`) attaches to `ExtractionResult.citations`. `Citation.as_field_citation()`
  maps onto ExtractBench `FieldCitation`. Boxes are kept only when the model
  supplies a page-normalized COCO span; they are never invented. Default
  `cite=False` leaves prompts and return types unchanged.
- `scripts/extractbench.py` now emits real `field_citations` (citations on by
  default; `--no-cite` to disable) so page-level grounding can score when the
  model returns a page, and word-level grounding can score when it also returns
  a normalized box.

### Changed
- CI wall-clock time roughly halved. Change detection moved out of a gating job
  into the `.github/actions/detect-jobs` composite action that each job runs for
  itself, so lint, test, and package now start immediately instead of waiting on
  a separate runner. The test suite runs under `pytest -n auto` (new
  `pytest-xdist` dev dependency), and the coverage threshold is enforced by the
  same pytest process rather than a follow-up `coverage report` step.
- The docs workflow no longer serializes pull-request builds behind a global
  `pages` concurrency group; only the deploy job queues on `pages`, and
  superseded pull-request doc builds are cancelled.

## [0.11.0] - 2026-08-20

### Added
- CLI swarm and agent flags: `--swarm N`, `--models a,b`, `--agent SPEC`,
  `--agents SPEC,SPEC`, and `--reduce merge|vote|first`. `--schema` is now
  optional when an agent declares an `output_schema`, and `--usage` on a swarm
  reports the agent count and reduce strategy. Remote agent failures exit `8`.
- Agents are accepted by `extract`, `extract_async`, `extract_with_usage`, and
  `extract_with_usage_async` in the `model` position, and an agent declaring an
  `output_schema` can be passed as `schema` — `extract(agent, input_file)`.
  A single-model agent runs as a one-shot call; an agent with subagents or a
  remote endpoint fans out into a swarm and its outputs are reduced.
- Importable extract agents: `define_agent` / `define_remote_agent` package a
  model, style, instructions, and `output_schema` behind a description, and
  `subagents` compose them. `load_agent` / `load_agents` /
  `load_agent_directory` load them from a directory (`agent.py`,
  `subagents/`, `instructions.md`), a Python file, or `module:attribute`.
  Agents are accepted anywhere a swarm takes `agents`.
- Remote agents over HTTP with `RemoteAgentError` (retried on transient
  statuses and transport failures) and per-request auth providers in
  `openextract.auth`: `bearer`, `basic`, and `vercel_oidc`.
- Swarms: `extract_swarm` / `extract_swarm_async` run several agents over one
  input and return the reduced result, and
  `extract_swarm_with_results*` additionally report each agent's
  `ExtractionResult`, the summed usage, and the reduce strategy. Agents are a
  model identifier, a configured pydantic-ai `Model`, or a `SwarmMember` with
  per-agent `instructions` / `style`; `size` fans one agent out up to 16 ways.
  The input is loaded once for the whole swarm.
- Swarm reduce strategies: `SwarmReduce` (`merge`, `vote`, `first`),
  `normalize_reduce`, and `reduce_outputs` fold several same-schema outputs
  into one validated instance.
- CLI batch ergonomics for large workflows: `--max-concurrency` (validated
  before any model call), `--output jsonl` for incremental completion-order
  records with an `index` field, `--progress` reporting on stderr only,
  `--manifest` for JSONL per-input `source`/`media_type`/`name` configuration,
  and `--usage` on batches with per-item plus aggregate token usage via the
  rich result API. The default JSON array output and exit codes `0`-`7` are
  unchanged; Ctrl-C now exits `130` and a closed stdout pipe exits `141`, with
  cancellation, ordering, and partial-failure contracts documented in
  `docs/cli.md`.
- `scripts/extractbench.py` runs [ExtractBench](https://github.com/run-llama/ExtractBench)
  through openextract with any `pydantic-ai` model identifier (`--model openai:gpt-5 --test`).
- Extraction styles: `style='direct'` (default) still sends media to the model
  in one shot; `style='search'` uses Pydantic AI Harness `FileSystem` tools
  (read, regex search, glob) on text documents; `style='code'` uses Harness
  `CodeMode` so the model can write Python against a workspace copy of the
  text. Available on every extract API, reusable sessions, and as `--style`
  on the CLI. Install `pydantic-ai-harness` for search and
  `pydantic-ai-harness[codemode]` for code execution.
- Typed input and result contracts: `ExtractionInput` supports direct
  `os.PathLike` sources with per-item `media_type` and an optional safe
  `name`, and `ExtractionResult[T]` carries output, usage, attempts, timing,
  model/media metadata, and warnings without retaining raw media or secrets.
- `Path`/`os.PathLike` now works directly in every public API, and batch calls
  accept heterogeneous inputs with per-item media types in a single run.
- `extract_many_with_results` / `extract_many_with_results_async` return
  per-item `ExtractionResult` diagnostics, and `total_usage` aggregates token
  usage across batch results.
- `Literal[True/False]` overloads on `extract_many*` and
  `iter_extract_many_async` so type checkers infer `list[T]` versus
  `list[T | Exception]` from `return_exceptions`.
- Reusable `Extractor` and `AsyncExtractor` sessions with deterministic agent
  and HTTP-client cleanup, configured Pydantic AI model or agent injection,
  model settings/timeouts/instrumentation, and typed `RetryPolicy` support.
- `InputTooLargeError`, a 50 MiB default per-input cap, the
  `OPENEXTRACT_MAX_INPUT_BYTES` environment variable, `max_input_bytes` on all
  extraction APIs, and `--max-input-bytes` on the CLI.
- Drift-checked canonical API reference, supported-Python CI matrix, and wheel
  and source-distribution install smoke tests.
- `iter_extract_many_async()` streams `(input_index, result)` pairs in
  completion order without waiting for the full batch.
- Streaming-batch example and docs comparing `iter_extract_many_async`
  (completion order) with `extract_many` (input order).
- GitHub Pages now builds a documentation site: user [guide](docs/guide.md),
  [agent contract](docs/agents.md), rendered API/CLI/provider pages, and
  [`llms.txt`](docs/llms.txt).

### Changed
- Split the internal extraction implementation into focused modules (`_types`,
  `_config`, `_media`, `_errors`, `_retry`, `_agent`, `_session`, `_batch`) so
  input loading, retries, sessions, and batch execution are no longer one file.
  Public APIs are unchanged.
- CI skips jobs that the change set cannot affect, cancels outdated pull-request
  runs, caches uv downloads, and collects coverage on Python 3.12 only. Releases
  publish only after CI succeeds on `main`, and docs deploy only when `docs/`
  changes.
- `openai:` model identifiers now use the OpenAI Responses API by default;
  `openai-chat:` remains available as an explicit Chat Completions opt-in.
- Batch execution now schedules at most `max_concurrency` inputs, consumes
  generator inputs lazily, and cancels and awaits outstanding work on fail-fast
  errors while preserving input order in the existing list APIs.
- Python API calls no longer load `.env` into process-wide state. The CLI and
  bundled examples continue to load `.env` explicitly.
- Examples run as `python -m examples.<module>` without mutating `sys.path`.
- Package import defers Pydantic AI runtime modules, and model-error
  classification inspects the raised exception's MRO without importing
  unrelated provider SDKs.

### Security
- Paths, URLs, bytes, file-like objects, stdin, and batch inputs now fail before
  a model call when they exceed the configured cap. URL bodies are streamed and
  bounded even when `Content-Length` is missing or incorrect.

## [0.10.0] - 2026-08-01

### Added
- Explicit `RuntimeError` when `extract_many()` is called from a running event
  loop, directing callers to `extract_many_async`.
- Maintainer docs: CLI stdout/stderr/exit-code contracts, provider capability
  matrix, troubleshooting guide, live smoke harness notes, release checklist,
  and an input-size-limits design proposal.
- Opt-in live provider smoke test (`OPENEXTRACT_LIVE_SMOKE=1`) for a
  representative OpenAI image path.
- Expanded `SECURITY.md` URL input security model (schemes, host validation,
  redirects, env configuration, and non-guarantees).

### Changed
- Async extraction now keeps disk, DNS, and file-like reads off the event loop
  and reuses one HTTP client across each batch.
- Model retries now reuse the original media payload, prompt, and agent instead
  of reading or fetching the input and rebuilding the agent on every attempt.
- Model retries now distinguish transient failures from permanent provider
  errors, honor bounded `Retry-After` values, and expose provider, status,
  retryability, and retry-after metadata on `ModelError`.
- Added `retry_max_backoff` to all extraction APIs and
  `--retry-max-backoff` to the CLI.

### Security
- Async URL fetching retains redirect-by-redirect public-host and SSRF
  validation while using async clients and offloaded DNS resolution.

## [0.9.0] - 2026-07-12

### Added
- Compatibility and deprecation policy documenting the public API surface,
  pre-1.0 breaking-change expectations, provider compatibility limits, and
  Python version support policy.
- `ProviderNotInstalledError` (a subclass of `ExtractionError`) raised with an
  actionable `pip install openextract[...]` hint when a model is requested whose
  provider extra is not installed. The CLI reports it with exit code `6`.
- `--continue-on-error` flag on the `openextract` CLI: in batch mode, keep
  processing remaining inputs when one fails, emit per-item errors inline, and
  exit `7` if any input failed (default remains abort-on-first-failure).
- README public API stability audit covering every symbol exported from
  `openextract.__all__`, plus CLI stability notes and pre-1.0 follow-ups.
- Release-readiness documentation for provider install errors, extra-specific
  install hints, and CLI partial-batch failure stdout/stderr and exit-code
  behavior.

### Changed
- `max_retries`, `retry_backoff`, and `max_concurrency` now fail early with
  deterministic `ValueError` messages when invalid values are provided.

## [0.8.0] - 2026-06-02

### Added
- Environment variables `OPENEXTRACT_URL_TIMEOUT` and `OPENEXTRACT_MAX_REDIRECTS`
  to configure HTTP timeout and redirect limits when fetching URLs.
- Ship `py.typed` for PEP 561 type checker support.
- Run [ty](https://docs.astral.sh/ty/) on `src/openextract` in CI (Astral toolchain with uv and ruff).
- `max_retries` and `retry_backoff` on `extract_async`, `extract_with_usage`,
  `extract_with_usage_async`, `extract_many`, and `extract_many_async` (per-item
  for batch), matching sync `extract()` retry semantics.
- Optional dependency extras: `openai`, `anthropic`, `google`, `bedrock`,
  `cohere`, `groq`, `huggingface`, `mistral`, `openrouter`, `xai`, `logfire`,
  and `all`.
- Examples `batch_invoices.py` and `extract_with_usage.py` for concurrent batch
  extraction and token usage reporting.
- CLI accepts multiple `input_file` arguments for batch extraction via `extract_many`.
- `--usage`, `--media-type`, and stdin (`-`) support on the `openextract` command.

### Changed
- **Breaking:** `pip install openextract` no longer bundles every provider SDK.
  Install a provider extra for model calls (e.g. `openextract[openai]` or `openextract[all]`).
- Expand README API reference to document `extract_async`, `extract_many`,
  `extract_with_usage`, and related public APIs.

## [0.7.0] - 2026-05-22
### Added
- Add `extract_with_usage_async`: async counterpart to `extract_with_usage` that
  returns `(output, Usage)` alongside the token counts for the model call.
- Add `media_type` keyword argument to `extract_many` and `extract_many_async`:
  the batch functions previously hard-coded `None`, making it impossible to process
  `bytes` or file-like inputs that require an explicit MIME type; the new parameter
  is applied uniformly to every item in the batch.
- Add `--max-retries` and `--retry-backoff` flags to the `openextract` CLI:
  exposes the existing retry logic (already available via the Python API) to
  command-line users.

### Security
- URL fetching now refuses hosts that resolve to non-public addresses
  (private/loopback/link-local/multicast/reserved, IPv4 and IPv6, including
  IPv4-mapped IPv6 and the `169.254.169.254` cloud-metadata endpoint) to
  reduce SSRF risk when callers pass untrusted URLs. The check is re-applied
  at every redirect hop; set `OPENEXTRACT_ALLOW_PRIVATE_URLS=1` to opt out.
  **Breaking** for callers that previously fetched `localhost`/internal
  hosts via `extract()`.
- Pinned all GitHub Actions to commit SHAs.

## [0.6.0] - 2026-05-16
- Add Anthropic provider support (extra `pydantic-ai-slim[anthropic]`; `anthropic.APIError` wrapped as `ModelError`).
- Add AWS Bedrock provider support (extra `pydantic-ai-slim[bedrock]`; `botocore.exceptions.ClientError` wrapped as `ModelError`).
- Add xAI (Grok) provider support (extra `pydantic-ai-slim[xai]`).
- Add Cohere provider support (extra `pydantic-ai-slim[cohere]`; `cohere.core.api_error.ApiError` wrapped as `ModelError`).
- Add Hugging Face provider support (extra `pydantic-ai-slim[huggingface]`; `huggingface_hub.errors.HfHubHTTPError` wrapped as `ModelError`).
- Add Groq provider support (extra `pydantic-ai-slim[groq]`; `groq.APIError` wrapped as `ModelError`).
- Add Mistral provider support (extra `pydantic-ai-slim[mistral]`; `mistralai.client.errors.mistralerror.MistralError` wrapped as `ModelError`).
- Add OpenRouter provider support (extra `pydantic-ai-slim[openrouter]`; openai-compatible, so the existing `openai.APIError` classification applies).
- Document Cerebras provider support (`cerebras:` prefix; openai-compatible — no dedicated extra needed).
- Document Outlines provider support (`outlines:` prefix; install separately with a backend extra such as `pydantic-ai-slim[outlines-transformers]`).
- Clarify Ollama support: it works via the `openai`-compatible code path; `pydantic-ai-slim` does not publish a dedicated `ollama` extra, so no separate dependency is required.

## [0.5.0] - 2026-05-16
- Add `extract_async` for async extraction using `Agent.run`.
- Add `extract_many` and `extract_many_async` for concurrent batch extraction with configurable concurrency and optional exception capture.
- Accept raw `bytes` or any binary file-like object as `extract`'s `input_file`; new keyword-only `media_type` parameter for explicit MIME typing (required for `bytes`/file-like inputs, optional override for `str`).
- Add optional `max_retries` and `retry_backoff` keyword arguments to `extract()` for retrying transient `ModelError` failures with exponential backoff and jitter. Default behavior is unchanged (no retries).
- Add `extract_with_usage` and a `Usage` dataclass that surface model token counts (input, output, total) alongside the extracted output.
- Add `openextract` command-line interface (`openextract <file> --schema module:Class --model openai:gpt-5`) with structured exit codes.
- Add `examples/` directory with runnable scripts for invoice, receipt, and meeting-notes extraction.
- Reorganize `examples/` into use-case folders (basic, images, documents, batch, async, advanced, audio, CLI), add bundled fixtures, `run_all.py`, and smoke tests.
- Replace the substring-based exception classifier in `extract()` with typed provider-error matching against `pydantic_ai.exceptions.ModelAPIError`, `openai.APIError`, and `google.genai.errors.APIError`. Behavior change: an arbitrary exception whose message merely mentions "model" is no longer promoted to `ModelError`; it is now wrapped as `ExtractionError` unless the exception type is a subclass of a known provider error.

## [0.4.0] - 2026-05-16
- Accept `http://` URLs in addition to `https://`; previously, plain-HTTP URLs were silently treated as local file paths.
- Raise `UrlFetchError` on non-2xx responses; previously, the HTML error body was passed to the LLM as media bytes.
- Follow HTTP redirects when fetching URLs and apply a 30-second timeout.
- Fall back to the response `Content-Type` header when the URL has no recognizable extension (e.g., `/download?id=42`).
- Reach 100% test coverage and enforce the threshold in CI.
- Remove `configure_logging` from `__all__` — it was never defined, breaking `from openextract import *`.
- Fix `extract()` docstring (`url` → `input_file`) and add type hints to `_get_media`.

## [0.3.2] - 2026-05-05
- Add Ollama model support.

## [0.2.0] - 2026-01-11
- Landing page redesign and security updates.

## [0.1.4] - 2025-12-21
- Restructure project as installable Python package.
- Add tests and error handling.
- Initial commit: media extraction utility with pydantic-ai.

## [0.1.2] - 2025-09-13
- Add bytes-only vision API.
- Render PDFs to images.
- Support multimodal messaging.

## [0.1.1] - 2025-09-10
- Merge pull request #12 from Mellow-Artificial-Intelligence/new-release.

[Unreleased]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v2.5.1...HEAD
[2.5.1]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v2.5.0...v2.5.1
[2.5.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v1.2.0...v2.0.0
[1.2.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.15.0...v1.0.0
[0.15.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.13.1...v0.14.0
[0.13.1]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.3.1...v0.3.2
[0.2.0]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.1.4...v0.2.0
[0.1.4]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.1.2...v0.1.4
[0.1.2]: https://github.com/Mellow-Artificial-Intelligence/openextract/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/Mellow-Artificial-Intelligence/openextract/releases/tag/v0.1.1
