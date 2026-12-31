# openextract (Rust)

A Rust port and standalone CLI of [openextract](https://github.com/Mellow-Artificial-Intelligence/openextract). It extracts validated structured JSON from documents, images, audio, video, URLs, and text using LLMs.

Every provider is called over plain HTTP (using `rustls`, with zero provider SDKs or OpenSSL system dependencies) with full 1:1 parity across all 14 provider APIs, bounded retries, local JSON Schema validation, and credential redaction.

Source URLs are fetched by a separate client that does not send model credentials. It follows at most three redirects, and only to the same host and port (an `http` to `https` upgrade on the default ports is allowed). Downloads are capped at 50 MiB: `Content-Length` is checked before the body is read, and the body is streamed so a missing or short header cannot bypass the cap.

Text is decoded from a byte order mark when one is present, then from a charset on `media_type` or the URL `Content-Type`, then as UTF-8. Undecodable text is an error rather than a string with replacement characters. Legacy encodings can be named with `media_type`, for example `text/plain; charset=windows-1252`.

Empty sources are rejected before any model request. A source is empty when it has no bytes, or when text is only whitespace. The CLI reports that as exit code `2`.

The crate version in `Cargo.toml` tracks the Python package version in `pyproject.toml`. CI compares them and fails when they differ. The minimum supported Rust version is 1.88 (`let` chains; 1.85 does not compile this crate or its `wiremock` dev-dependency). `rust-toolchain.toml` pins the toolchain used for formatting and Clippy.

## Install

The crate version matches the Python package. v2.5.0 was tagged before crate and binary publishing existed, so that GitHub release has neither. v2.5.1 is the first release that publishes this crate to crates.io and attaches the archives below.

### From this repository

```bash
cargo install --path rust
```

`cargo build --release` in `rust/` writes `target/release/openextract` (`openextract.exe` on Windows).

From the repository root, depend on the crate in this tree with:

```toml
[dependencies]
openextract = { path = "rust", default-features = false }
```

The default `cli` feature pulls in `clap`. Turn it off when you only need the library.

### crates.io

```bash
cargo install openextract --locked
```

```toml
[dependencies]
openextract = { version = "2", default-features = false }
```

`cargo install --locked` builds the dependency versions recorded in the published `Cargo.lock`.

### Prebuilt binaries

Starting with v2.5.1, each tag attaches one archive per target and a `SHA256SUMS` file:

| Target | Archive |
| --- | --- |
| Linux x86_64 | `openextract-<version>-x86_64-unknown-linux-musl.tar.gz` |
| Linux aarch64 | `openextract-<version>-aarch64-unknown-linux-musl.tar.gz` |
| macOS Intel | `openextract-<version>-x86_64-apple-darwin.tar.gz` |
| macOS Apple silicon | `openextract-<version>-aarch64-apple-darwin.tar.gz` |
| Windows x86_64 | `openextract-<version>-x86_64-pc-windows-msvc.zip` |

Linux binaries are statically linked with musl. The Windows binary uses the static CRT. macOS binaries target macOS 11 or newer. Each archive contains the `openextract` binary (`openextract.exe` on Windows) and the MIT `LICENSE`. macOS may block the unsigned binary until it is allowed under Privacy & Security.

```bash
TAG=vX.Y.Z
VER="${TAG#v}"
ASSET="openextract-${VER}-x86_64-unknown-linux-musl.tar.gz"
BASE="https://github.com/Mellow-Artificial-Intelligence/openextract/releases/download/${TAG}"
curl -fsSLO "${BASE}/SHA256SUMS"
curl -fsSLO "${BASE}/${ASSET}"
sha256sum --ignore-missing -c SHA256SUMS
gh attestation verify "${ASSET}" \
  --repo Mellow-Artificial-Intelligence/openextract \
  --signer-workflow Mellow-Artificial-Intelligence/openextract/.github/workflows/release.yml
tar -xzf "${ASSET}"
```

`gh attestation verify` checks the signed build provenance for that archive.
It needs the [GitHub CLI](https://cli.github.com/). Releases published before
provenance attestations were added will fail this check.

## CLI Usage (for AI Agents & Shell Workflows)

Stdout always emits **valid JSON only**, except `--help`, `--version`, and `--completions`; diagnostics and `Next step:` hints go to stderr.

`-o` / `--output FILE` writes that JSON to a file instead of stdout. The CLI writes a temporary file in the same directory and renames it into place, so a failed write leaves any existing output file unchanged. Existing file permissions are kept. `--output` is rejected when it refers to the input document or a `--schema` / `@path` schema file, including equivalent paths, symlinks, and hard links.

Exit codes:
- `0`: Success
- `2`: Invalid CLI usage, config, schema, or unsupported media type
- `3`: Missing API key / Bedrock region, local file I/O error, or source URL fetch failure
- `4`: Provider HTTP, network, or generation error
- `5`: Schema validation failure, refusal, truncation, Gemini prompt block or early stop, or malformed provider output. Gemini messages name `blockReason` or `finishReason` and omit document content.

### Discover available providers and configured keys

```bash
openextract --list-providers
```

Returns a JSON array showing every built-in provider prefix, HTTP API, supported input formats, and whether its API key environment variable is currently set (without printing any secrets).

### Shell completions

`--completions SHELL` writes a completion script generated from the current CLI definition, so flags stay in sync with `--help`. Supported shells: `bash`, `zsh`, `fish`, `powershell`. `elvish` is also accepted. Redirect stdout into the location your shell loads:

```bash
# bash
openextract --completions bash > ~/.local/share/bash-completion/completions/openextract

# zsh (directory must be on $fpath)
mkdir -p ~/.zfunc
openextract --completions zsh > ~/.zfunc/_openextract

# fish
mkdir -p ~/.config/fish/completions
openextract --completions fish > ~/.config/fish/completions/openextract.fish

# PowerShell (current session)
openextract --completions powershell | Out-String | Invoke-Expression
# Or append the script to $PROFILE to load it in every session.
```

Regenerate the script after upgrading `openextract`. `--completions` does not need a model, schema, or API key.

### Quick extraction with `--field` shorthand

Syntax: `-f NAME[:TYPE][?][=DESCRIPTION]`

Supported types: `string`, `number`, `integer`, `boolean`, `date`, `time`, `datetime`, `email`, `uri`, `uuid`, `enum(a,b,c)`, and arrays `T[]`. Append `?` for nullable fields (still required in strict JSON Schema so the model returns `null` rather than inventing values).

```bash
# Local PDF invoice
openextract -m openai:gpt-6.1-sol \
  -f 'vendor:string=Seller, not buyer.' \
  -f 'total:number=Final amount due, including tax.' \
  -f 'currency:string?=Three-letter currency code.' \
  invoice.pdf

# Pipe text or binary bytes from stdin
cat email.txt | openextract -m google:gemini-2.5-flash \
  -f sender:string \
  -f action_items:string[]

# Literal text (never treated as a file path)
openextract -m anthropic:claude-sonnet-5-5 \
  -f total:number \
  --text "Total due: 120.00 USD"

# Preview the generated JSON Schema without calling any model
openextract --print-schema -f vendor:string -f total:number -f currency:string?
```

### Full JSON Schema (`--schema`)

Pass an inline JSON object, a file path, `@path`, or `-` (stdin):

```bash
openextract -m anthropic:claude-sonnet-5-5 \
  --output-mode json_schema \
  --schema invoice.schema.json \
  https://example.com/2291.pdf
```

### Specialized APIs

`--include-metadata` works only with the OpenRouter Extractions API. It includes
source spans and confidence when the provider returns them. Without the flag,
the CLI prints only the validated JSON. Other APIs reject the flag.

```bash
# Closed-set Decisions API
openextract -m openai-decisions:gpt-6-luna \
  -f 'document_type:enum(invoice,receipt,contract)=What kind of document is this?' \
  -f 'is_paid:bool=Has the amount been paid in full?' \
  receipt.png

# OpenRouter Extractions with spans & metadata
openextract -m openrouter:cloudflare/clairic \
  --include-metadata \
  -f invoice_number:string \
  -f total:number \
  -f due_date:date? \
  invoice.pdf

# Gemini spreadsheet selection
openextract -m google:gemini-4-hydrogen \
  --settings '{"spreadsheetMetadata":{"sheetIndex":2,"visibleCells":"A1:H50","contentLayers":["DATA","FORMULAS"]}}' \
  -f total:number \
  financial_model.xlsx

# Mistral OCR document annotations
openextract -m mistral:mistral-ocr-latest \
  --api mistral-ocr \
  --settings '{"pages":[0,1]}' \
  -f vendor:string -f total:number \
  scanned-invoice.pdf

# Mistral OCR also accepts JPEG, PNG, AVIF, TIFF, GIF, HEIF, HEIC, BMP, and WebP
openextract -m mistral:mistral-ocr-latest \
  --api mistral-ocr \
  -f vendor:string -f total:number \
  receipt.png
```

## Rust Library Usage

See [Install](#install) for the dependency line. Examples below use the library API.

### Strongly-typed extraction (`schemars` + `serde`)

```rust
use openextract::extract;
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Debug, Deserialize, JsonSchema)]
struct Invoice {
    /// Seller, not buyer.
    vendor: String,
    /// Final amount due, including tax.
    total: f64,
    /// Three-letter currency code, or null if unclear.
    currency: Option<String>,
}

#[tokio::main]
async fn main() -> openextract::Result<()> {
    let source = "Seller: Acme Paper Co.\nTotal due: 120.00 USD\n";
    let invoice: Invoice = extract("openai:gpt-6.1-sol", source, None).await?;
    println!("{invoice:?}");
    Ok(())
}
```

### Dynamic JSON Schema extraction

```rust
use openextract::{ExtractOptions, Source, extract_value};
use serde_json::json;

let schema = json!({
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "total": {"type": "number"}
    },
    "required": ["vendor", "total"]
});
let data = extract_value(
    &schema,
    "openai:gpt-6.1-sol",
    Source::Path("invoice.pdf".into()),
    ExtractOptions::new(),
).await?;
```

## Development

```bash
cd rust
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo package --locked
```

`cargo test` also runs `tests/test_parity.rs` against the shared fixtures in
`../tests/fixtures/parity/`. Those files are not part of the published crate;
the tests skip when the directory is missing so packaging still works.

CI measures line coverage with `cargo llvm-cov` on the pinned toolchain in `rust-toolchain.toml` and fails below 85%:

```bash
rustup component add llvm-tools-preview
cargo install cargo-llvm-cov --locked --version 0.9.4
cargo llvm-cov --locked --fail-under-lines 85
```

