# Cross-language parity fixtures

These JSON files drive the Python and Rust tests that check media detection and
provider request encoding against the same cases.

- `media.json` — source kind, optional `media_type` override, and the detected
  type (or an inference error).
- `requests.json` — model API, source, and the document payload each adapter
  puts on the wire (or the unsupported-media error). Schema dialects differ
  between Pydantic and schemars, so the fixtures pin the source encoding, path,
  and instructions rather than the full JSON Schema.

Python reads this directory from `tests/test_parity.py`. Rust reads it from
`rust/tests/test_parity.rs` via the repository root. `cargo package` ships only
the crate directory, so the Rust tests skip when the fixtures are absent and
`cargo package --locked` still succeeds.

Explicit `media_type` values are stored as the lowercase type and subtype, so
the fixtures include case, surrounding space, and parameter cases such as
`Text/Plain; charset=utf-8`. HEIC, HEIF, AVIF, and M4A sniffing is covered now
that both implementations classify those ISO-BMFF brands. UTF-8 and UTF-16
byte-order marks sniff as `text/plain`. Mistral OCR image inputs are covered
now that both adapters send those formats as `image_url`. DeepSeek Responses
requests, Bedrock Office document blocks, and empty-source rejection are
covered now that those behaviors have landed on `main`. Cases that the two
MIME tables currently disagree on are left out on purpose: `.m4a` paths
(`audio/mp4` vs `audio/m4a`), media type aliases (`audio/x-wav` vs
`audio/wav`, YAML/XML names, compound suffixes such as `.tar.gz`), and body
charset decoding.
