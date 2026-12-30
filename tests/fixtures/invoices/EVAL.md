# Invoice extraction eval

This page is a small, reproducible quality snapshot recipe for the frozen
synthetic invoices in this directory. It is not a new evaluation framework, and
it is not a benchmark against Instructor, LangExtract, or any other library.

The live cases reuse the same fixtures, schema, instructions, models, and retry
settings as [`tests/test_live.py`](../../test_live.py). The extra step is
field-level scoring: each golden leaf is `exact`, `mismatch`, `missing`, or
`type_invalid`.

Default `uv run pytest` stays offline. The eval script refuses to call providers
unless you pass `--live`. Live calls incur provider charges.

## Command

```bash
# Score every frozen invoice through the four live routes, sync and async.
uv run --env-file .env python scripts/eval_invoices.py --live --output /tmp/invoice-eval.json

# One provider and one fixture, both modes.
uv run --env-file .env python scripts/eval_invoices.py --live --provider openai --fixture digital_pdf

# Re-score a recorded report without calling providers. The JSON written by
# --output keeps each case prediction so this command does not need --live.
uv run python scripts/eval_invoices.py --predictions /tmp/invoice-eval.json
```

`uv` loads `.env`; the library and the script never do. Without `--live`, a
missing key is irrelevant because no request is sent. With `--live`, a missing
key fails the run and names the variable to set.

You can still run the original pass/fail harness:

```bash
uv run --env-file .env pytest --live -m live --no-cov -v
```

That command checks whole-invoice equality. The script reports the field counts.

## Credentials

| Route | Model | Credentials |
| --- | --- | --- |
| OpenAI Responses | `openai:gpt-4.1-mini` | `OPENAI_API_KEY` |
| Gemini | `google:gemini-2.5-flash` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| Anthropic | `anthropic:claude-haiku-4-5-20251001` | `ANTHROPIC_API_KEY` |
| Gemini through OpenRouter | `openrouter:google/gemini-2.5-flash` | `OPENROUTER_API_KEY` |

Retries are disabled, matching the live harness, so a failed call stays visible
in the score instead of being retried into a pass.

## Fixtures

Every checked-in invoice in [`manifest.json`](manifest.json) is included:

| Test ID | File |
| --- | --- |
| `digital_pdf` | `invoice.pdf` |
| `png` | `invoice.png` |
| `jpeg` | `invoice.jpg` |
| `multipage_pdf` | `invoice-multipage.pdf` |
| `scanned_pdf` | `invoice-single-scanned.pdf` |
| `scanned_multipage_pdf` | `invoice-multipage-scanned.pdf` |
| `degraded_scanned_pdf` | `invoice-multipage-scanned-degraded.pdf` |

Goldens are `invoice.json` (two line items, USD 42.50) and
`invoice-multipage.json` (nine line items, USD 108.50). Sync cases read the
file path; async cases send the same bytes. The six live strict-type text cases
in `tests/test_live.py` are outside this invoice eval.

A full `--live` run is 7 fixtures × 4 routes × 2 modes = 56 extractions.

## Scores

Each golden leaf is one field: `vendor`, `invoice_number`, `total`, `currency`,
`is_paid`, and every `items[i].description`, `items[i].quantity`, and
`items[i].unit_price`.

| Status | Meaning |
| --- | --- |
| `exact` | The predicted value equals the golden value. |
| `mismatch` | The field is present and typed, but the value is wrong. |
| `missing` | The field is absent or `null`, including when extraction failed. |
| `type_invalid` | The field is present with the wrong JSON type. |

The report also prints document-level exact matches: a document is exact only
when every golden leaf is exact. Line-item order is part of the score.

## Snapshot

No dated live snapshot is recorded here. The change that added this recipe was
prepared without provider credentials, and inventing scores would be worse than
leaving the table empty. After a credentialed run, record:

- the UTC timestamp printed as `recorded_at`
- the model names
- the fixture ids
- the field and document counts from that single run

Do not treat one run as a universal accuracy claim. Provider models, routing,
and document rendering all move. Re-run the command above when you need a fresh
snapshot, and keep the date next to the numbers.

## Limits

These are seven synthetic invoices, not a sample of customer documents. The
scores say how those models filled this schema on this set, on that date. They
do not measure other libraries, other schemas, or other media.
