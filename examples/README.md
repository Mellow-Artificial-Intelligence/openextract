# Examples

Both examples make real paid requests and read `OPENAI_API_KEY` from the
environment. Run them from the repository root after setting that key.

## `basic.py`

Extracts an invoice (vendor, total and currency) with a Pydantic schema and
prints the three fields. With no argument it reads the fictional sample in
`fixtures/invoice.txt`. You can also pass a local file path or an `http(s)` URL.

```bash
export OPENAI_API_KEY=...
uv run python examples/basic.py
uv run python examples/basic.py examples/fixtures/invoice.txt
uv run python examples/basic.py https://example.com/invoice.txt
```

## `recipes.py`

Shows the helpers you write yourself around `extract` and `extract_async`:
split text into chunks, cap concurrent calls with a semaphore, collect failures
without cancelling the other items, and merge the extracted notes. It runs one
short extraction over chunks of `fixtures/invoice.txt`.

```bash
export OPENAI_API_KEY=...
uv run python examples/recipes.py
```

`recipes.py` also contains illustrative `split_pdf` and `extract_long_pdf`
functions. They need the third-party `pypdf` package, which openextract does
not install. If you copy those functions, install it first (`uv pip install pypdf`
or `pip install pypdf`).

## `fixtures/`

`fixtures/invoice.txt` is a small fictional invoice (Acme Paper Co., 120.00 USD).
`basic.py` uses it as the default source, and `recipes.py` uses it as the text
to split and extract. Tests use the same file for offline checks.
