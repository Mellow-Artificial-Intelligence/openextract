"""The README input-format matrix must match what the adapters actually encode.

To extend this check:

- New provider or API: add a ``ROUTES`` entry and a README matrix row with the
  same id. Shared encodings can list extra prefixes on ``ALIASES``.
- New input format: add a ``FORMATS`` entry, a README matrix column with the
  same header, and Yes/No cells for every route.
"""

import re
from pathlib import Path
from typing import Literal, NamedTuple

import pytest
from pydantic import BaseModel

from openextract import extract
from tests.helpers import Invoice, configured, output

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
MATRIX = re.search(
    r"<!-- provider-input-matrix:start -->(.*)<!-- provider-input-matrix:end -->",
    README,
    re.S,
)
PROVIDERS = re.search(r"## Providers\n+(.*?)(?:\n## |\Z)", README, re.S)

# Column header -> representative media types. Every type in a column must agree.
FORMATS: dict[str, tuple[str, ...]] = {
    "Text": ("text/plain", "application/json"),
    "PNG/JPEG/WebP": ("image/png", "image/jpeg", "image/webp"),
    "GIF": ("image/gif",),
    "HEIC/HEIF/BMP/TIFF": ("image/heic", "image/heif", "image/bmp", "image/tiff"),
    "AVIF": ("image/avif",),
    "Other images": ("image/svg+xml",),
    "PDF": ("application/pdf",),
    "MP3": ("audio/mpeg",),
    "WAV": ("audio/wav",),
    "Other audio": ("audio/flac", "audio/ogg"),
    "Video": ("video/mp4", "video/webm"),
    "DOC/DOCX": (
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    "DOTX": ("application/vnd.openxmlformats-officedocument.wordprocessingml.template",),
    "RTF": ("application/rtf",),
    "ODT": ("application/vnd.oasis.opendocument.text",),
    "ODS": ("application/vnd.oasis.opendocument.spreadsheet",),
    "ODP": ("application/vnd.oasis.opendocument.presentation",),
    "PPT/PPTX": (
        "application/vnd.ms-powerpoint",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ),
    "XLS/XLSX": (
        "application/vnd.ms-excel",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
}


class Triage(BaseModel):
    document_type: Literal["invoice", "receipt"]
    is_paid: bool


class Receipt(BaseModel):
    vendor: str


NAMED_ANSWERS = {
    "document_type": {"type": "choice", "choice": "receipt"},
    "is_paid": {"type": "noul", "noul": 0.9},
}
OPENAI_ANSWERS = [
    {"type": "choice", "name": "document_type", "choice": "receipt"},
    {"type": "predicate", "name": "is_paid", "probability": 0.9},
]


class Route(NamedTuple):
    model: object
    schema: type[BaseModel]
    reply: dict


def _general(api: str, prefix: str, **options) -> Route:
    return Route(configured(f"{prefix}:test", **options), Invoice, output(api))


# Add a row here when a new provider or API lands on main.
ROUTES: dict[str, Route] = {
    "openai": _general("responses", "openai"),
    "openai-chat": _general("chat", "openai-chat"),
    "anthropic": _general("anthropic", "anthropic"),
    "google": _general("gemini", "google"),
    "openrouter": _general("chat", "openrouter"),
    "openrouter-extractions": Route(
        configured("openrouter:cloudflare/clairic"),
        Receipt,
        {"answers": {"vendor": {"value": "Acme"}}},
    ),
    "openrouter-decisions": Route(
        configured("openrouter:typesafe/jev-1.14"),
        Triage,
        {"answers": NAMED_ANSWERS},
    ),
    "mistral-ocr": Route(
        configured("mistral:mistral-ocr-latest", api="mistral-ocr"),
        Invoice,
        output("mistral-ocr"),
    ),
    "deepseek": _general("responses", "deepseek"),
    "cohere": _general("cohere", "cohere"),
    "together": _general("together", "together"),
    "bedrock": _general("bedrock", "bedrock", base_url="https://example.com"),
    "ollama": _general("ollama", "ollama"),
    "openai-decisions": Route(
        configured("openai-decisions:test"),
        Triage,
        {"answers": OPENAI_ANSWERS},
    ),
    "gemini-decisions": Route(
        configured("gemini-decisions:test"),
        Triage,
        {"answers": NAMED_ANSWERS},
    ),
}

# Prefixes that must encode the same inputs as the named route.
ALIASES: dict[str, tuple[str, ...]] = {
    "openai": ("openai-responses",),
    "openai-chat": ("groq", "mistral", "xai", "cerebras", "huggingface"),
    "google": ("google-gla", "gemini"),
}


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _route_id(cell: str) -> str:
    names = re.findall(r"`([^`]+)`", cell)
    assert names, f"matrix route cell needs a `route-id`: {cell!r}"
    return names[0]


def documented_matrix() -> dict[str, dict[str, bool]]:
    """Parse Yes/No cells from the README matrix, keyed by route then format."""
    assert MATRIX, "README.md is missing the provider-input-matrix markers."
    documented: dict[str, dict[str, bool]] = {}
    headers: list[str] | None = None
    for line in MATRIX.group(1).splitlines():
        if not line.startswith("|"):
            headers = None
            continue
        cells = _cells(line)
        if set(cells[0]) <= {"-"}:
            continue
        if cells[0] == "Route":
            headers = cells[1:]
            unknown = [header for header in headers if header not in FORMATS]
            assert not unknown, f"README matrix has unknown format columns: {unknown}"
            continue
        assert headers is not None, f"matrix row is missing a header: {line}"
        route = _route_id(cells[0])
        row = documented.setdefault(route, {})
        for header, value in zip(headers, cells[1:], strict=True):
            assert value in {"Yes", "No"}, f"{route} {header} must be Yes or No, not {value!r}"
            documented_value = value == "Yes"
            if header in row:
                assert row[header] is documented_value, f"{route} {header} disagrees across tables"
            row[header] = documented_value
    return documented


def documented_prefixes() -> set[str]:
    """Provider prefixes named in the README Providers table."""
    assert PROVIDERS, "README.md is missing the Providers section."
    prefixes: set[str] = set()
    for line in PROVIDERS.group(1).splitlines():
        if not line.startswith("|") or line.startswith("| Prefix") or set(_cells(line)[0]) <= {"-"}:
            continue
        prefixes.update(
            token
            for token in re.findall(r"`([^`]+)`", _cells(line)[0])
            if re.fullmatch(r"[a-z0-9-]+", token)
        )
    return prefixes


def adapter_accepts(provider, route: Route, media_type: str) -> bool:
    """True when the adapter encodes ``media_type`` and sends a request."""
    provider.requests.clear()
    provider.reply(route.reply)
    try:
        extract(route.schema, route.model, b"probe-bytes", media_type=media_type)
    except ValueError:
        assert provider.requests == []
        return False
    assert provider.requests, f"{media_type} neither sent a request nor raised ValueError"
    return True


def supported_formats(provider, route: Route) -> dict[str, bool]:
    """Return whether ``route`` accepts every media type in each format column."""
    supported = {}
    for header, media_types in FORMATS.items():
        accepted = [adapter_accepts(provider, route, media_type) for media_type in media_types]
        assert all(accepted) or not any(accepted), (
            f"{header} is not uniform for this route: "
            + ", ".join(
                f"{media_type}={'Yes' if ok else 'No'}"
                for media_type, ok in zip(media_types, accepted, strict=True)
            )
            + ". Split the column in FORMATS and the README matrix."
        )
        supported[header] = accepted[0]
    return supported


def test_matrix_lists_every_format_and_route():
    documented = documented_matrix()
    assert set(documented) == set(ROUTES)
    for route, cells in documented.items():
        assert set(cells) == set(FORMATS), f"{route} is missing format columns"


def test_matrix_covers_documented_provider_prefixes():
    section = README.split("### Input formats", 1)[1].split("\n## ", 1)[0]
    missing = sorted(prefix for prefix in documented_prefixes() if f"`{prefix}`" not in section)
    assert missing == [], f"input-format docs omit provider prefixes: {missing}"


@pytest.mark.parametrize("route_id", ROUTES)
def test_documented_matrix_matches_adapter(provider, route_id):
    documented = documented_matrix()[route_id]
    actual = supported_formats(provider, ROUTES[route_id])
    drift = {
        header: {"documented": documented[header], "adapter": actual[header]}
        for header in FORMATS
        if documented[header] is not actual[header]
    }
    assert drift == {}, f"{route_id} matrix drifted from the adapter: {drift}"


@pytest.mark.parametrize(
    "route_id,prefix",
    [(route_id, prefix) for route_id, prefixes in ALIASES.items() for prefix in prefixes],
)
def test_alias_prefixes_match_their_route(provider, route_id, prefix):
    route = ROUTES[route_id]
    alias = route._replace(model=configured(f"{prefix}:test"))
    for media_types in FORMATS.values():
        for media_type in media_types:
            assert adapter_accepts(provider, alias, media_type) is adapter_accepts(
                provider, route, media_type
            )
