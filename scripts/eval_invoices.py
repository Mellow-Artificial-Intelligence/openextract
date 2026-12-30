"""Score the frozen invoice fixtures field by field.

This is a contributor recipe around the existing live harness, not a new
evaluation framework. Live provider calls need ``--live`` and credentials.
Default ``pytest`` never runs this script. See ``tests/fixtures/invoices/EVAL.md``.

    uv run --env-file .env python scripts/eval_invoices.py --live
    uv run python scripts/eval_invoices.py --predictions path/to/predictions.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openextract import extract, extract_async  # noqa: E402
from openextract.exceptions import ExtractionError  # noqa: E402
from tests.test_live import (  # noqa: E402
    FIXTURES,
    INSTRUCTIONS,
    MEDIA,
    PROVIDERS,
    Invoice,
    expected_invoice,
    single_attempt,
)

STATUSES = ("exact", "mismatch", "missing", "type_invalid")
MODES = ("sync", "async")
_MISSING = object()


def invoice_dict(invoice: Invoice | Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-compatible invoice mapping."""
    if isinstance(invoice, Invoice):
        return invoice.model_dump()
    return dict(invoice)


def leaf_fields(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten nested invoice objects and item lists into scored leaf fields."""
    if isinstance(value, Mapping):
        leaves: list[tuple[str, Any]] = []
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            leaves.extend(leaf_fields(child, path))
        return leaves
    if isinstance(value, list):
        leaves = []
        for index, child in enumerate(value):
            leaves.extend(leaf_fields(child, f"{prefix}[{index}]"))
        return leaves
    return [(prefix, value)]


def lookup(value: Any, path: str) -> Any:
    """Return the value at ``path``, or ``_MISSING`` when any step is absent."""
    current = value
    token = ""
    index: int | None = None
    for char in path:
        if char in {".", "["}:
            current = _step(current, token, index)
            if current is _MISSING:
                return _MISSING
            token, index = "", None
        elif char == "]":
            if token == "":
                return _MISSING
            index = int(token)
            token = ""
        else:
            token += char
    return _step(current, token, index)


def _step(current: Any, token: str, index: int | None) -> Any:
    if token:
        if not isinstance(current, Mapping) or token not in current:
            return _MISSING
        current = current[token]
    if index is not None:
        if not isinstance(current, list) or index >= len(current):
            return _MISSING
        current = current[index]
    return current


def same_type(expected: Any, predicted: Any) -> bool:
    """True when ``predicted`` has the JSON type the golden field uses."""
    if isinstance(expected, bool) or isinstance(predicted, bool):
        return isinstance(expected, bool) and isinstance(predicted, bool)
    if isinstance(expected, int):
        return isinstance(predicted, int) and not isinstance(predicted, bool)
    if isinstance(expected, float):
        return isinstance(predicted, (int, float)) and not isinstance(predicted, bool)
    return type(predicted) is type(expected)


def score_field(expected: Any, predicted: Any) -> str:
    """Classify one leaf as exact, mismatch, missing, or type-invalid."""
    if predicted is _MISSING or predicted is None:
        return "missing"
    if not same_type(expected, predicted):
        return "type_invalid"
    if predicted == expected:
        return "exact"
    return "mismatch"


def score_invoice(
    expected: Invoice | Mapping[str, Any],
    predicted: Invoice | Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Score one prediction against a golden invoice, leaf by leaf."""
    golden = invoice_dict(expected)
    leaves = leaf_fields(golden)
    rows = []
    if predicted is None:
        for path, _ in leaves:
            rows.append({"field": path, "status": "missing"})
    else:
        raw = invoice_dict(predicted) if isinstance(predicted, Invoice) else predicted
        if not isinstance(raw, Mapping):
            for path, value in leaves:
                rows.append({"field": path, "status": "type_invalid", "expected": value})
        else:
            for path, value in leaves:
                status = score_field(value, lookup(raw, path))
                row: dict[str, Any] = {"field": path, "status": status}
                if status != "exact":
                    row["expected"] = value
                    found = lookup(raw, path)
                    if found is not _MISSING:
                        row["predicted"] = found
                rows.append(row)
    counts = Counter(row["status"] for row in rows)
    summary = {status: counts.get(status, 0) for status in STATUSES}
    summary["fields"] = len(rows)
    summary["exact_rate"] = (summary["exact"] / len(rows)) if rows else 0.0
    summary["document_exact"] = summary["exact"] == len(rows) and bool(rows)
    return {"fields": rows, "summary": summary}


def empty_summary() -> dict[str, Any]:
    summary = {status: 0 for status in STATUSES}
    summary["fields"] = 0
    summary["exact_rate"] = 0.0
    summary["document_exact"] = False
    return summary


def merge_summaries(summaries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    merged = empty_summary()
    documents = 0
    exact_documents = 0
    for summary in summaries:
        documents += 1
        exact_documents += int(bool(summary.get("document_exact")))
        for status in STATUSES:
            merged[status] += int(summary.get(status, 0))
        merged["fields"] += int(summary.get("fields", 0))
    merged["exact_rate"] = (merged["exact"] / merged["fields"]) if merged["fields"] else 0.0
    merged["documents"] = documents
    merged["exact_documents"] = exact_documents
    merged["document_exact_rate"] = (exact_documents / documents) if documents else 0.0
    return merged


def media_by_id(fixture_id: str) -> dict[str, Any]:
    for media in MEDIA:
        if media["id"] == fixture_id:
            return media
    raise KeyError(fixture_id)


def selected_media(fixture_ids: Sequence[str] | None) -> list[dict[str, Any]]:
    if not fixture_ids:
        return list(MEDIA)
    chosen = []
    known = {media["id"] for media in MEDIA}
    for fixture_id in fixture_ids:
        if fixture_id not in known:
            raise ValueError(f"Unknown fixture id: {fixture_id}")
        chosen.append(media_by_id(fixture_id))
    return chosen


def selected_providers(provider_ids: Sequence[str] | None) -> list[str]:
    if not provider_ids:
        return list(PROVIDERS)
    unknown = [name for name in provider_ids if name not in PROVIDERS]
    if unknown:
        raise ValueError(f"Unknown provider id: {', '.join(unknown)}")
    return list(provider_ids)


def selected_modes(modes: Sequence[str] | None) -> list[str]:
    if not modes:
        return list(MODES)
    unknown = [mode for mode in modes if mode not in MODES]
    if unknown:
        raise ValueError(f"Unknown mode: {', '.join(unknown)}")
    return list(modes)


def live_model(provider_id: str, media: Mapping[str, Any]):
    model, key_variables = PROVIDERS[provider_id]
    if not any(os.environ.get(name) for name in key_variables.split(" or ")):
        raise RuntimeError(
            f"Set {key_variables} for the selected live provider, "
            "or load your local .env with uv run --env-file .env."
        )
    settings = dict(model.settings)
    if provider_id == "openrouter_gemini" and media["media_type"] == "application/pdf":
        settings["plugins"] = [{"id": "file-parser", "pdf": {"engine": "native"}}]
    return single_attempt(model, settings=settings)


def extract_case(provider_id: str, media: Mapping[str, Any], mode: str) -> dict[str, Any]:
    """Run one live invoice extraction and return a prediction record."""
    model = live_model(provider_id, media)
    path = FIXTURES / media["file"]
    record: dict[str, Any] = {
        "provider": provider_id,
        "model": model.name,
        "fixture": media["id"],
        "mode": mode,
        "prediction": None,
        "error": None,
    }
    try:
        if mode == "async":
            result = asyncio.run(extract_async(Invoice, model, path.read_bytes(), INSTRUCTIONS))
        else:
            result = extract(Invoice, model, path, INSTRUCTIONS)
        record["prediction"] = result.model_dump()
    except (ExtractionError, OSError, ValueError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def score_record(record: Mapping[str, Any]) -> dict[str, Any]:
    media = media_by_id(record["fixture"])
    scored = score_invoice(expected_invoice(media), record.get("prediction"))
    return {
        "provider": record["provider"],
        "model": record.get("model"),
        "fixture": record["fixture"],
        "mode": record["mode"],
        "error": record.get("error"),
        "prediction": record.get("prediction"),
        "summary": scored["summary"],
        "fields": scored["fields"],
    }


def run_live(
    providers: Sequence[str],
    fixtures: Sequence[Mapping[str, Any]],
    modes: Sequence[str],
) -> list[dict[str, Any]]:
    records = []
    for provider_id in providers:
        for media in fixtures:
            for mode in modes:
                records.append(extract_case(provider_id, media, mode))
    return records


def report_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    recorded_at: str,
    live: bool,
) -> dict[str, Any]:
    cases = [score_record(record) for record in records]
    models = []
    for record in records:
        model = record.get("model")
        if model and model not in models:
            models.append(model)
    fixtures = []
    for record in records:
        fixture = record["fixture"]
        if fixture not in fixtures:
            fixtures.append(fixture)
    return {
        "recorded_at": recorded_at,
        "live": live,
        "models": models,
        "fixtures": fixtures,
        "cases": cases,
        "summary": merge_summaries(case["summary"] for case in cases),
    }


def format_report(report: Mapping[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        f"recorded_at: {report['recorded_at']}",
        f"live: {str(report['live']).lower()}",
        f"models: {', '.join(report['models']) or '(none)'}",
        f"fixtures: {', '.join(report['fixtures']) or '(none)'}",
        (
            "fields: "
            f"{summary['exact']} exact, {summary['mismatch']} mismatch, "
            f"{summary['missing']} missing, {summary['type_invalid']} type-invalid "
            f"of {summary['fields']} ({summary['exact_rate']:.1%} exact)"
        ),
        (
            "documents: "
            f"{summary['exact_documents']} exact of {summary['documents']} "
            f"({summary['document_exact_rate']:.1%})"
        ),
        "",
        "provider\tfixture\tmode\texact\tmismatch\tmissing\ttype_invalid\terror",
    ]
    for case in report["cases"]:
        case_summary = case["summary"]
        error = case.get("error") or ""
        lines.append(
            "\t".join(
                [
                    str(case["provider"]),
                    str(case["fixture"]),
                    str(case["mode"]),
                    str(case_summary["exact"]),
                    str(case_summary["mismatch"]),
                    str(case_summary["missing"]),
                    str(case_summary["type_invalid"]),
                    error.replace("\t", " ").replace("\n", " "),
                ]
            )
        )
    lines.append("")
    lines.append(
        "These scores describe one dated run on the checked-in synthetic invoices. "
        "They are not a universal accuracy claim and not a comparison with other libraries."
    )
    return "\n".join(lines) + "\n"


def load_predictions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, Mapping) and isinstance(payload.get("cases"), list):
        records = payload["cases"]
    else:
        raise ValueError("Predictions JSON must be a list of cases or an object with a cases list.")
    cleaned = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Each prediction case must be an object.")
        for key in ("provider", "fixture", "mode"):
            if key not in record:
                raise ValueError(f"Prediction case is missing {key}.")
        cleaned.append(dict(record))
    return cleaned


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Score the frozen invoice fixtures field by field. "
            "Live provider calls require --live and credentials."
        )
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call the same providers and models as tests/test_live.py. Incurs API charges.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Score a previously recorded predictions JSON file without calling providers.",
    )
    parser.add_argument(
        "--provider",
        action="append",
        dest="providers",
        choices=sorted(PROVIDERS),
        help="Limit a live run to one provider id. Repeat to select several.",
    )
    parser.add_argument(
        "--fixture",
        action="append",
        dest="fixtures",
        choices=[media["id"] for media in MEDIA],
        help="Limit a live run to one fixture id. Repeat to select several.",
    )
    parser.add_argument(
        "--mode",
        action="append",
        dest="modes",
        choices=MODES,
        help="Limit a live run to sync or async. Repeat to select both.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the scored JSON report to this path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    recorded_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    try:
        if args.predictions is not None:
            if args.live:
                parser.error("Use --predictions or --live, not both.")
            records = load_predictions(args.predictions)
            live = False
        elif args.live:
            records = run_live(
                selected_providers(args.providers),
                selected_media(args.fixtures),
                selected_modes(args.modes),
            )
            live = True
        else:
            parser.error(
                "Refusing to call providers. Pass --live to run the invoice eval, "
                "or --predictions to score a recorded JSON file."
            )
    except (KeyError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    report = report_from_records(records, recorded_at=recorded_at, live=live)
    sys.stdout.write(format_report(report))
    if args.output is not None:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
