"""Offline checks for the invoice eval recipe. Live scoring stays opt-in."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openextract.exceptions import ExtractionError
from tests.test_live import KEY_VARIABLES, MEDIA, Invoice, expected_invoice

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/eval_invoices.py"
GOLDEN = expected_invoice({"expected": "invoice.json"})


def load_eval():
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_invoices", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_invoices = load_eval()


def test_eval_reuses_the_live_harness_fixtures():
    assert [media["id"] for media in eval_invoices.MEDIA] == [media["id"] for media in MEDIA]


def test_identical_golden_invoice_is_entirely_exact():
    scored = eval_invoices.score_invoice(GOLDEN, GOLDEN)
    assert scored["summary"]["document_exact"] is True
    assert scored["summary"]["exact"] == scored["summary"]["fields"]
    assert scored["summary"]["mismatch"] == 0
    assert scored["summary"]["missing"] == 0
    assert scored["summary"]["type_invalid"] == 0
    assert scored["summary"]["fields"] == 11  # 5 header fields + 2 items * 3 fields


def test_wrong_value_is_a_mismatch_and_keeps_the_right_type():
    predicted = GOLDEN.model_dump()
    predicted["total"] = 99.0
    scored = eval_invoices.score_invoice(GOLDEN, predicted)
    statuses = {row["field"]: row["status"] for row in scored["fields"]}
    assert statuses["total"] == "mismatch"
    assert scored["summary"]["mismatch"] == 1
    assert scored["summary"]["document_exact"] is False


def test_absent_and_null_fields_are_missing():
    predicted = GOLDEN.model_dump()
    del predicted["vendor"]
    predicted["invoice_number"] = None
    predicted["items"] = predicted["items"][:1]
    scored = eval_invoices.score_invoice(GOLDEN, predicted)
    statuses = {row["field"]: row["status"] for row in scored["fields"]}
    assert statuses["vendor"] == "missing"
    assert statuses["invoice_number"] == "missing"
    assert statuses["items[1].description"] == "missing"
    assert statuses["items[1].quantity"] == "missing"
    assert statuses["items[1].unit_price"] == "missing"


def test_wrong_json_types_are_type_invalid():
    predicted = GOLDEN.model_dump()
    predicted["total"] = "42.5"
    predicted["is_paid"] = 1
    predicted["items"][0]["quantity"] = 2.0
    scored = eval_invoices.score_invoice(GOLDEN, predicted)
    statuses = {row["field"]: row["status"] for row in scored["fields"]}
    assert statuses["total"] == "type_invalid"
    assert statuses["is_paid"] == "type_invalid"
    assert statuses["items[0].quantity"] == "type_invalid"


def test_failed_extraction_marks_every_golden_field_missing():
    scored = eval_invoices.score_invoice(GOLDEN, None)
    assert scored["summary"]["missing"] == scored["summary"]["fields"]
    assert scored["summary"]["exact"] == 0


def test_non_object_prediction_is_type_invalid():
    scored = eval_invoices.score_invoice(GOLDEN, ["not", "an", "invoice"])
    assert scored["summary"]["type_invalid"] == scored["summary"]["fields"]


def test_integer_json_numbers_match_golden_floats():
    predicted = GOLDEN.model_dump()
    predicted["items"][0]["unit_price"] = 12
    predicted["total"] = 42
    scored = eval_invoices.score_invoice(GOLDEN, predicted)
    statuses = {row["field"]: row["status"] for row in scored["fields"]}
    assert statuses["items[0].unit_price"] == "mismatch"
    assert statuses["total"] == "mismatch"


def test_lookup_rejects_malformed_paths_and_short_lists():
    invoice = GOLDEN.model_dump()
    assert eval_invoices.lookup(invoice, "vendor") == "Cedar Office Supplies"
    assert eval_invoices.lookup(invoice, "items[0].quantity") == 2
    assert eval_invoices.lookup(invoice, "items[9].quantity") is eval_invoices._MISSING
    assert eval_invoices.lookup(invoice, "items[].quantity") is eval_invoices._MISSING
    assert eval_invoices.lookup("invoice", "vendor") is eval_invoices._MISSING


def test_selection_helpers_reject_unknown_ids():
    with pytest.raises(ValueError, match="Unknown fixture"):
        eval_invoices.selected_media(["not-a-fixture"])
    with pytest.raises(ValueError, match="Unknown provider"):
        eval_invoices.selected_providers(["not-a-provider"])
    with pytest.raises(ValueError, match="Unknown mode"):
        eval_invoices.selected_modes(["batch"])
    assert eval_invoices.selected_media(None)[0]["id"] == "digital_pdf"
    assert eval_invoices.selected_providers(["openai"]) == ["openai"]
    assert eval_invoices.selected_modes(["async"]) == ["async"]


def test_report_from_recorded_predictions(tmp_path):
    records = [
        {
            "provider": "openai",
            "model": "openai:gpt-4.1-mini",
            "fixture": "digital_pdf",
            "mode": "sync",
            "prediction": GOLDEN.model_dump(),
            "error": None,
        },
        {
            "provider": "openai",
            "model": "openai:gpt-4.1-mini",
            "fixture": "png",
            "mode": "async",
            "prediction": None,
            "error": "SchemaValidationError: invalid",
        },
    ]
    report = eval_invoices.report_from_records(
        records, recorded_at="2026-12-30T00:00:00+00:00", live=False
    )
    assert report["models"] == ["openai:gpt-4.1-mini"]
    assert report["fixtures"] == ["digital_pdf", "png"]
    assert report["summary"]["documents"] == 2
    assert report["summary"]["exact_documents"] == 1
    text = eval_invoices.format_report(report)
    assert "2026-12-30T00:00:00+00:00" in text
    assert "not a universal accuracy claim" in text
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps({"cases": records}))
    loaded = eval_invoices.load_predictions(path)
    assert loaded[0]["fixture"] == "digital_pdf"
    path.write_text(json.dumps(records))
    assert eval_invoices.load_predictions(path)[1]["mode"] == "async"


def test_load_predictions_rejects_invalid_payloads(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="cases list"):
        eval_invoices.load_predictions(path)
    path.write_text("[1]")
    with pytest.raises(ValueError, match="must be an object"):
        eval_invoices.load_predictions(path)
    path.write_text('[{"provider": "openai"}]')
    with pytest.raises(ValueError, match="missing fixture"):
        eval_invoices.load_predictions(path)


def test_cli_refuses_to_run_without_live_or_predictions(capsys):
    with pytest.raises(SystemExit) as exited:
        eval_invoices.main([])
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert "--live" in err


def test_cli_scores_predictions_offline(tmp_path, capsys):
    path = tmp_path / "predictions.json"
    output = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            [
                {
                    "provider": "gemini",
                    "model": "google:gemini-2.5-flash",
                    "fixture": "jpeg",
                    "mode": "sync",
                    "prediction": GOLDEN.model_dump(),
                }
            ]
        )
    )
    assert eval_invoices.main(["--predictions", str(path), "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    assert "google:gemini-2.5-flash" in printed
    report = json.loads(output.read_text())
    assert report["live"] is False
    assert report["summary"]["exact_documents"] == 1


def test_cli_live_and_predictions_are_mutually_exclusive(tmp_path):
    path = tmp_path / "predictions.json"
    path.write_text("[]")
    with pytest.raises(SystemExit) as exited:
        eval_invoices.main(["--live", "--predictions", str(path)])
    assert exited.value.code == 2


def test_cli_live_requires_credentials(monkeypatch, capsys):
    for name in KEY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert eval_invoices.main(["--live", "--provider", "openai", "--fixture", "digital_pdf"]) == 1
    assert "Set OPENAI_API_KEY" in capsys.readouterr().err


def test_documented_command_stays_offline_without_live():
    environment = {name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"}
    for name in KEY_VARIABLES:
        environment.pop(name, None)
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 2
    assert "--live" in result.stderr


def test_invoice_schema_matches_live_harness():
    assert set(Invoice.model_fields) == {
        "vendor",
        "invoice_number",
        "total",
        "currency",
        "is_paid",
        "items",
    }


def test_extract_case_records_success_and_failure(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    media = eval_invoices.media_by_id("digital_pdf")

    monkeypatch.setattr(eval_invoices, "extract", lambda *args, **kwargs: GOLDEN)
    success = eval_invoices.extract_case("openai", media, "sync")
    assert success["prediction"]["invoice_number"] == GOLDEN.invoice_number
    assert success["error"] is None

    async def fake_async(*args, **kwargs):
        return GOLDEN

    monkeypatch.setattr(eval_invoices, "extract_async", fake_async)
    async_success = eval_invoices.extract_case("openai", media, "async")
    assert async_success["mode"] == "async"
    assert async_success["prediction"]["total"] == GOLDEN.total

    def boom(*args, **kwargs):
        raise ExtractionError("provider failed")

    monkeypatch.setattr(eval_invoices, "extract", boom)
    failed = eval_invoices.extract_case("openai", media, "sync")
    assert failed["prediction"] is None
    assert "ExtractionError" in failed["error"]


def test_openrouter_pdf_cases_keep_the_live_file_parser_plugin(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-key")
    pdf = eval_invoices.live_model("openrouter_gemini", eval_invoices.media_by_id("digital_pdf"))
    image = eval_invoices.live_model("openrouter_gemini", eval_invoices.media_by_id("png"))
    assert pdf.settings["plugins"] == [{"id": "file-parser", "pdf": {"engine": "native"}}]
    assert "plugins" not in image.settings
