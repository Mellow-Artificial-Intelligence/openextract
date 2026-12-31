"""Cross-language parity: shared fixtures for media detection and provider requests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, Field

from openextract import Model, _content, extract
from tests.helpers import Invoice, output

FIXTURES = Path(__file__).parent / "fixtures" / "parity"
MEDIA_CASES = json.loads((FIXTURES / "media.json").read_text())["cases"]
REQUEST_CASES = json.loads((FIXTURES / "requests.json").read_text())["cases"]


class Triage(BaseModel):
    is_paid: bool = Field(description="Has the amount been paid in full?")


class ExtractTotal(BaseModel):
    total: float


SCHEMAS = {"invoice": Invoice, "triage": Triage, "extract": ExtractTotal}


def _ids(cases: list[dict[str, Any]]) -> list[str]:
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids)), "parity fixture ids must be unique"
    return ids


def _bytes(source: dict[str, Any]) -> bytes:
    return bytes.fromhex(source["hex"])


def _source_value(source: dict[str, Any], tmp_path: Path) -> str | bytes | Path:
    kind = source["kind"]
    if kind == "text":
        return source["text"]
    if kind == "bytes":
        return _bytes(source)
    if kind == "path":
        path = tmp_path / source["name"]
        path.write_bytes(_bytes(source))
        return path
    raise AssertionError(f"unsupported source kind {kind!r}")


def _assert_media(content: _content.Content, expect: dict[str, Any]) -> None:
    assert content.media_type == expect["media_type"]
    assert content.is_text is expect["is_text"]
    assert content.is_image is expect["is_image"]
    assert content.is_pdf is expect["is_pdf"]


def _load_media(case: dict[str, Any], tmp_path: Path, provider) -> _content.Content:
    source = case["source"]
    media_type = case.get("media_type")
    if source["kind"] != "url":
        return _content.load(_source_value(source, tmp_path), media_type)

    def handler(request: httpx.Request) -> httpx.Response:
        headers = {}
        if source["content_type"]:
            headers["content-type"] = source["content_type"]
        return httpx.Response(200, content=_bytes(source), headers=headers)

    provider.reply(handler)
    return _content.load("https://example.com" + source["path"], media_type)


@pytest.mark.parametrize("case", MEDIA_CASES, ids=_ids(MEDIA_CASES))
def test_media_detection_matches_shared_fixtures(case, tmp_path, provider):
    expect = case["expect"]
    if expect["status"] == "error":
        with pytest.raises(ValueError, match=expect["error_contains"]):
            _load_media(case, tmp_path, provider)
        return
    _assert_media(_load_media(case, tmp_path, provider), expect)


def _reply(api: str, output_mode: str | None) -> dict[str, Any]:
    if api == "openai-decisions":
        return {"answers": [{"name": "is_paid", "type": "predicate", "probability": 0.9}]}
    if api in {"gemini-decisions", "openrouter-decisions"}:
        return {"answers": {"is_paid": {"type": "noul", "noul": 0.9}}}
    if api == "openrouter-extractions":
        return {"answers": {"total": {"value": 42.0}}}
    if api == "chat" and output_mode == "json_schema":
        return output("chat-json")
    if api == "together" and output_mode == "tool":
        return output("together-tool")
    if api == "anthropic" and output_mode == "json_schema":
        return output("anthropic-json")
    if api == "deepseek":
        return output("responses")
    return output(api)


def _model(case: dict[str, Any]) -> Model:
    options: dict[str, Any] = {
        "api_key": "test-key",
        "max_retries": 0,
        "validation_retries": 0,
        "base_url": "https://example.com",
    }
    if output_mode := case.get("output_mode"):
        options["output_mode"] = output_mode
    if case["api"] == "mistral-ocr":
        return Model("mistral:ocr", api="mistral-ocr", **options)
    return Model(case["model"], **options)


def _document(body: dict[str, Any], api: str) -> Any:
    if api in {"responses", "deepseek"}:
        return body["input"][-1]["content"][-1]
    if api == "gemini":
        return body["contents"][-1]["parts"][-1]
    if api == "ollama":
        return body["messages"][-1]
    if api == "mistral-ocr":
        return {
            "document": body["document"],
            "document_annotation_prompt": body["document_annotation_prompt"],
        }
    if api == "openai-decisions":
        return body["input"][-1]["content"][-1]
    if api == "gemini-decisions":
        return body["input"][-1]
    if api == "openrouter-decisions":
        return body["state"][-1]
    if api == "openrouter-extractions":
        payload = {"state": body.get("state")}
        if "assets" in body:
            payload["assets"] = body["assets"]
        return payload
    return body["messages"][-1]["content"][-1]


def _instructions(body: dict[str, Any], api: str) -> Any:
    if api in {"responses", "deepseek"}:
        return body.get("instructions")
    if api == "anthropic":
        return body.get("system")
    if api == "gemini":
        instruction = body.get("systemInstruction")
        return instruction["parts"][0]["text"] if instruction else None
    if api == "bedrock":
        system = body.get("system")
        return system[0]["text"] if system else None
    if api in {"chat", "ollama", "cohere"}:
        first = body["messages"][0]
        return first["content"] if first.get("role") == "system" else None
    if api == "mistral-ocr":
        return body.get("document_annotation_prompt")
    if api == "openai-decisions":
        return body["input"][0]["content"]
    if api == "gemini-decisions":
        return [part["text"] for part in body["input"][:-1] if part.get("type") == "text"]
    if api == "openrouter-decisions":
        return body["state"][:-1]
    return None


def _path_matches(path: str, suffix: str) -> bool:
    if suffix == "/chat":
        return path == "/chat" or path.endswith("/v2/chat")
    return path.endswith(suffix)


@pytest.mark.parametrize("case", REQUEST_CASES, ids=_ids(REQUEST_CASES))
def test_provider_requests_match_shared_fixtures(case, tmp_path, provider):
    expect = case["expect"]
    provider.reply(_reply(case["api"], case.get("output_mode")))
    schema = SCHEMAS[case["schema"]]
    source = _source_value(case["source"], tmp_path)
    kwargs: dict[str, Any] = {}
    if "media_type" in case:
        kwargs["media_type"] = case["media_type"]
    if expect["status"] == "error":
        with pytest.raises(ValueError, match=expect["error_contains"]):
            extract(schema, _model(case), source, case.get("instructions"), **kwargs)
        assert provider.requests == []
        return
    extract(schema, _model(case), source, case.get("instructions"), **kwargs)
    request, body = provider.requests[0], provider.bodies[0]
    assert _path_matches(request.url.path, expect["path_endswith"])
    assert _document(body, case["api"]) == expect["document"]
    if "instructions" in expect:
        assert _instructions(body, case["api"]) == expect["instructions"]
    if expect.get("has_response_format"):
        assert "response_format" in body
    if expect.get("has_output_config"):
        assert "output_config" in body
