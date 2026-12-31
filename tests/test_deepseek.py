"""DeepSeek uses Responses JSON Schema; Chat Completions json_schema is not supported."""

import pytest
from pydantic import BaseModel

from openextract import SchemaValidationError, extract
from openextract._schemas import openai_strict
from tests.helpers import Invoice, configured, output

SCHEMA = Invoice.model_json_schema()
PNG = "iVBORw=="
PNG_URI = "data:image/png;base64," + PNG


def deepseek(**options):
    return configured("deepseek:deepseek-flash", **options)


@pytest.mark.parametrize("instructions", [None, "Use EUR."])
async def test_requests_responses_json_schema_without_chat_fields(run, provider, instructions):
    provider.reply(output("responses"))
    assert await run(Invoice, deepseek(), "Total: 42", instructions) == Invoice(total=42)
    request, body = provider.requests[0], provider.bodies[0]
    assert request.url == "https://api.deepseek.com/responses"
    assert request.headers["authorization"] == "Bearer test-key"
    assert body["model"] == "deepseek-flash"
    assert "Total: 42" in str(body["input"])
    assert body["text"]["format"] == {
        "type": "json_schema",
        "name": "extract",
        "schema": openai_strict(SCHEMA),
    }
    assert "response_format" not in body
    assert "tools" not in body
    if instructions:
        assert body["instructions"] == instructions
    else:
        assert "instructions" not in body


@pytest.mark.parametrize(
    "media_type,expected",
    [
        ("image/png", {"type": "input_image", "image_url": PNG_URI}),
        ("image/jpeg", {"type": "input_image", "image_url": "data:image/jpeg;base64," + PNG}),
        ("image/gif", {"type": "input_image", "image_url": "data:image/gif;base64," + PNG}),
        ("image/webp", {"type": "input_image", "image_url": "data:image/webp;base64," + PNG}),
    ],
)
def test_encodes_supported_images(provider, media_type, expected):
    provider.reply(output("responses"))
    extract(Invoice, deepseek(), b"\x89PNG", media_type=media_type)
    assert provider.bodies[0]["input"][-1]["content"][-1] == expected


@pytest.mark.parametrize(
    "media_type",
    ["application/pdf", "audio/mpeg", "image/tiff", "application/vnd.ms-excel"],
)
def test_unsupported_media_is_rejected_before_any_request(provider, media_type):
    with pytest.raises(ValueError, match="deepseek adapter does not support"):
        extract(Invoice, deepseek(), b"file", media_type=media_type)
    assert provider.requests == []


@pytest.mark.parametrize(
    "payload",
    [
        output("responses") | {"status": "incomplete"},
        {"status": "completed", "output": [{"type": "reasoning"}]},
        {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "refusal"}]}],
        },
        {
            "status": "completed",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "not JSON"}]}
            ],
        },
    ],
)
def test_refusals_and_incomplete_output_raise_schema_validation_error(provider, payload):
    provider.reply(payload)
    with pytest.raises(SchemaValidationError):
        extract(Invoice, deepseek(), b"text")
    assert len(provider.requests) == 1


def test_environment_base_url_override(monkeypatch, provider):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://proxy.example/")
    provider.reply(output("responses"))
    extract(Invoice, "deepseek:deepseek-flash", b"text")
    assert provider.requests[0].url == "https://proxy.example/responses"
    assert provider.requests[0].headers["authorization"] == "Bearer env-key"


def test_open_dictionaries_are_rejected_before_any_request(provider):
    class Data(BaseModel):
        values: dict[str, int]

    with pytest.raises(ValueError, match="open-ended dictionaries"):
        extract(Data, deepseek(), b"text")
    assert provider.requests == []
