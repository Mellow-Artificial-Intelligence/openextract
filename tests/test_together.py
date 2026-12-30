"""Together chat adapter: JSON Schema by default, tool mode, media limits, and finish reasons."""

import pytest
from pydantic import BaseModel

from openextract import SchemaValidationError, extract
from tests.helpers import Invoice, configured, custom, output


async def test_together_accepts_stop_and_eos_json_completions(run, provider):
    for reason in ("stop", "eos"):
        provider.reply(
            {"choices": [{"finish_reason": reason, "message": {"content": '{"total": 42}'}}]}
        )
        result = await run(Invoice, configured("together:Qwen/Qwen3.5-9B"), b"Total: 42")
        assert result.total == 42
        body = provider.bodies[-1]
        assert body["model"] == "Qwen/Qwen3.5-9B"
        assert body["response_format"]["json_schema"]["name"] == "extract"


def test_together_tool_mode_reads_forced_function_calls(provider):
    provider.reply(output("together-tool"))
    model = configured("together:test", output_mode="tool")
    assert extract(Invoice, model, b"Total: 42") == Invoice(total=42)
    body = provider.bodies[0]
    assert body["tools"][0]["function"]["name"] == "extract"
    assert body["tool_choice"] == {"type": "function", "function": {"name": "extract"}}
    assert "response_format" not in body


@pytest.mark.parametrize("reason", ["tool_calls", "function_call", "stop", "eos"])
def test_together_tool_mode_accepts_documented_finish_reasons(provider, reason):
    payload = output("together-tool")
    payload["choices"][0]["finish_reason"] = reason
    provider.reply(payload)
    assert extract(Invoice, configured("together:test", output_mode="tool"), b"text").total == 42


@pytest.mark.parametrize("media_type", ["application/pdf", "audio/mpeg", "video/mp4"])
def test_together_rejects_unsupported_media_before_any_request(provider, media_type):
    with pytest.raises(ValueError, match="together adapter does not support"):
        extract(Invoice, custom("together"), b"file", media_type=media_type)
    assert provider.requests == []


def test_together_json_schema_rejects_open_dictionaries_before_any_request(provider):
    class Data(BaseModel):
        values: dict[str, int]

    with pytest.raises(ValueError, match="open-ended dictionaries"):
        extract(Data, configured("together:test"), b"text")
    assert provider.requests == []

    provider.reply(output("together-tool", {"values": {"arbitrary": 2}}))
    model = configured("together:test", output_mode="tool")
    assert extract(Data, model, b"text").values == {"arbitrary": 2}


def test_together_truncated_tool_output_raises_schema_validation_error(provider):
    payload = output("together-tool")
    payload["choices"][0]["finish_reason"] = "length"
    provider.reply(payload)
    with pytest.raises(SchemaValidationError):
        extract(Invoice, configured("together:test", output_mode="tool"), b"text")
