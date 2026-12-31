"""Request builders and response readers for general structured-output APIs."""

import json
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel

from ._content import DOCUMENT_EXTENSIONS, PROMPT, Content
from ._diagnostics import gemini_stop_detail
from ._schemas import Schema, anthropic_json, openai_strict
from .models import ResolvedModel, merge_settings

type Request = tuple[str, dict[str, Any]]

_TOOL_DESCRIPTION = "Return the extracted information."
_INCOMPLETE = "The model response was not completed."
_INCOMPLETE_TOOL_CALL = "The model did not complete the extraction tool call."
_WEB_IMAGES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
_CHAT_AUDIO = {"audio/mpeg": "mp3", "audio/wav": "wav"}
_MISTRAL_OCR_IMAGES = {
    "image/jpeg",
    "image/png",
    "image/avif",
    "image/tiff",
    "image/gif",
    "image/heif",
    "image/heic",
    "image/bmp",
    "image/webp",
}
# Bedrock Converse VideoBlock formats, keyed by the media types files and URLs use.
_BEDROCK_VIDEOS = {
    "video/mp4": "mp4",
    "video/x-m4v": "mp4",
    "video/quicktime": "mov",
    "video/x-matroska": "mkv",
    "video/mkv": "mkv",
    "video/webm": "webm",
    "video/3gpp": "three_gp",
    "video/x-flv": "flv",
    "video/flv": "flv",
    "video/mpeg": "mpeg",
    "video/mpg": "mpg",
    "video/x-ms-wmv": "wmv",
}
# VideoSource: inline video is a base64 string shorter than 25 MB.
_BEDROCK_VIDEO_ENCODED_LIMIT = 25 * 1024 * 1024
_BEDROCK_VIDEO_FORMATS = "MKV, MOV, MP4, WebM, 3GP, FLV, MPEG, MPG, or WMV"
# Chat Completions variants: default JSON Schema, PDF, audio map, schema-in-prompt, finish aliases.
_CHAT_PROFILES = {
    "chat": (False, True, _CHAT_AUDIO, False, {}),
    "together": (
        True,
        False,
        {"audio/wav": "wav"},
        True,
        {"eos": "stop", "function_call": "tool_calls"},
    ),
}
# Each provider documents its own Office and OpenDocument allowlist.
_RESPONSES_DOCUMENTS = {
    media: extension
    for media, extension in DOCUMENT_EXTENSIONS.items()
    if extension not in (".dotx", ".odp", ".ods")
}
_GEMINI_DOCUMENTS = DOCUMENT_EXTENSIONS.keys() - {"application/rtf"}
_GEMINI_SPREADSHEETS = {
    media
    for media, extension in DOCUMENT_EXTENSIONS.items()
    if extension in (".xlsx", ".xls", ".ods")
}
# Converse DocumentBlock formats. PPT/PPTX and OpenDocument are not in the API.
_BEDROCK_DOCUMENT_FORMATS = {"pdf", "doc", "docx", "xls", "xlsx"}
_BEDROCK_DOCUMENTS = {
    media: extension[1:]
    for media, extension in DOCUMENT_EXTENSIONS.items()
    if extension[1:] in _BEDROCK_DOCUMENT_FORMATS
}
_GEMINI_OUTPUT_SETTINGS = {
    "responseMimeType",
    "responseJsonSchema",
    "responseSchema",
    "responseFormat",
}
# Top-level fields that carry the request structure in at least one API.
_STRUCTURE_FIELDS = {
    "model",
    "input",
    "instructions",
    "messages",
    "system",
    "contents",
    "systemInstruction",
    "tools",
    "tool_choice",
    "toolConfig",
    "text",
    "response_format",
    "output_config",
    "output_format",
    "format",
}


def request(
    schema: type[BaseModel], model: ResolvedModel, content: Content, instructions: str | None
) -> Request:
    """Build the provider request, then merge the caller's generation settings into it."""
    build, _ = _ADAPTERS[model.api]
    json_schema = content.reuse("json_schema", schema.model_json_schema)
    path, body = build(model, json_schema, content, instructions)
    if model.api != "gemini":
        # Anthropic's max_tokens is a default, not a field callers are kept from configuring.
        managed = (body.keys() | _STRUCTURE_FIELDS) - {"max_tokens"}
        merge_settings(body, model.config.settings, managed)
    if body.get("stream"):
        raise ValueError("Streaming is not supported by extract; omit settings['stream'].")
    return path, body


def parse[T: BaseModel](schema: type[T], model: ResolvedModel, payload: dict[str, Any]) -> T:
    """Validate the structured output, rejecting refusals and incomplete generations."""
    _, read = _ADAPTERS[model.api]
    if model.api in _CHAT_PROFILES:
        payload = _map_chat_finish(payload, _CHAT_PROFILES[model.api][4])
        read = _read_chat_json if _chat_json_mode(model) else _read_chat
    elif model.config.output_mode == "json_schema":
        read = _JSON_READERS[model.api]
    output = read(payload)
    if not isinstance(output, (str, dict)) or output == "":
        raise ValueError("The model returned no structured output.")
    # Tool inputs arrive decoded; re-encode them so strict types keep JSON validation semantics.
    return schema.model_validate_json(json.dumps(output) if isinstance(output, dict) else output)


def _build_responses(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    if content.is_text:
        document = {"type": "input_text", "text": content.text}
    elif content.is_image:
        document = {"type": "input_image", "image_url": content.data_uri}
    elif extension := _RESPONSES_DOCUMENTS.get(content.media_type):
        filename = "document" + extension
        document = {"type": "input_file", "file_data": content.data_uri, "filename": filename}
    else:
        raise _unsupported_media_error(model.api, content)
    strict_schema = content.reuse("openai_strict", lambda: openai_strict(schema))
    output = {"type": "json_schema", "name": "extract", "schema": strict_schema, "strict": True}
    body = {
        "model": model.model_name,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": PROMPT}, document]}],
        "text": {"format": output},
    }
    if instructions:
        body["instructions"] = instructions
    return "/responses", body


def _read_responses(payload: dict[str, Any]) -> Any:
    if payload.get("status") != "completed":
        raise ValueError(_INCOMPLETE)
    parts = [
        part
        for message in payload["output"]
        if message["type"] == "message"
        for part in message["content"]
    ]
    if any(part["type"] == "refusal" for part in parts):
        raise ValueError("The model refused to extract the document.")
    return "".join(part["text"] for part in parts if part["type"] == "output_text")


def _chat_json_mode(model: ResolvedModel) -> bool:
    json_default, *_ = _CHAT_PROFILES[model.api]
    if json_default:
        return model.config.output_mode != "tool"
    return model.config.output_mode == "json_schema"


def _map_chat_finish(payload: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    if not aliases:
        return payload
    choice = dict(payload["choices"][0])
    choice["finish_reason"] = aliases.get(choice["finish_reason"], choice["finish_reason"])
    return {**payload, "choices": [choice, *payload["choices"][1:]]}


def _build_chat(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    _, pdf, audio, schema_in_prompt, _ = _CHAT_PROFILES[model.api]
    document = _chat_document(content, model.api, pdf=pdf, audio=audio)
    prompt = PROMPT
    json_mode = _chat_json_mode(model)
    if json_mode:
        strict_schema = content.reuse("openai_strict", lambda: openai_strict(schema))
        if schema_in_prompt:
            prompt = f"{PROMPT} Return JSON for this schema: {json.dumps(strict_schema)}"
        output = {"name": "extract", "strict": True, "schema": strict_schema}
        extra: dict[str, Any] = {"response_format": {"type": "json_schema", "json_schema": output}}
    else:
        tool = {"name": "extract", "description": _TOOL_DESCRIPTION, "parameters": schema}
        extra = {
            "tools": [{"type": "function", "function": tool}],
            "tool_choice": {"type": "function", "function": {"name": "extract"}},
        }
    messages = [*_system_messages(instructions), _user_message(prompt, document)]
    return "/chat/completions", {"model": model.model_name, "messages": messages, **extra}


def _read_chat(payload: dict[str, Any]) -> Any:
    choice = payload["choices"][0]
    message = choice["message"]
    # A forced function call can report a natural stop even with complete tool arguments.
    if choice["finish_reason"] not in ("tool_calls", "stop") or message.get("refusal"):
        raise ValueError(_INCOMPLETE_TOOL_CALL)
    calls = [call["function"] for call in message.get("tool_calls", [])]
    return _extract_tool_arguments(calls, "arguments")


def _read_chat_json(payload: dict[str, Any]) -> Any:
    choice = payload["choices"][0]
    message = choice["message"]
    if choice["finish_reason"] != "stop" or message.get("refusal") or message.get("tool_calls"):
        raise ValueError("The model did not complete a JSON Schema response.")
    if not isinstance(message["content"], str):
        raise ValueError("Expected JSON text in the model response.")
    return message["content"]


def _build_deepseek(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    """Responses JSON Schema. Chat Completions accepts only json_object, not json_schema."""
    if content.is_text:
        document = {"type": "input_text", "text": content.text}
    elif content.media_type in _WEB_IMAGES:
        document = {"type": "input_image", "image_url": content.data_uri}
    else:
        raise _unsupported_media_error("deepseek", content)
    output = {"type": "json_schema", "name": "extract", "schema": openai_strict(schema)}
    body = {
        "model": model.model_name,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": PROMPT}, document]}],
        "text": {"format": output},
    }
    if instructions:
        body["instructions"] = instructions
    return "/responses", body


def _build_cohere(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    prompt = PROMPT + " Return the extracted information as JSON."
    document = _chat_document(content, "cohere")
    messages = [*_system_messages(instructions), _user_message(prompt, document)]
    output = {"type": "json_object", "schema": schema}
    return "/chat", {"model": model.model_name, "messages": messages, "response_format": output}


def _read_cohere(payload: dict[str, Any]) -> Any:
    if payload["finish_reason"].lower() != "complete":
        raise ValueError(_INCOMPLETE)
    return "".join(part["text"] for part in payload["message"]["content"] if part["type"] == "text")


def _build_anthropic(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    if content.is_text:
        document = _text_block(content.text)
    elif content.is_pdf or content.media_type in _WEB_IMAGES:
        source = {"type": "base64", "media_type": content.media_type, "data": content.base64}
        document = {"type": "document" if content.is_pdf else "image", "source": source}
    else:
        raise _unsupported_media_error("anthropic", content)
    body = {
        "model": model.model_name,
        "max_tokens": 4096,
        "messages": [_user_message(PROMPT, document)],
    }
    if instructions:
        body["system"] = instructions
    if model.config.output_mode == "json_schema":
        adapted = content.reuse("anthropic_json", lambda: anthropic_json(schema))
        output = {"type": "json_schema", "schema": adapted}
        body["output_config"] = {"format": output}
    else:
        tool = {"name": "extract", "description": _TOOL_DESCRIPTION, "input_schema": schema}
        body["tools"] = [tool]
        body["tool_choice"] = {"type": "tool", "name": "extract"}
    return "/messages", body


def _read_anthropic(payload: dict[str, Any]) -> Any:
    if payload["stop_reason"] != "tool_use":
        raise ValueError(_INCOMPLETE_TOOL_CALL)
    calls = [part for part in payload["content"] if part["type"] == "tool_use"]
    return _extract_tool_arguments(calls, "input")


def _read_anthropic_json(payload: dict[str, Any]) -> Any:
    if payload["stop_reason"] != "end_turn":
        raise ValueError("The model refused or did not complete a JSON Schema response.")
    parts = payload["content"]
    if any(part["type"] == "tool_use" for part in parts):
        raise ValueError("Unexpected tool call in a JSON Schema response.")
    texts = [part["text"] for part in parts if part["type"] == "text"]
    if len(texts) != 1 or not isinstance(texts[0], str):
        raise ValueError("Expected one JSON text block in the model response.")
    return texts[0]


def _build_gemini(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    media = content.media_type
    if content.is_text:
        document: dict[str, Any] = {"text": content.text}
    elif media.startswith(("image/", "audio/", "video/")) or media in _GEMINI_DOCUMENTS:
        document = {"inlineData": {"mimeType": media, "data": content.base64}}
    else:
        raise _unsupported_media_error("gemini", content)
    settings = dict(model.config.settings)
    if "spreadsheetMetadata" in settings:
        if media not in _GEMINI_SPREADSHEETS:
            raise ValueError("spreadsheetMetadata requires an XLSX, XLS, or ODS input.")
        document["spreadsheetMetadata"] = settings.pop("spreadsheetMetadata")
    generation_config = {"responseMimeType": "application/json", "responseJsonSchema": schema}
    merge_settings(generation_config, settings, _GEMINI_OUTPUT_SETTINGS, "structured output")
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": PROMPT}, document]}],
        "generationConfig": generation_config,
    }
    if instructions:
        body["systemInstruction"] = {"parts": [{"text": instructions}]}
    return f"/models/{quote(model.model_name, safe='')}:generateContent", body


def _read_gemini(payload: dict[str, Any]) -> Any:
    if detail := gemini_stop_detail(payload):
        raise ValueError(detail)
    parts = payload["candidates"][0]["content"]["parts"]
    return "".join(part["text"] for part in parts if "text" in part and not part.get("thought"))


def _build_ollama(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    message: dict[str, Any] = {"role": "user", "content": PROMPT}
    if content.is_text:
        message["content"] += "\n\n" + content.text
    elif content.is_image:
        message["images"] = [content.base64]
    else:
        raise _unsupported_media_error("ollama", content)
    messages = [*_system_messages(instructions), message]
    body = {"model": model.model_name, "messages": messages, "format": schema, "stream": False}
    return "/api/chat", body


def _read_ollama(payload: dict[str, Any]) -> Any:
    if payload.get("done") is not True or payload.get("done_reason", "stop") != "stop":
        raise ValueError(_INCOMPLETE)
    return payload["message"]["content"]


def _build_mistral_ocr(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    if content.is_pdf:
        document = {"type": "document_url", "document_url": content.data_uri}
    elif content.media_type in _MISTRAL_OCR_IMAGES:
        document = {"type": "image_url", "image_url": content.data_uri}
    else:
        raise _unsupported_media_error("mistral-ocr", content)
    output = {"name": "extract", "schema": schema, "strict": True}
    return "/ocr", {
        "model": model.model_name,
        "document": document,
        "document_annotation_format": {"type": "json_schema", "json_schema": output},
        "document_annotation_prompt": f"{PROMPT}\n{instructions or ''}".strip(),
        "bbox_annotation_format": None,
        "include_image_base64": False,
    }


def _read_mistral_ocr(payload: dict[str, Any]) -> Any:
    return payload["document_annotation"]


def _build_bedrock(
    model: ResolvedModel, schema: Schema, content: Content, instructions: str | None
) -> Request:
    if content.is_text:
        document: dict[str, Any] = {"text": content.text}
    elif content.media_type in _WEB_IMAGES:
        image_format = content.media_type.split("/")[1]
        document = {"image": {"format": image_format, "source": {"bytes": content.base64}}}
    elif document_format := _BEDROCK_DOCUMENTS.get(content.media_type):
        document = {
            "document": {
                "format": document_format,
                "name": "document",
                "source": {"bytes": content.base64},
            }
        }
    elif content.media_type.startswith("video/"):
        document = _bedrock_video(content)
    else:
        raise _unsupported_media_error("bedrock", content)
    tool = {"name": "extract", "description": _TOOL_DESCRIPTION, "inputSchema": {"json": schema}}
    body = {
        "messages": [{"role": "user", "content": [{"text": PROMPT}, document]}],
        "toolConfig": {"tools": [{"toolSpec": tool}], "toolChoice": {"tool": {"name": "extract"}}},
    }
    if instructions:
        body["system"] = [{"text": instructions}]
    return f"/model/{quote(model.model_name, safe='')}/converse", body


def _read_bedrock(payload: dict[str, Any]) -> Any:
    if payload["stopReason"] != "tool_use":
        raise ValueError(_INCOMPLETE_TOOL_CALL)
    parts = payload["output"]["message"]["content"]
    calls = [part["toolUse"] for part in parts if "toolUse" in part]
    return _extract_tool_arguments(calls, "input")


def _bedrock_video(content: Content) -> dict[str, Any]:
    """Encode inline Converse video, rejecting formats and sizes the API refuses."""
    video_format = _BEDROCK_VIDEOS.get(content.media_type)
    if video_format is None:
        raise ValueError(
            f"The bedrock adapter does not support {content.media_type} video inputs. "
            f"Use {_BEDROCK_VIDEO_FORMATS}."
        )
    if 4 * ((len(content.data) + 2) // 3) >= _BEDROCK_VIDEO_ENCODED_LIMIT:
        raise ValueError(
            "Bedrock Converse inline video must be smaller than 25 MB after base64 encoding."
        )
    return {"video": {"format": video_format, "source": {"bytes": content.base64}}}


def _chat_document(
    content: Content,
    api: str,
    *,
    pdf: bool = False,
    audio: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Encode a source as Chat Completions content; Cohere accepts only text and images."""
    if content.is_text:
        return _text_block(content.text)
    if content.is_image:
        return {"type": "image_url", "image_url": {"url": content.data_uri}}
    if pdf and content.is_pdf:
        file = {"filename": "document.pdf", "file_data": content.data_uri}
        return {"type": "file", "file": file}
    if audio and content.media_type in audio:
        encoded = {"data": content.base64, "format": audio[content.media_type]}
        return {"type": "input_audio", "input_audio": encoded}
    raise _unsupported_media_error(api, content)


def _text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _user_message(prompt: str, document: dict[str, Any]) -> dict[str, Any]:
    return {"role": "user", "content": [_text_block(prompt), document]}


def _system_messages(instructions: str | None) -> list[dict[str, Any]]:
    return [{"role": "system", "content": instructions}] if instructions else []


def _unsupported_media_error(api: str, content: Content) -> ValueError:
    return ValueError(f"The {api} adapter does not support {content.media_type} inputs.")


def _extract_tool_arguments(calls: list[dict[str, Any]], arguments_key: str) -> Any:
    """Return the arguments of the one forced ``extract`` call."""
    if len(calls) != 1 or calls[0]["name"] != "extract":
        raise ValueError("Expected exactly one extraction tool call.")
    return calls[0][arguments_key]


# API: (request builder, default response reader).
_ADAPTERS = {
    "responses": (_build_responses, _read_responses),
    "chat": (_build_chat, _read_chat),
    "together": (_build_chat, _read_chat_json),
    "anthropic": (_build_anthropic, _read_anthropic),
    "gemini": (_build_gemini, _read_gemini),
    "ollama": (_build_ollama, _read_ollama),
    "cohere": (_build_cohere, _read_cohere),
    "bedrock": (_build_bedrock, _read_bedrock),
    "mistral-ocr": (_build_mistral_ocr, _read_mistral_ocr),
    "deepseek": (_build_deepseek, _read_responses),
}
_JSON_READERS = {"anthropic": _read_anthropic_json}
