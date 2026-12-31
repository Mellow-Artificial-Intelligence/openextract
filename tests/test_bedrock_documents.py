"""Bedrock Converse accepts PDF and Office Word/Excel documents as document blocks."""

import base64

import httpx
import pytest

from openextract import extract
from tests.helpers import Invoice, configured, output

BEDROCK = configured("bedrock:test", base_url="https://example.com")
DATA = b"\x00\xffmock document bytes"
DOCUMENTS = [
    ("pdf", "application/pdf", "pdf"),
    ("doc", "application/msword", "doc"),
    ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
    ("xls", "application/vnd.ms-excel", "xls"),
    ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
]
UNSUPPORTED = [
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.oasis.opendocument.text",
    "application/vnd.oasis.opendocument.spreadsheet",
    "application/vnd.oasis.opendocument.presentation",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.template",
    "application/rtf",
]


def document_block(document_format):
    """``DATA`` as the Converse API should receive it."""
    return {
        "document": {
            "format": document_format,
            "name": "document",
            "source": {"bytes": base64.b64encode(DATA).decode()},
        }
    }


@pytest.mark.parametrize("extension,media_type,document_format", DOCUMENTS)
@pytest.mark.parametrize("source_kind", ["path", "bytes"])
async def test_office_document_is_sent_as_a_converse_document_block(
    run, provider, tmp_path, extension, media_type, document_format, source_kind
):
    path = tmp_path / f"invoice.{extension}"
    path.write_bytes(DATA)
    # A path's extension names the media type; raw bytes need the caller to pass it.
    source, explicit_type = (path, None) if source_kind == "path" else (DATA, media_type)
    provider.reply(output("bedrock"))
    result = await run(Invoice, BEDROCK, source, "Use the final total.", media_type=explicit_type)
    assert result == Invoice(total=42)
    (request,), (body,) = provider.requests, provider.bodies
    assert request.url.path == "/model/test/converse"
    assert request.headers["authorization"] == "Bearer test-key"
    content = body["messages"][0]["content"]
    assert content[0]["text"]
    assert content[1] == document_block(document_format)
    assert body["system"] == [{"text": "Use the final total."}]
    assert body["toolConfig"]["toolChoice"] == {"tool": {"name": "extract"}}


async def test_document_url_is_downloaded_before_the_bedrock_request(run, provider):
    media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    def download(request):
        return httpx.Response(200, content=DATA, headers={"content-type": media_type})

    provider.reply(download, output("bedrock"))
    assert await run(Invoice, BEDROCK, "https://example.com/download") == Invoice(total=42)
    assert [request.method for request in provider.requests] == ["GET", "POST"]
    assert provider.requests[0].url == "https://example.com/download"
    assert provider.bodies[0]["messages"][0]["content"][1] == document_block("xlsx")


@pytest.mark.parametrize("media_type", UNSUPPORTED)
def test_powerpoint_opendocument_and_other_binaries_remain_unsupported(provider, media_type):
    with pytest.raises(ValueError, match="bedrock adapter does not support"):
        extract(Invoice, BEDROCK, b"document", media_type=media_type)
    assert provider.requests == []
