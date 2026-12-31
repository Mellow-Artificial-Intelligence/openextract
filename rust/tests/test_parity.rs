//! Cross-language parity: shared fixtures for media detection and provider requests.

mod common;

use std::path::{Path, PathBuf};

use openextract::content::load;
use openextract::{ExtractOptions, Model, OutputMode, Source, extract_with_options};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::tempdir;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

use common::{Invoice, output};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
struct Triage {
    /// Has the amount been paid in full?
    is_paid: bool,
}

fn fixtures_dir() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/parity");
    dir.is_dir().then_some(dir)
}

fn load_cases(name: &str) -> Option<Vec<Value>> {
    let dir = fixtures_dir()?;
    let text = std::fs::read_to_string(dir.join(name)).unwrap_or_else(|err| {
        panic!("shared parity fixture {name} is missing: {err}");
    });
    let payload: Value = serde_json::from_str(&text).expect("parity fixture JSON");
    let cases = payload["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("{name} must contain a cases array"))
        .clone();
    let mut ids: Vec<&str> = cases
        .iter()
        .map(|case| case["id"].as_str().expect("case id"))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), cases.len(), "parity fixture ids must be unique");
    Some(cases)
}

fn decode_hex(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2), "hex length");
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex byte"))
        .collect()
}

fn source_bytes(source: &Value) -> Vec<u8> {
    decode_hex(source["hex"].as_str().expect("hex"))
}

fn skip_without_fixtures() -> bool {
    if fixtures_dir().is_none() {
        eprintln!(
            "skipping parity tests: shared fixtures live at the repository root and are not packaged with the crate"
        );
        true
    } else {
        false
    }
}

async fn load_media(case: &Value, dir: &Path) -> openextract::Result<openextract::Content> {
    let source = &case["source"];
    let media_type = case.get("media_type").and_then(Value::as_str);
    match source["kind"].as_str().expect("kind") {
        "text" => {
            load(
                Source::Text(source["text"].as_str().expect("text").to_string()),
                media_type,
            )
            .await
        }
        "bytes" => load(Source::Bytes(source_bytes(source)), media_type).await,
        "path" => {
            let path = dir.join(source["name"].as_str().expect("name"));
            std::fs::write(&path, source_bytes(source)).unwrap();
            load(Source::Path(path), media_type).await
        }
        "url" => {
            let server = MockServer::start().await;
            let mut response = ResponseTemplate::new(200).set_body_bytes(source_bytes(source));
            if let Some(content_type) = source["content_type"].as_str()
                && !content_type.is_empty()
            {
                response = response.insert_header("content-type", content_type);
            }
            Mock::given(method("GET"))
                .respond_with(response)
                .mount(&server)
                .await;
            let url = format!("{}{}", server.uri(), source["path"].as_str().expect("path"));
            load(Source::Url(url), media_type).await
        }
        other => panic!("unsupported source kind {other}"),
    }
}

fn assert_media(content: &openextract::Content, expect: &Value) {
    assert_eq!(content.media_type, expect["media_type"].as_str().unwrap());
    assert_eq!(content.is_text(), expect["is_text"].as_bool().unwrap());
    assert_eq!(content.is_image(), expect["is_image"].as_bool().unwrap());
    assert_eq!(content.is_pdf(), expect["is_pdf"].as_bool().unwrap());
}

#[tokio::test]
async fn media_detection_matches_shared_fixtures() {
    if skip_without_fixtures() {
        return;
    }
    let cases = load_cases("media.json").expect("media fixtures");
    let dir = tempdir().unwrap();
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let expect = &case["expect"];
        let result = load_media(&case, dir.path()).await;
        if expect["status"] == "error" {
            let err = result.expect_err(&format!("{id} should fail"));
            let needle = expect["error_contains"].as_str().unwrap();
            assert!(
                err.to_string().contains(needle),
                "{id}: {err} did not contain {needle}"
            );
            continue;
        }
        let content = result.unwrap_or_else(|err| panic!("{id}: {err}"));
        assert_media(&content, expect);
    }
}

fn reply_for(api: &str, output_mode: Option<&str>) -> Value {
    match api {
        "openai-decisions" => json!({
            "answers": [{"name": "is_paid", "type": "predicate", "probability": 0.9}]
        }),
        "gemini-decisions" | "openrouter-decisions" => json!({
            "answers": {"is_paid": {"type": "noul", "noul": 0.9}}
        }),
        "openrouter-extractions" => json!({"answers": {"total": {"value": 42.0}}}),
        "chat" if output_mode == Some("json_schema") => output("chat-json", None),
        "together" if output_mode == Some("tool") => output("together-tool", None),
        "anthropic" if output_mode == Some("json_schema") => output("anthropic-json", None),
        "deepseek" => output("responses", None),
        other => output(other, None),
    }
}

fn model_for(case: &Value, server: &MockServer) -> Model {
    let mut model = if case["api"] == "mistral-ocr" {
        Model::new("mistral:ocr").with_api(openextract::Api::MistralOcr)
    } else {
        Model::new(case["model"].as_str().unwrap())
    };
    model = model
        .with_base_url(server.uri())
        .with_api_key("test-key")
        .with_max_retries(0)
        .with_validation_retries(0);
    match case.get("output_mode").and_then(Value::as_str) {
        Some("json_schema") => model = model.with_output_mode(OutputMode::JsonSchema),
        Some("tool") => model = model.with_output_mode(OutputMode::Tool),
        _ => {}
    }
    model
}

fn document(body: &Value, api: &str) -> Value {
    match api {
        "responses" | "deepseek" => body["input"].as_array().unwrap().last().unwrap()["content"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone(),
        "gemini" => body["contents"].as_array().unwrap().last().unwrap()["parts"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone(),
        "ollama" => body["messages"].as_array().unwrap().last().unwrap().clone(),
        "mistral-ocr" => json!({
            "document": body["document"],
            "document_annotation_prompt": body["document_annotation_prompt"],
        }),
        "openai-decisions" => body["input"].as_array().unwrap().last().unwrap()["content"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone(),
        "gemini-decisions" => body["input"].as_array().unwrap().last().unwrap().clone(),
        "openrouter-decisions" => body["state"].as_array().unwrap().last().unwrap().clone(),
        "openrouter-extractions" => {
            let mut payload = json!({"state": body.get("state").cloned().unwrap_or(Value::Null)});
            if let Some(assets) = body.get("assets") {
                payload["assets"] = assets.clone();
            }
            payload
        }
        _ => body["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone(),
    }
}

fn instructions_of(body: &Value, api: &str) -> Value {
    match api {
        "responses" | "deepseek" => body.get("instructions").cloned().unwrap_or(Value::Null),
        "anthropic" => body.get("system").cloned().unwrap_or(Value::Null),
        "gemini" => body
            .get("systemInstruction")
            .and_then(|value| value["parts"][0]["text"].as_str())
            .map(|text| json!(text))
            .unwrap_or(Value::Null),
        "bedrock" => body
            .get("system")
            .and_then(|value| value[0]["text"].as_str())
            .map(|text| json!(text))
            .unwrap_or(Value::Null),
        "chat" | "ollama" | "cohere" => {
            let first = &body["messages"][0];
            if first["role"] == "system" {
                first["content"].clone()
            } else {
                Value::Null
            }
        }
        "mistral-ocr" => body
            .get("document_annotation_prompt")
            .cloned()
            .unwrap_or(Value::Null),
        "openai-decisions" => body["input"][0]["content"].clone(),
        "gemini-decisions" => {
            let input = body["input"].as_array().unwrap();
            Value::Array(
                input[..input.len() - 1]
                    .iter()
                    .filter(|part| part["type"] == "text")
                    .map(|part| part["text"].clone())
                    .collect(),
            )
        }
        "openrouter-decisions" => {
            let state = body["state"].as_array().unwrap();
            Value::Array(state[..state.len() - 1].to_vec())
        }
        _ => Value::Null,
    }
}

fn path_matches(path: &str, suffix: &str) -> bool {
    if suffix == "/chat" {
        path == "/chat" || path.ends_with("/v2/chat")
    } else {
        path.ends_with(suffix)
    }
}

async fn recorded_post(server: &MockServer) -> (String, Value) {
    let requests = server.received_requests().await.unwrap();
    let request = requests
        .iter()
        .find(|request| request.method == "POST")
        .expect("model POST");
    let body = serde_json::from_slice(&request.body).unwrap();
    (request.url.path().to_string(), body)
}

async fn run_request(case: &Value, server: &MockServer) -> Result<(), String> {
    let model = model_for(case, server);
    let instructions = case.get("instructions").and_then(Value::as_str);
    let mut options = ExtractOptions::new();
    if let Some(instructions) = instructions {
        options = options.with_instructions(instructions);
    }
    if let Some(media_type) = case.get("media_type").and_then(Value::as_str) {
        options = options.with_media_type(media_type);
    }
    let source = &case["source"];
    let schema_name = case["schema"].as_str().unwrap();
    match (schema_name, source["kind"].as_str().unwrap()) {
        ("invoice", "text") => {
            extract_with_options::<Invoice>(model, source["text"].as_str().unwrap(), options)
                .await
                .map(|_| ())
                .map_err(|err| err.to_string())
        }
        ("invoice", "bytes") => {
            extract_with_options::<Invoice>(model, source_bytes(source), options)
                .await
                .map(|_| ())
                .map_err(|err| err.to_string())
        }
        ("triage", "text") => {
            extract_with_options::<Triage>(model, source["text"].as_str().unwrap(), options)
                .await
                .map(|_| ())
                .map_err(|err| err.to_string())
        }
        ("triage", "bytes") => extract_with_options::<Triage>(model, source_bytes(source), options)
            .await
            .map(|_| ())
            .map_err(|err| err.to_string()),
        ("extract", "text") => {
            extract_with_options::<Invoice>(model, source["text"].as_str().unwrap(), options)
                .await
                .map(|_| ())
                .map_err(|err| err.to_string())
        }
        ("extract", "bytes") => {
            extract_with_options::<Invoice>(model, source_bytes(source), options)
                .await
                .map(|_| ())
                .map_err(|err| err.to_string())
        }
        other => panic!("unsupported request case {other:?}"),
    }
}

#[tokio::test]
async fn provider_requests_match_shared_fixtures() {
    if skip_without_fixtures() {
        return;
    }
    let cases = load_cases("requests.json").expect("request fixtures");
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let expect = &case["expect"];
        let api = case["api"].as_str().unwrap();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply_for(
                api,
                case.get("output_mode").and_then(Value::as_str),
            )))
            .mount(&server)
            .await;
        let result = run_request(&case, &server).await;
        if expect["status"] == "error" {
            let err = result.expect_err(&format!("{id} should fail"));
            let needle = expect["error_contains"].as_str().unwrap();
            assert!(err.contains(needle), "{id}: {err} did not contain {needle}");
            let posts = server
                .received_requests()
                .await
                .unwrap()
                .into_iter()
                .filter(|request| request.method == "POST")
                .count();
            assert_eq!(posts, 0, "{id} sent a request after an unsupported input");
            continue;
        }
        result.unwrap_or_else(|err| panic!("{id}: {err}"));
        let (path, body) = recorded_post(&server).await;
        assert!(
            path_matches(&path, expect["path_endswith"].as_str().unwrap()),
            "{id}: path {path}"
        );
        assert_eq!(document(&body, api), expect["document"], "{id} document");
        if let Some(expected) = expect.get("instructions") {
            assert_eq!(instructions_of(&body, api), *expected, "{id} instructions");
        }
        if expect.get("has_response_format").and_then(Value::as_bool) == Some(true) {
            assert!(body.get("response_format").is_some(), "{id}");
        }
        if expect.get("has_output_config").and_then(Value::as_bool) == Some(true) {
            assert!(body.get("output_config").is_some(), "{id}");
        }
    }
}
