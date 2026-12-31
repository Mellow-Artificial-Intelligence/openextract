mod common;

use assert_cmd::Command;
use predicates::prelude::*;
use serde_json::{Value, json};
use tempfile::tempdir;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use common::{mount_json, output};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_openextract"))
}

fn completion_stdout(shell: &str) -> String {
    let assert = bin()
        .args(["--completions", shell])
        .env_remove("OPENAI_API_KEY")
        .env_remove("OPENEXTRACT_MODEL")
        .assert()
        .success()
        .stderr(predicate::str::is_empty());
    String::from_utf8(assert.get_output().stdout.clone()).unwrap()
}

fn assert_completion_script(shell: &str, markers: &[&str]) {
    let script = completion_stdout(shell);
    assert!(
        !script.trim().is_empty(),
        "{shell} completion script should not be empty"
    );
    assert!(
        serde_json::from_str::<Value>(&script).is_err(),
        "{shell} completions are a shell script, not JSON"
    );
    for marker in markers {
        assert!(
            script.contains(marker),
            "{shell} completions should contain {marker:?}"
        );
    }
}

#[test]
fn test_shell_completions_generated_from_cli_definition() {
    assert_completion_script(
        "bash",
        &[
            "openextract",
            "--model",
            "--field",
            "--schema",
            "--list-providers",
            "--completions",
        ],
    );
    assert_completion_script(
        "zsh",
        &[
            "#compdef openextract",
            "--model",
            "--field",
            "--schema",
            "--list-providers",
            "--completions",
        ],
    );
    assert_completion_script(
        "fish",
        &[
            "complete -c openextract",
            "model",
            "field",
            "schema",
            "list-providers",
            "completions",
        ],
    );
    assert_completion_script(
        "powershell",
        &[
            "Register-ArgumentCompleter",
            "openextract",
            "model",
            "field",
            "schema",
            "list-providers",
            "completions",
        ],
    );
    assert_completion_script("elvish", &["openextract", "model", "field"]);
}

#[cfg(unix)]
#[test]
fn test_bash_completions_parse_as_bash() {
    let script = completion_stdout("bash");
    let dir = tempdir().unwrap();
    let path = dir.path().join("openextract.bash");
    std::fs::write(&path, script).unwrap();
    let status = std::process::Command::new("bash")
        .args(["-n", path.to_str().unwrap()])
        .status()
        .expect("bash is required to syntax-check generated completions");
    assert!(
        status.success(),
        "generated bash completions failed bash -n"
    );
}

#[test]
fn test_shell_completions_reject_unknown_shell_and_appear_in_help() {
    bin()
        .args(["--completions", "tcsh"])
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("invalid value"))
        .stderr(predicate::str::contains("tcsh"));

    bin()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--completions"))
        .stdout(predicate::str::contains("bash"))
        .stdout(predicate::str::contains("zsh"))
        .stdout(predicate::str::contains("fish"))
        .stdout(predicate::str::contains("powershell"));
}

#[test]
fn test_list_providers_outputs_valid_json() {
    let assert = bin()
        .arg("--list-providers")
        .env("OPENAI_API_KEY", "dummy-key")
        .assert()
        .success();

    let stdout = String::from_utf8(assert.get_output().stdout.clone()).unwrap();
    assert!(!stdout.contains("dummy-key"));
    let list: Vec<Value> = serde_json::from_str(&stdout).unwrap();
    let openai = list.iter().find(|p| p["prefix"] == "openai").unwrap();
    assert_eq!(openai["api"], "responses");
    assert_eq!(openai["key_env_set"], true);
}

#[test]
fn test_field_shorthand_print_schema() {
    let assert = bin()
        .args([
            "--print-schema",
            "-f",
            "vendor:string=Seller, not buyer.",
            "-f",
            "total:number",
            "-f",
            "currency:string?",
            "-f",
            "due_date:date?",
            "-f",
            "tags:string[]",
            "-f",
            "kind:enum(invoice,receipt,contract)",
            "-f",
            "is_paid:bool",
        ])
        .assert()
        .success();

    let schema: Value = serde_json::from_slice(&assert.get_output().stdout).unwrap();
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(
        schema["properties"]["vendor"],
        json!({"type": "string", "description": "Seller, not buyer."})
    );
    assert_eq!(
        schema["properties"]["currency"],
        json!({"anyOf": [{"type": "string"}, {"type": "null"}]})
    );
    assert_eq!(
        schema["properties"]["due_date"],
        json!({"anyOf": [{"type": "string", "format": "date"}, {"type": "null"}]})
    );
    assert_eq!(
        schema["properties"]["tags"],
        json!({"type": "array", "items": {"type": "string"}})
    );
    assert_eq!(
        schema["properties"]["kind"],
        json!({"type": "string", "enum": ["invoice", "receipt", "contract"]})
    );
    assert_eq!(schema["properties"]["is_paid"], json!({"type": "boolean"}));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cli_end_to_end_file_stdin_url_and_text() {
    let server = MockServer::start().await;
    let extracted = json!({"vendor": "Acme Paper Co.", "total": 120.0, "currency": "USD"});
    mount_json(&server, 200, output("responses", Some(extracted.clone()))).await;

    // 1. Local PDF fixture shared with the Python suite. The published crate
    // does not contain that tree, so a packaged `cargo test` uses a tiny PDF.
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let shared = repo_root.join("tests/fixtures/invoices/invoice.pdf");
    let scratch = tempdir().unwrap();
    let pdf_fixture = if shared.is_file() {
        shared
    } else if repo_root.join("pyproject.toml").is_file() {
        panic!("shared invoice fixture missing");
    } else {
        let path = scratch.path().join("invoice.pdf");
        std::fs::write(&path, b"%PDF-1.1\n").unwrap();
        path
    };

    let out = bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--base-url",
            &server.uri(),
            "--api-key",
            "test-key",
            "-f",
            "vendor:string",
            "-f",
            "total:number",
            "-f",
            "currency:string?",
            "--compact",
            pdf_fixture.to_str().unwrap(),
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let text = String::from_utf8(out).unwrap();
    assert_eq!(
        text.lines().count(),
        1,
        "compact output is single-line JSON"
    );
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), extracted);

    // 2. Stdin piped bytes + --schema file + -o output file
    let dir = tempdir().unwrap();
    let schema_file = dir.path().join("schema.json");
    std::fs::write(
        &schema_file,
        serde_json::to_string(&json!({
            "type": "object",
            "properties": {
                "vendor": {"type": "string"},
                "total": {"type": "number"},
                "currency": {"type": ["string", "null"]}
            },
            "required": ["vendor", "total", "currency"]
        }))
        .unwrap(),
    )
    .unwrap();
    let out_file = dir.path().join("result.json");

    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--base-url",
            &server.uri(),
            "--api-key",
            "test-key",
            "--schema",
            &format!("@{}", schema_file.display()),
            "-o",
            out_file.to_str().unwrap(),
        ])
        .write_stdin("Seller: Acme Paper Co.\nTotal due: 120.00 USD\n")
        .assert()
        .success()
        .stdout(predicate::str::is_empty());

    let written: Value =
        serde_json::from_str(&std::fs::read_to_string(&out_file).unwrap()).unwrap();
    assert_eq!(written, extracted);

    // 3. --text never reads a matching file name on disk
    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--base-url",
            &server.uri(),
            "--api-key",
            "test-key",
            "-f",
            "vendor:string",
            "-f",
            "total:number",
            "-f",
            "currency:string?",
            "--text",
            "Cargo.toml",
        ])
        .assert()
        .success();
    let reqs = server.received_requests().await.unwrap();
    let last_body: Value = serde_json::from_slice(&reqs.last().unwrap().body).unwrap();
    assert_eq!(
        last_body["input"][0]["content"][1],
        json!({"type": "input_text", "text": "Cargo.toml"})
    );

    // 4. URL source fetched without model credentials
    let doc_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/doc.txt"))
        .respond_with(ResponseTemplate::new(200).set_body_string("Remote invoice"))
        .mount(&doc_server)
        .await;

    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--base-url",
            &server.uri(),
            "--api-key",
            "secret-model-key",
            "-f",
            "vendor:string",
            "-f",
            "total:number",
            "-f",
            "currency:string?",
            &format!("{}/doc.txt", doc_server.uri()),
        ])
        .assert()
        .success();
    let doc_reqs = doc_server.received_requests().await.unwrap();
    assert!(doc_reqs[0].headers.get("authorization").is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cli_exit_codes_and_clean_stderr() {
    // Exit 2: invalid field spec
    bin()
        .args(["--print-schema", "-f", "bad:unknown_type"])
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("Unsupported field type"));

    // Exit 3: missing API key
    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "-f",
            "total:number",
            "--text",
            "42",
        ])
        .env_remove("OPENAI_API_KEY")
        .assert()
        .code(3)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("OPENAI_API_KEY"));

    // Exit 4: HTTP 401 provider error without secret leak
    let server = MockServer::start().await;
    mount_json(
        &server,
        401,
        json!({"error": {"code": "authentication_error", "message": "Invalid key super-secret-key"}}),
    )
    .await;
    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--base-url",
            &server.uri(),
            "--api-key",
            "super-secret-key",
            "--max-retries",
            "0",
            "-f",
            "total:number",
            "--text",
            "42",
        ])
        .assert()
        .code(4)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("HTTP 401"))
        .stderr(predicate::str::contains("Next step:"))
        .stderr(predicate::str::contains("super-secret-key").not());

    // Exit 5: Schema validation failure
    let server = MockServer::start().await;
    mount_json(
        &server,
        200,
        output("responses", Some(json!({"total": "not-a-number"}))),
    )
    .await;
    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--base-url",
            &server.uri(),
            "--api-key",
            "test-key",
            "--validation-retries",
            "0",
            "-f",
            "total:number",
            "--text",
            "42",
        ])
        .assert()
        .code(5)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("- total:"))
        .stderr(predicate::str::contains("not-a-number").not());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cli_decisions_openrouter_metadata_and_advanced_flags() {
    // OpenAI Decisions via --field enum & bool
    let server = MockServer::start().await;
    mount_json(
        &server,
        200,
        json!({
            "answers": [
                {"type": "choice", "name": "doc_type", "choice": "receipt"},
                {"type": "predicate", "name": "is_paid", "probability": 0.9}
            ]
        }),
    )
    .await;
    let out = bin()
        .args([
            "-m",
            "openai-decisions:gpt-6-luna",
            "--base-url",
            &server.uri(),
            "--api-key",
            "test-key",
            "-f",
            "doc_type:enum(invoice,receipt,contract)=Document kind",
            "-f",
            "is_paid:bool=Paid in full?",
            "--text",
            "Paid receipt",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let val: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(val, json!({"doc_type": "receipt", "is_paid": true}));

    // OpenRouter Extractions with --include-metadata, --settings, and --header
    let server = MockServer::start().await;
    mount_json(
        &server,
        200,
        json!({
            "truncated": false,
            "usage": {"cost": 0.001},
            "answers": {"vendor": {"value": "Acme", "span": [0, 4]}}
        }),
    )
    .await;
    let out = bin()
        .args([
            "-m",
            "openrouter:cloudflare/clairic",
            "--base-url",
            &server.uri(),
            "--api-key",
            "test-key",
            "-H",
            "X-Trace: trace-1",
            "--settings",
            r#"{"reference_date":"2026-11-25"}"#,
            "--include-metadata",
            "-f",
            "vendor:string",
            "--text",
            "Acme invoice",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let val: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(val["data"], json!({"vendor": "Acme"}));
    assert_eq!(val["answers"]["vendor"]["span"], json!([0, 4]));
    assert_eq!(val["metadata"]["truncated"], false);
    let reqs = server.received_requests().await.unwrap();
    assert_eq!(reqs[0].headers.get("x-trace").unwrap(), "trace-1");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cli_rejects_empty_sources_without_calling_the_model() {
    let server = MockServer::start().await;
    mount_json(&server, 200, output("responses", None)).await;
    let dir = tempdir().unwrap();
    let empty_file = dir.path().join("empty.txt");
    std::fs::write(&empty_file, b"").unwrap();

    let common = [
        "-m",
        "openai:gpt-6.1-sol",
        "--base-url",
        &server.uri(),
        "--api-key",
        "test-key",
        "-f",
        "total:number",
    ];

    bin()
        .args(common)
        .arg(empty_file.to_str().unwrap())
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("The source is empty"));

    bin()
        .args(common)
        .args(["--text", ""])
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("The source is empty"));

    bin()
        .args(common)
        .args(["--text", "  \n"])
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("The source is empty"));

    bin()
        .args(common)
        .write_stdin("")
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("The source is empty"));

    bin()
        .args(common)
        .write_stdin("  \n")
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("The source is empty"));

    assert!(server.received_requests().await.unwrap().is_empty());
}

fn schema_json() -> String {
    serde_json::to_string(&json!({
        "type": "object",
        "properties": {
            "vendor": {"type": "string"},
            "total": {"type": "number"}
        },
        "required": ["vendor", "total"]
    }))
    .unwrap()
}

#[test]
fn test_cli_output_rejects_source_and_schema_aliases() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("invoice.txt");
    std::fs::write(&source, "SOURCE DOCUMENT\n").unwrap();
    let schema = dir.path().join("schema.json");
    std::fs::write(&schema, schema_json()).unwrap();

    bin()
        .args([
            "--print-schema",
            "-f",
            "total:number",
            "--output",
            source.to_str().unwrap(),
            source.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("input document"));
    assert_eq!(
        std::fs::read_to_string(&source).unwrap(),
        "SOURCE DOCUMENT\n"
    );

    let nested = dir.path().join("nested");
    std::fs::create_dir(&nested).unwrap();
    let source_alias = nested.join("..").join("invoice.txt");
    bin()
        .current_dir(dir.path())
        .args([
            "--print-schema",
            "-f",
            "total:number",
            "--output",
            source_alias.to_str().unwrap(),
            "invoice.txt",
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("input document"));
    assert_eq!(
        std::fs::read_to_string(&source).unwrap(),
        "SOURCE DOCUMENT\n"
    );

    bin()
        .args([
            "--print-schema",
            "--schema",
            schema.to_str().unwrap(),
            "--output",
            schema.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("schema file"));
    assert_eq!(std::fs::read_to_string(&schema).unwrap(), schema_json());

    bin()
        .current_dir(dir.path())
        .args([
            "--print-schema",
            "--schema",
            "@schema.json",
            "--output",
            "./schema.json",
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("schema file"));
    assert_eq!(std::fs::read_to_string(&schema).unwrap(), schema_json());
}

#[cfg(unix)]
#[test]
fn test_cli_output_rejects_symlink_and_hard_link_to_source() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("invoice.txt");
    std::fs::write(&source, "SOURCE DOCUMENT\n").unwrap();

    let symlink = dir.path().join("out-symlink.json");
    std::os::unix::fs::symlink(&source, &symlink).unwrap();
    bin()
        .args([
            "--print-schema",
            "-f",
            "total:number",
            "--output",
            symlink.to_str().unwrap(),
            source.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("input document"));
    assert_eq!(
        std::fs::read_to_string(&source).unwrap(),
        "SOURCE DOCUMENT\n"
    );

    let hard = dir.path().join("out-hard.json");
    std::fs::hard_link(&source, &hard).unwrap();
    bin()
        .args([
            "--print-schema",
            "-f",
            "total:number",
            "--output",
            hard.to_str().unwrap(),
            source.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("input document"));
    assert_eq!(
        std::fs::read_to_string(&source).unwrap(),
        "SOURCE DOCUMENT\n"
    );
}

#[cfg(windows)]
#[test]
fn test_cli_output_rejects_hard_link_to_source() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("invoice.txt");
    std::fs::write(&source, "SOURCE DOCUMENT\n").unwrap();
    let hard = dir.path().join("out-hard.json");
    std::fs::hard_link(&source, &hard).unwrap();
    bin()
        .args([
            "--print-schema",
            "-f",
            "total:number",
            "--output",
            hard.to_str().unwrap(),
            source.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("input document"));
    assert_eq!(
        std::fs::read_to_string(&source).unwrap(),
        "SOURCE DOCUMENT\n"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cli_output_write_is_atomic_and_preserves_permissions() {
    let server = MockServer::start().await;
    let extracted = json!({"vendor": "Acme Paper Co.", "total": 120.0});
    mount_json(&server, 200, output("responses", Some(extracted.clone()))).await;

    let dir = tempdir().unwrap();
    let source = dir.path().join("invoice.txt");
    std::fs::write(&source, "Seller: Acme Paper Co.\nTotal due: 120.00 USD\n").unwrap();
    let out_file = dir.path().join("result.json");
    std::fs::write(&out_file, "{\"old\":true}\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&out_file, std::fs::Permissions::from_mode(0o640)).unwrap();
    }

    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--base-url",
            &server.uri(),
            "--api-key",
            "test-key",
            "-f",
            "vendor:string",
            "-f",
            "total:number",
            "--output",
            out_file.to_str().unwrap(),
            source.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::is_empty());

    let written: Value =
        serde_json::from_str(&std::fs::read_to_string(&out_file).unwrap()).unwrap();
    assert_eq!(written, extracted);
    assert_eq!(
        std::fs::read_to_string(&source).unwrap(),
        "Seller: Acme Paper Co.\nTotal due: 120.00 USD\n"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&out_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o640);
    }

    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(".openextract-output-")
        })
        .collect();
    assert!(
        leftovers.is_empty(),
        "temporary output files were left behind"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cli_output_collision_skips_model_call() {
    let server = MockServer::start().await;
    mount_json(
        &server,
        200,
        output("responses", Some(json!({"total": 1.0}))),
    )
    .await;

    let dir = tempdir().unwrap();
    let source = dir.path().join("invoice.txt");
    std::fs::write(&source, "Total due: 1.00 USD\n").unwrap();

    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--base-url",
            &server.uri(),
            "--api-key",
            "test-key",
            "-f",
            "total:number",
            "--output",
            source.to_str().unwrap(),
            source.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("input document"));

    assert_eq!(
        std::fs::read_to_string(&source).unwrap(),
        "Total due: 1.00 USD\n"
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[cfg(unix)]
#[test]
fn test_cli_failed_output_write_preserves_existing_file() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempdir().unwrap();
    let out_file = dir.path().join("result.json");
    std::fs::write(&out_file, "PREVIOUS RESULT\n").unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o555)).unwrap();

    let assert = bin()
        .args([
            "--print-schema",
            "-f",
            "total:number",
            "--output",
            out_file.to_str().unwrap(),
        ])
        .assert()
        .code(3);
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    assert.stderr(predicate::str::is_empty().not());
    assert_eq!(
        std::fs::read_to_string(&out_file).unwrap(),
        "PREVIOUS RESULT\n"
    );
}

#[test]
fn test_cli_rejects_invalid_schema_model_headers_and_settings() {
    bin()
        .args(["-f", "total:number", "--text", "42"])
        .assert()
        .code(2)
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("Missing --model"));

    bin()
        .args(["-m", "openai:gpt-6.1-sol", "--text", "42"])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("Provide a schema"));

    bin()
        .args(["--print-schema", "--schema", "{not json"])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("Invalid JSON in --schema"));

    let dir = tempdir().unwrap();
    let schema_file = dir.path().join("array-schema.json");
    std::fs::write(&schema_file, "[1, 2]").unwrap();
    bin()
        .args(["--print-schema", "--schema", schema_file.to_str().unwrap()])
        .assert()
        .code(2)
        .stderr(predicate::str::contains(
            "--schema must be a JSON Schema object",
        ));

    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "-H",
            "NoColon",
            "-f",
            "total:number",
            "--text",
            "42",
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("Invalid --header"));

    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "-H",
            ": value",
            "-f",
            "total:number",
            "--text",
            "42",
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("Empty header name"));

    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--settings",
            "[]",
            "-f",
            "total:number",
            "--text",
            "42",
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("--settings must be a JSON object"));

    bin()
        .args([
            "-m",
            "openai:gpt-6.1-sol",
            "--settings",
            "{bad",
            "-f",
            "total:number",
            "--text",
            "42",
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("Invalid JSON in --settings"));

    bin()
        .args(["--print-schema", "-f", "total:number", "-f", "total:string"])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("Duplicate --field"));
}
