use openextract::schemas::{
    anthropic_json, empty_object_schema, ensure_schema_object, openai_strict, resolve_ref,
    schema_for_type, validate_instance,
};
use openextract::{Error, Source, fields_to_schema};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
struct Amount {
    total: f64,
}

fn kinds(schema: &Value, instance: &Value) -> Vec<String> {
    validate_instance(schema, instance)
        .unwrap_err()
        .into_iter()
        .map(|failure| failure.kind)
        .collect()
}

#[test]
fn test_schema_helpers_refs_and_object_guards() {
    let generated = schema_for_type::<Amount>().unwrap();
    assert!(generated.get("$schema").is_none());
    assert_eq!(generated["properties"]["total"]["type"], "number");

    assert_eq!(
        empty_object_schema(),
        json!({"type": "object", "properties": {}})
    );
    assert!(ensure_schema_object(&json!({"type": "object"})).is_ok());
    assert!(matches!(
        ensure_schema_object(&json!(["not", "an", "object"])),
        Err(Error::InvalidConfig(_))
    ));

    let root = json!({
        "$defs": {
            "Item/Name": {"type": "string"},
            "tilde~key": {"type": "integer"}
        }
    });
    assert_eq!(
        resolve_ref(&root, "#/$defs/Item~1Name").unwrap()["type"],
        "string"
    );
    assert_eq!(
        resolve_ref(&root, "#/$defs/tilde~0key").unwrap()["type"],
        "integer"
    );
    assert!(
        resolve_ref(&root, "https://example.com/schema")
            .unwrap_err()
            .to_string()
            .contains("External JSON Schema reference")
    );
    assert!(
        resolve_ref(&root, "#/$defs/missing")
            .unwrap_err()
            .to_string()
            .contains("Unresolvable JSON Schema reference")
    );

    // Non-object schema nodes are left unchanged by the adapters.
    assert_eq!(openai_strict(&json!(true)).unwrap(), json!(true));
    assert_eq!(anthropic_json(&json!(true)).unwrap(), json!(true));
}

#[test]
fn test_validate_instance_reports_sanitized_constraint_kinds() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 2, "maxLength": 4, "pattern": "^[a-z]+$"},
            "count": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 11,
                "multipleOf": 1
            },
            "tags": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "uniqueItems": true,
                "items": {"type": "string"}
            },
            "kind": {"enum": ["invoice", "receipt"]},
            "flag": {"const": true},
            "due": {"type": "string", "format": "date"},
            "at": {"type": "string", "format": "time"},
            "when": {"type": "string", "format": "date-time"},
            "choice": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
        },
        "required": ["name"],
        "additionalProperties": false,
        "minProperties": 1,
        "maxProperties": 12
    });

    validate_instance(
        &schema,
        &json!({
            "name": "acme",
            "count": 3,
            "tags": ["a", "b"],
            "kind": "invoice",
            "flag": true,
            "due": "2024-02-29",
            "at": "23:59:60Z",
            "when": "2024-02-29T12:30:00+00:00",
            "choice": "ok"
        }),
    )
    .unwrap();

    assert!(kinds(&schema, &json!({})).contains(&"missing".to_string()));
    assert!(kinds(&schema, &json!({"name": 1})).contains(&"type_error".to_string()));
    assert!(kinds(&schema, &json!({"name": "a"})).contains(&"string_too_short".to_string()));
    assert!(kinds(&schema, &json!({"name": "abcdef"})).contains(&"string_too_long".to_string()));
    assert!(
        kinds(&schema, &json!({"name": "ACME"})).contains(&"string_pattern_mismatch".to_string())
    );
    assert!(
        kinds(&schema, &json!({"name": "ok", "count": 0}))
            .contains(&"greater_than_equal".to_string())
            || kinds(&schema, &json!({"name": "ok", "count": 0}))
                .contains(&"greater_than".to_string())
    );
    assert!(
        kinds(&schema, &json!({"name": "ok", "count": 12}))
            .contains(&"less_than_equal".to_string())
            || kinds(&schema, &json!({"name": "ok", "count": 12}))
                .contains(&"less_than".to_string())
    );
    assert!(kinds(&schema, &json!({"name": "ok", "tags": []})).contains(&"too_short".to_string()));
    assert!(
        kinds(&schema, &json!({"name": "ok", "tags": ["a", "b", "c"]}))
            .contains(&"too_long".to_string())
    );
    assert!(
        kinds(&schema, &json!({"name": "ok", "tags": ["a", "a"]}))
            .contains(&"unique_items".to_string())
    );
    assert!(kinds(&schema, &json!({"name": "ok", "kind": "memo"})).contains(&"enum".to_string()));
    assert!(kinds(&schema, &json!({"name": "ok", "flag": false})).contains(&"const".to_string()));
    assert!(
        kinds(&schema, &json!({"name": "ok", "due": "2023-02-29"})).contains(&"format".to_string())
    );
    assert!(
        kinds(&schema, &json!({"name": "ok", "at": "25:00:00"})).contains(&"format".to_string())
    );
    assert!(
        kinds(
            &schema,
            &json!({"name": "ok", "when": "2024-13-01T00:00:00"})
        )
        .contains(&"format".to_string())
    );
    assert!(
        kinds(&schema, &json!({"name": "ok", "choice": true}))
            .contains(&"union_invalid".to_string())
    );
    assert!(
        kinds(&schema, &json!({"name": "ok", "extra": 1})).contains(&"extra_forbidden".to_string())
    );

    let failures = validate_instance(&json!({"type": "not-a-type"}), &json!(1)).unwrap_err();
    assert_eq!(failures[0].kind, "schema_error");
    assert_eq!(failures[0].path, "<root>");

    // Nested paths, including JSON Pointer escapes, stay readable and omit raw values.
    let nested = json!({
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"a/b": {"type": "string"}},
                    "required": ["a/b"]
                }
            }
        }
    });
    let nested_fail = validate_instance(&nested, &json!({"items": [{}]})).unwrap_err();
    assert_eq!(nested_fail[0].path, "items.0.a/b");
    assert!(!nested_fail[0].message.contains("secret"));
}

#[test]
fn test_iso_date_time_and_datetime_reject_impossible_values() {
    let date = json!({"type": "string", "format": "date"});
    let time = json!({"type": "string", "format": "time"});
    let datetime = json!({"type": "string", "format": "date-time"});

    for valid in ["2024-02-29", "2000-02-29", "2023-01-31", "2023-04-30"] {
        validate_instance(&date, &json!(valid)).unwrap();
    }
    for invalid in [
        "2023-02-29",
        "1900-02-29",
        "2024-02-30",
        "2024-00-10",
        "2024-13-01",
        "2024-01-00",
        "2024-01-32",
        "24-01-01",
        "2024/01/01",
        "2024-01-01T00:00:00",
    ] {
        assert!(
            validate_instance(&date, &json!(invalid)).is_err(),
            "{invalid}"
        );
    }

    for valid in [
        "00:00:00",
        "23:59:60",
        "12:30:00.123",
        "12:30:00Z",
        "12:30:00z",
        "12:30:00+00:00",
        "12:30:00-05:30",
    ] {
        validate_instance(&time, &json!(valid)).unwrap();
    }
    for invalid in [
        "12:30",
        "24:00:00",
        "12:60:00",
        "12:30:61",
        "12:30:00.",
        "12:30:00+0000",
        "12:30:00+24:00",
        "12:30:00+00:60",
        "aa:bb:cc",
    ] {
        assert!(
            validate_instance(&time, &json!(invalid)).is_err(),
            "{invalid}"
        );
    }

    for valid in [
        "2024-02-29T12:30:00",
        "2024-02-29t12:30:00Z",
        "2024-02-29 12:30:00+00:00",
    ] {
        validate_instance(&datetime, &json!(valid)).unwrap();
    }
    for invalid in ["2024-02-29", "2024-02-29X12:30:00", "2023-02-29T12:30:00"] {
        assert!(
            validate_instance(&datetime, &json!(invalid)).is_err(),
            "{invalid}"
        );
    }
}

#[test]
fn test_field_shorthand_aliases_and_invalid_specs() {
    let schema = fields_to_schema(&[
        " vendor ".to_string(),
        "amount:float".to_string(),
        "count:int".to_string(),
        "note:text?".to_string(),
        "paid:boolean".to_string(),
        "when:datetime".to_string(),
        "start:time".to_string(),
        "contact:email".to_string(),
        "homepage:url".to_string(),
        "id:uuid".to_string(),
        "tags:list<string>".to_string(),
        "scores:array[number]".to_string(),
        "kinds:enum(invoice|receipt|contract)".to_string(),
        "empty_desc:string=".to_string(),
    ])
    .unwrap();

    assert_eq!(schema["properties"]["vendor"], json!({"type": "string"}));
    assert_eq!(schema["properties"]["amount"], json!({"type": "number"}));
    assert_eq!(schema["properties"]["count"], json!({"type": "integer"}));
    assert_eq!(
        schema["properties"]["note"],
        json!({"anyOf": [{"type": "string"}, {"type": "null"}]})
    );
    assert_eq!(schema["properties"]["paid"], json!({"type": "boolean"}));
    assert_eq!(
        schema["properties"]["when"],
        json!({"type": "string", "format": "date-time"})
    );
    assert_eq!(
        schema["properties"]["tags"],
        json!({"type": "array", "items": {"type": "string"}})
    );
    assert_eq!(
        schema["properties"]["kinds"]["enum"],
        json!(["invoice", "receipt", "contract"])
    );
    assert!(
        schema["properties"]["empty_desc"]
            .get("description")
            .is_none()
    );

    let cases = [
        (vec![], "at least one --field"),
        (vec!["   ".to_string()], "Empty --field"),
        (
            vec!["total:number".to_string(), "total:string".to_string()],
            "Duplicate --field",
        ),
        (vec![":string".to_string()], "Invalid field name"),
        (vec!["bad name:string".to_string()], "Invalid field name"),
        (vec!["total:".to_string()], "Missing field type"),
        (vec!["kind:enum()".to_string()], "Empty enum"),
        (vec!["kind:enum(|)".to_string()], "Empty enum"),
    ];
    for (specs, needle) in cases {
        let err = fields_to_schema(&specs).unwrap_err().to_string();
        assert!(err.contains(needle), "{specs:?} -> {err}");
    }
}

#[test]
fn test_http_strings_become_urls_and_other_sources_convert() {
    assert_eq!(
        Source::from("https://example.com/invoice.pdf"),
        Source::Url("https://example.com/invoice.pdf".to_string())
    );
    assert_eq!(
        Source::from(String::from("http://example.com/invoice.pdf")),
        Source::Url("http://example.com/invoice.pdf".to_string())
    );
    assert_eq!(
        Source::from(std::path::PathBuf::from("invoice.pdf")),
        Source::Path("invoice.pdf".into())
    );
    assert_eq!(
        Source::from(std::path::Path::new("invoice.pdf")),
        Source::Path("invoice.pdf".into())
    );
    assert_eq!(Source::from(vec![1_u8, 2, 3]), Source::Bytes(vec![1, 2, 3]));
    assert_eq!(
        Source::from([1_u8, 2, 3].as_slice()),
        Source::Bytes(vec![1, 2, 3])
    );
}
