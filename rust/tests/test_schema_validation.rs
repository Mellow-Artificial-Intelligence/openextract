use openextract::schemas::{ValidationFailure, validate_instance};
use serde_json::{Value, json};

fn failures(schema: Value, instance: Value) -> Vec<ValidationFailure> {
    validate_instance(&schema, &instance).expect_err("instance should fail validation")
}

fn one(schema: Value, instance: Value) -> ValidationFailure {
    let mut errs = failures(schema, instance);
    assert_eq!(errs.len(), 1, "expected one failure, got {errs:?}");
    errs.remove(0)
}

fn assert_failure(schema: Value, instance: Value, path: &str, kind: &str, message: &str) {
    let err = one(schema, instance);
    assert_eq!(err.path, path);
    assert_eq!(err.kind, kind);
    assert_eq!(err.message, message);
}

#[test]
fn validation_error_messages_stay_stable() {
    assert_failure(
        json!({"type":"object","properties":{"vendor":{"type":"string"}},"required":["vendor"]}),
        json!({}),
        "vendor",
        "missing",
        "Field required",
    );
    assert_failure(
        json!({"type":"string"}),
        json!(1),
        "<root>",
        "type_error",
        "Input should be a valid string",
    );
    assert_failure(
        json!({"type":["string","null"]}),
        json!(1),
        "<root>",
        "type_error",
        "Input should match one of: null, string",
    );
    assert_failure(
        json!({"type":"number","minimum":1}),
        json!(0),
        "<root>",
        "greater_than_equal",
        "Input should be greater than or equal to 1",
    );
    assert_failure(
        json!({"type":"number","maximum":10}),
        json!(11),
        "<root>",
        "less_than_equal",
        "Input should be less than or equal to 10",
    );
    assert_failure(
        json!({"type":"number","exclusiveMinimum":1}),
        json!(1),
        "<root>",
        "greater_than",
        "Input should be greater than 1",
    );
    assert_failure(
        json!({"type":"number","exclusiveMaximum":10}),
        json!(10),
        "<root>",
        "less_than",
        "Input should be less than 10",
    );
    assert_failure(
        json!({"type":"number","multipleOf":0.5}),
        json!(0.3),
        "<root>",
        "multiple_of",
        "Input should be a multiple of 0.5",
    );
    assert_failure(
        json!({"type":"string","minLength":2}),
        json!("a"),
        "<root>",
        "string_too_short",
        "String should have at least 2 characters",
    );
    assert_failure(
        json!({"type":"string","maxLength":2}),
        json!("abc"),
        "<root>",
        "string_too_long",
        "String should have at most 2 characters",
    );
    assert_failure(
        json!({"type":"string","pattern":"^a+$"}),
        json!("b"),
        "<root>",
        "string_pattern_mismatch",
        "String should match pattern '^a+$'",
    );
    assert_failure(
        json!({"type":"array","minItems":2}),
        json!([1]),
        "<root>",
        "too_short",
        "List should have at least 2 items",
    );
    assert_failure(
        json!({"type":"array","maxItems":1}),
        json!([1, 2]),
        "<root>",
        "too_long",
        "List should have at most 1 items",
    );
    assert_failure(
        json!({"type":"array","uniqueItems":true}),
        json!([1, 1]),
        "<root>",
        "unique_items",
        "List items must be unique",
    );
    assert_failure(
        json!({"type":"object","minProperties":2}),
        json!({"a":1}),
        "<root>",
        "min_properties",
        "Object should have at least 2 properties",
    );
    assert_failure(
        json!({"type":"object","maxProperties":1}),
        json!({"a":1,"b":2}),
        "<root>",
        "max_properties",
        "Object should have at most 1 properties",
    );
    assert_failure(
        json!({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false}),
        json!({"a":1,"secret":"nope"}),
        "<root>",
        "extra_forbidden",
        "Extra inputs are not permitted (secret)",
    );
    assert_failure(
        json!({"enum":["a","b"]}),
        json!("c"),
        "<root>",
        "enum",
        "Input should be one of the allowed enum values",
    );
    assert_failure(
        json!({"const":"x"}),
        json!("y"),
        "<root>",
        "const",
        "Input does not match the required constant value",
    );
    assert_failure(
        json!({"anyOf":[{"type":"string"},{"type":"integer"}]}),
        json!(true),
        "<root>",
        "union_invalid",
        "Value does not match an allowed union schema",
    );
    assert_failure(
        json!({"oneOf":[{"type":"string"},{"type":"integer"}]}),
        json!(true),
        "<root>",
        "union_invalid",
        "Value does not match an allowed union schema",
    );
    assert_failure(
        json!({"oneOf":[{"type":"number"},{"type":"integer"}]}),
        json!(1),
        "<root>",
        "union_invalid",
        "Value does not match an allowed union schema",
    );
    assert_failure(
        json!({
            "type":"object",
            "properties":{
                "items":{
                    "type":"array",
                    "items":{
                        "type":"object",
                        "properties":{"qty":{"type":"integer","minimum":1}},
                        "required":["qty"]
                    }
                }
            }
        }),
        json!({"items":[{"qty":0}]}),
        "items.0.qty",
        "greater_than_equal",
        "Input should be greater than or equal to 1",
    );
}

#[test]
fn format_and_draft_validation_stay_stable() {
    assert_failure(
        json!({"type":"string","format":"email"}),
        json!("not-an-email"),
        "<root>",
        "format",
        "Input should be a valid email",
    );
    assert_failure(
        json!({"type":"string","format":"date"}),
        json!("2023-02-29"),
        "<root>",
        "format",
        "Input should be a valid date",
    );
    validate_instance(
        &json!({"type":"string","format":"date"}),
        &json!("2024-02-29"),
    )
    .unwrap();
    assert_failure(
        json!({"type":"string","format":"time"}),
        json!("25:00:00"),
        "<root>",
        "format",
        "Input should be a valid time",
    );
    validate_instance(
        &json!({"type":"string","format":"date-time"}),
        &json!("2024-01-01 00:00:00"),
    )
    .unwrap();
    assert_failure(
        json!({"type":"string","format":"idn-hostname"}),
        json!("not a host"),
        "<root>",
        "format",
        "Input should be a valid idn-hostname",
    );
    assert_failure(
        json!({"type":"string","format":"idn-email"}),
        json!("not-an-email"),
        "<root>",
        "format",
        "Input should be a valid idn-email",
    );
    assert_failure(
        json!({"$schema":"http://json-schema.org/draft-07/schema#","type":"string","format":"email"}),
        json!("not-an-email"),
        "<root>",
        "format",
        "Input should be a valid email",
    );
    assert_failure(
        json!({"$schema":"https://json-schema.org/draft/2020-12/schema","prefixItems":[{"type":"string"}]}),
        json!([1]),
        "0",
        "type_error",
        "Input should be a valid string",
    );
    assert_failure(
        json!({"$schema":"https://json-schema.org/draft/2019-09/schema","items":[{"type":"string"}]}),
        json!([1]),
        "0",
        "type_error",
        "Input should be a valid string",
    );
    assert_failure(
        json!({"$schema":"http://json-schema.org/draft-04/schema#","minimum":1,"exclusiveMinimum":true}),
        json!(1),
        "<root>",
        "greater_than",
        "Input should be greater than 1",
    );
    assert_failure(
        json!({
            "$schema":"https://json-schema.org/draft/2020-12/schema",
            "type":"object",
            "properties":{"a":{"type":"integer"}},
            "unevaluatedProperties":false
        }),
        json!({"a":1,"b":2}),
        "<root>",
        "validation_error",
        "Value did not satisfy a schema constraint",
    );
}

#[test]
fn invalid_schema_and_default_draft_stay_stable() {
    assert_failure(
        json!({"type": 1}),
        json!({}),
        "<root>",
        "schema_error",
        "Invalid JSON Schema: 1 is not valid under any of the schemas listed in the 'anyOf' keyword",
    );
    assert_failure(
        json!({"items":[{"type":"string"}]}),
        json!([1]),
        "<root>",
        "schema_error",
        "Invalid JSON Schema: [{\"type\":\"string\"}] is not of types \"boolean\", \"object\"",
    );
}

#[test]
fn validation_messages_omit_raw_invalid_values() {
    let err = one(
        json!({"type":"object","properties":{"token":{"type":"integer"}},"required":["token"]}),
        json!({"token":"private-invalid-value"}),
    );
    assert_eq!(err.path, "token");
    assert_eq!(err.message, "Input should be a valid integer");
    assert!(!err.message.contains("private-invalid-value"));
}
