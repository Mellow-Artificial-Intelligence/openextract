//! Extract the bundled fictional invoice, or a file path / URL of your own.
//!
//! From the `rust/` directory, after setting OPENAI_API_KEY:
//!     cargo run --example basic
//!     cargo run --example basic ../examples/fixtures/invoice.txt
//!     cargo run --example basic https://example.com/invoice.pdf

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use openextract::{Source, extract};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
struct LineItem {
    /// What the line charges for.
    description: String,
    /// Amount for this line in the invoice currency.
    amount: f64,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
struct Invoice {
    /// Seller, not buyer.
    vendor: String,
    /// Final amount due, including tax.
    total: f64,
    /// Due date as YYYY-MM-DD, or null if the invoice does not state one.
    due_date: Option<String>,
    /// The billed line items.
    line_items: Vec<LineItem>,
}

#[tokio::main]
async fn main() -> ExitCode {
    if env::var_os("OPENAI_API_KEY").is_none() {
        eprintln!("Set OPENAI_API_KEY before running this example.");
        return ExitCode::FAILURE;
    }

    let source = match env::args().nth(1) {
        Some(arg) if arg.starts_with("http://") || arg.starts_with("https://") => Source::Url(arg),
        Some(arg) => Source::Path(PathBuf::from(arg)),
        None => Source::Path(default_fixture()),
    };

    let invoice: Invoice = match extract("openai:gpt-6.1-sol", source, None).await {
        Ok(invoice) => invoice,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    match serde_json::to_string_pretty(&invoice) {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

fn default_fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/fixtures/invoice.txt")
}
