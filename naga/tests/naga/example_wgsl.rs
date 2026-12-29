#![cfg(feature = "wgsl-in")]

use naga::{front::wgsl, valid::Validator};
use std::{ffi::OsStr, fs, path::Path};

/// Runs through all example shaders and ensures they are valid wgsl.
// While we _can_ run this test under miri, it is extremely slow (>5 minutes),
// and naga isn't the primary target for miri testing, so we disable it.
#[cfg_attr(miri, ignore)]
#[test]
pub fn parse_example_wgsl() {
    let example_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("examples");

    println!("Looking for examples in {}", example_path.display());

    let mut example_paths = Vec::new();
    for example_entry in walkdir::WalkDir::new(example_path) {
        let Ok(dir_entry) = example_entry else {
            continue;
        };

        if !dir_entry.file_type().is_file() {
            continue;
        }

        let path = dir_entry.path();

        if path.extension().map(OsStr::to_string_lossy).as_deref() == Some("wgsl") {
            example_paths.push(path.to_path_buf());
        }
    }

    assert!(!example_paths.is_empty(), "No examples found!");

    println!("Found {} examples", example_paths.len());

    for example_path in example_paths {
        println!("\tParsing {}", example_path.display());

        let shader = fs::read_to_string(&example_path).unwrap();

        let module = wgsl::parse_str(&shader).unwrap();
        //TODO: re-use the validator
        Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[cfg(feature = "wgsl-out")]
#[test]
fn explicit_types_roundtrip_predeclared_results() {
    use naga::back::wgsl::{write_string, WriterFlags};
    use naga::valid::{Capabilities, ValidationFlags};

    for source in [
        include_str!("../in/wgsl/atomicCompareExchange.wgsl"),
        include_str!("../in/wgsl/math-functions.wgsl"),
    ] {
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        let module = wgsl::parse_str(source).unwrap();
        let info = validator.validate(&module).unwrap();
        let output = write_string(&module, &info, WriterFlags::EXPLICIT_TYPES).unwrap();
        assert!(output
            .lines()
            .any(|line| line.trim_start().starts_with("let ") && line.contains(": ")));
        let parsed =
            wgsl::parse_str(&output).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&output)));
        validator.validate(&parsed).unwrap();
    }
}
