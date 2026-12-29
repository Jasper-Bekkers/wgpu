fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[test]
fn atomic_compare_exchange_roundtrip_to_spirv() {
    let source = include_str!("../in/wgsl/atomicCompareExchange.wgsl");
    let module = naga::front::wgsl::parse_str(source).unwrap();

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator.validate(&module).unwrap();

    let pipeline_options = naga::back::spv::PipelineOptions {
        entry_point: "test_atomic_compare_exchange_u32".to_string(),
        shader_stage: naga::ShaderStage::Compute,
    };
    let options = naga::back::spv::Options::default();
    let spv_words =
        naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline_options)).unwrap();

    let spv_bytes = words_to_bytes(&spv_words);
    let parsed = naga::front::spv::parse_u8_slice(
        &spv_bytes,
        &naga::front::spv::Options {
            adjust_coordinate_space: true,
            strict_capabilities: false,
            block_ctx_dump_prefix: None,
        },
    )
    .unwrap();

    let parsed_info = validator.validate(&parsed).unwrap();

    // The SPIR-V backend emits strong OpAtomicCompareExchange. A weak
    // implementation can report failure with old == expected. Only that
    // outcome must retry. Check the completion predicate in the imported IR.
    use naga::{BinaryOperator, Expression};
    assert!(parsed.functions.iter().any(|(_, fun)| {
        let expressions = &fun.expressions;
        expressions.iter().any(|(_, expr)| {
            let Expression::Binary {
                op: BinaryOperator::LogicalOr,
                left,
                right,
            } = *expr else {
                return false;
            };
            let Expression::AccessIndex { base, index: 1 } = expressions[left] else {
                return false;
            };
            let Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: observed,
                ..
            } = expressions[right] else {
                return false;
            };
            matches!(expressions[base], Expression::AtomicResult { comparison: true, .. })
                && matches!(expressions[observed], Expression::AccessIndex { base: old, index: 0 } if old == base)
        })
    }));

    naga::back::spv::write_vec(&parsed, &parsed_info, &options, Some(&pipeline_options)).unwrap();
}
