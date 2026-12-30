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

#[cfg(feature = "wgsl-out")]
#[test]
fn workgroup_uniform_load_roundtrip() {
    use naga::front::spv::{Frontend, Options};
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    let source = "
        var<workgroup> word: u32;
        @compute @workgroup_size(4) fn test() {
            let count = workgroupUniformLoad(&word);
            if count == 0u { return; }
        }
    ";
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = validator.validate(&module).unwrap();
    let words = naga::back::spv::write_vec(&module, &info, &Default::default(), None).unwrap();

    let import = |input: &[u32]| {
        let controlled = Frontend::new(input.iter().copied(), &Options::default())
            .parse_with_controls()
            .unwrap();
        controlled.write_wgsl_candidate().unwrap().text
    };
    let text = import(&words);
    assert_eq!(text.matches("workgroupUniformLoad(").count(), 1, "{text}");
    validator
        .validate(&naga::front::wgsl::parse_str(&text).unwrap())
        .unwrap();

    // Ordinary import must retain its explicit barriers.
    let plain = Frontend::new(words.iter().copied(), &Options::default())
        .parse()
        .unwrap();
    assert!(plain.functions.iter().all(|(_, function)| {
        function.expressions.iter().all(|(_, expression)| {
            !matches!(
                expression,
                naga::Expression::WorkGroupUniformLoadResult { .. }
            )
        })
    }));

    let barrier = (4 << 16) | spirv::Op::ControlBarrier as u32;
    let load = (4 << 16) | spirv::Op::Load as u32;
    let pos = words
        .windows(12)
        .position(|w| w[0] == barrier && w[4] == load && w[8] == barrier)
        .unwrap();
    // An intervening instruction, missing barrier or explicit memory access
    // invalidates this exact pattern. Preserve the remaining barriers.
    for offset in [0, 8] {
        let mut partial = words.clone();
        partial.drain(pos + offset..pos + offset + 4);
        let text = import(&partial);
        assert!(!text.contains("workgroupUniformLoad("), "{text}");
        assert!(text.contains("workgroupBarrier("), "{text}");
    }
    let mut explicit = words.clone();
    explicit[pos + 4] += 1 << 16;
    explicit.insert(pos + 8, spirv::MemoryAccess::VOLATILE.bits());
    assert!(!import(&explicit).contains("workgroupUniformLoad("));
    let mut interrupted = words.clone();
    interrupted.insert(pos + 4, (1 << 16) | spirv::Op::NoLine as u32);
    assert!(!import(&interrupted).contains("workgroupUniformLoad("));
}
