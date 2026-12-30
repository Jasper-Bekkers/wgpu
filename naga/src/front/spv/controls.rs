//! SPIR-V controls that ordinary Naga IR cannot express. Retain them alongside
//! a sealed module: a writer must not consume the unqualified IR by accident.
use alloc::{boxed::Box, vec::Vec};

use super::{Error, Frontend, LookupHelper as _};
use crate::{Expression, FastHashMap, FastHashSet, Function, Handle};
use spirv::Word;

pub(super) fn supports_non_uniform(cap: spirv::Capability) -> bool {
    use spirv::Capability as C;
    matches!(
        cap,
        C::ShaderNonUniform
            | C::SampledImageArrayNonUniformIndexing
            | C::StorageImageArrayNonUniformIndexing
    )
}

/// Invert the SPIR-V writer's barrier/load/barrier expansion when the global
/// address is uniform by construction. Reuse the load handle to preserve all
/// source-expression identities. Dynamic pointers and atomics stay explicit.
pub(super) fn uniform_load(
    ctx: &mut super::BlockContext<'_>,
    block: &mut crate::Block,
    span: crate::Span,
) -> bool {
    use crate::Statement as S;
    let [.., S::ControlBarrier(flags), S::Emit(range)] = &block[..] else {
        return false;
    };
    let Some((result, last)) = range.first_and_last() else {
        return false;
    };
    if result != last || *flags != crate::Barrier::WORK_GROUP {
        return false;
    }
    let Expression::Load { pointer } = ctx.expressions[result] else {
        return false;
    };
    let Expression::GlobalVariable(handle) = ctx.expressions[pointer] else {
        return false;
    };
    let global = &ctx.module.global_variables[handle];
    if global.space != crate::AddressSpace::WorkGroup
        || !global.memory_decorations.is_empty()
        || !matches!(
            ctx.module.types[global.ty].inner,
            crate::TypeInner::Scalar(_)
        )
    {
        return false;
    }
    ctx.expressions[result] = Expression::WorkGroupUniformLoadResult { ty: global.ty };
    block.cull(block.len() - 2..);
    block.push(S::WorkGroupUniformLoad { pointer, result }, span);
    true
}

#[derive(Default)]
pub(super) struct Pending {
    /// Keep SPIR-V block identity separate from Naga's interned struct type.
    pub blocks: FastHashMap<Word, crate::StorageAccess>,
    pub capabilities: Vec<spirv::Capability>,
    pub preserve_f32: FastHashSet<Word>,
    pub entries: Vec<(Word, usize)>,
    pub targets: FastHashMap<Word, (bool, bool)>,
    pub expressions: Vec<(Word, Word, Handle<Expression>)>,
}

/// One original entry and its generated Naga wrapper.
#[derive(Debug)]
pub struct EntryControl {
    pub function_id: Word,
    pub entry_index: usize,
    pub preserve_f32: bool,
}

/// A result's decorations and position in the final, sorted function arena.
#[derive(Debug)]
pub struct ControlledExpression {
    pub function_id: Word,
    pub result_id: Word,
    pub function: Handle<Function>,
    pub expression: Handle<Expression>,
    pub no_contraction: bool,
    pub non_uniform: bool,
}

/// Validation cannot remove controls. Neither mutable arena access nor the
/// bare module is exposed, so expression remapping requires an explicit pass.
#[derive(Debug)]
pub struct ControlledModule {
    module: crate::Module,
    capabilities: Vec<spirv::Capability>,
    entries: Vec<EntryControl>,
    expressions: Vec<ControlledExpression>,
}

impl ControlledModule {
    /// Full ordered input requirements, including those whose use must be
    /// resolved before a backend can emit non-uniform resource selection.
    pub fn capabilities(&self) -> &[spirv::Capability] {
        &self.capabilities
    }

    pub fn entries(&self) -> impl Iterator<Item = (&EntryControl, &crate::EntryPoint)> {
        self.entries
            .iter()
            .map(|e| (e, &self.module.entry_points[e.entry_index]))
    }

    pub fn expressions(&self) -> impl Iterator<Item = (&ControlledExpression, &Expression)> {
        self.expressions.iter().map(|e| {
            (
                e,
                &self.module.functions[e.function].expressions[e.expression],
            )
        })
    }

    pub fn validate(
        &self,
        validator: &mut crate::valid::Validator,
    ) -> Result<crate::valid::ModuleInfo, Box<crate::WithSpan<crate::valid::ValidationError>>> {
        validator.validate(&self.module)
    }
}

impl<I: Iterator<Item = u32>> Frontend<I> {
    /// Strict import with result decorations and f32 SignedZeroInfNanPreserve
    /// retained. This API never enables permissive capability handling.
    pub fn parse_with_controls(mut self) -> Result<ControlledModule, Error> {
        self.options.strict_capabilities = true;
        self.controls = Some(Pending::default());
        let module = self.parse_inner()?;
        let pending = self.controls.take().ok_or(Error::InvalidHeader)?;
        let mut entries = Vec::with_capacity(pending.entries.len());
        for (function_id, entry_index) in pending.entries {
            entries.push(EntryControl {
                function_id,
                entry_index,
                preserve_f32: pending.preserve_f32.contains(&function_id),
            });
        }

        let mut expressions = Vec::with_capacity(pending.expressions.len());
        let mut seen = FastHashSet::default();
        for (function_id, result_id, expression) in pending.expressions {
            let function = self.lookup_function.lookup(function_id)?.handle;
            let &(no_contraction, non_uniform) = pending.targets.lookup(result_id)?;
            module.functions[function]
                .expressions
                .try_get(expression)
                .map_err(|_| Error::InvalidId(result_id))?;
            seen.insert(result_id);
            expressions.push(ControlledExpression {
                function_id,
                result_id,
                function,
                expression,
                no_contraction,
                non_uniform,
            });
        }
        for &id in pending.targets.keys() {
            if !seen.contains(&id) {
                return Err(Error::InvalidId(id));
            }
        }
        expressions.sort_unstable_by_key(|e| (e.function.index(), e.result_id));
        Ok(ControlledModule {
            module,
            capabilities: pending.capabilities,
            entries,
            expressions,
        })
    }
}

/// A writer result for differential tests. The underlying source obligations
/// remain accessible, including float modes that WGSL cannot express.
#[cfg(feature = "wgsl-out")]
#[derive(Debug)]
pub struct WgslCandidate<'a> {
    pub source: &'a ControlledModule,
    pub text: alloc::string::String,
}

#[cfg(feature = "wgsl-out")]
impl ControlledModule {
    /// Validate against the WGSL writer's capabilities before attempting
    /// output. Code generation alone cannot discharge SPIR-V controls.
    pub fn write_wgsl_candidate(&self) -> Result<WgslCandidate<'_>, crate::back::wgsl::Error> {
        use crate::back::wgsl::{self, WriterFlags};
        use crate::valid::{ValidationFlags, Validator};
        let mut validator = Validator::new(ValidationFlags::all(), wgsl::supported_capabilities());
        let info = self.validate(&mut validator).map_err(|error| {
            wgsl::Error::Custom(alloc::format!("WGSL target validation: {error:?}"))
        })?;
        let text = wgsl::write_string(&self.module, &info, WriterFlags::EXPLICIT_TYPES)?;
        Ok(WgslCandidate { source: self, text })
    }
}
