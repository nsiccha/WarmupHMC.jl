"""
    ComposedReparametrization(fixed, indexed)

Compose a fixed, invertible model-coordinate map with an adaptive map, an
[`IndexedReparametrization`](@ref) or an [`OrderedReparametrization`](@ref).
The order is `x -> indexed(x) -> fixed(indexed(x))`: pass the composition to
[`ReparametrizedProblem`](@ref) around the ORIGINAL model target. Returned draws
and checkpoint back-transforms are in that target's coordinates.

`fixed` implements the custom `AbstractReparametrization` map/inverse protocol
described by [`WindowSelectionPlan`](@ref), plus `reparam_controls(fixed)`. Those
controls must be a serializable compatibility description of its fixed map
(including its coordinate layout and any fixed parameters). They are compared
with `isequal` before restoring indexed controls. Supply the same model and
callable semantics on resume; executable code is not recorded or compared.
The fixed map may be nonlinear and depend on sampled coordinates; only its
definition is fixed during adaptation. Its snapshot must be independent of
mutable scratch storage (the default is `deepcopy`).

Only `indexed` adapts, using the existing evidence, chain and pair selection,
and whole-frame arbitration rules, and an ordered map's stages their own
selection. No custom selection plan is needed.
`CandidateScoringPlan`'s preparation callback receives `indexed`; its synchronization
callback, and a custom `WindowSelectionPlan`, receive the complete composition.
They must not change the fixed map's definition. Chains retain their existing
window-schedule restriction. A fixed map still applies when `indexed` is empty
or `nonlinear_adapt=false`.

The Jacobian determinants add, the inverse applies in reverse order, and
gradients use successive first-order pullbacks without a dense Jacobian.
`fixed` and `indexed` are retained by the constructor; give independent maps
to independently managed samplers, as for an indexed map alone. They are also
the public inspection fields: `R.fixed` is the fixed map and `R.indexed` the
adaptive component, the live objects the sampler adapts. Read the composition
attached to the problem that was sampled (a sampler that copies its problem
adapts the copies), and do not change either while it runs.
"""
struct ComposedReparametrization{F<:AbstractReparametrization,I<:_AdaptiveMap} <: AbstractReparametrization
    fixed::F
    indexed::I
    function ComposedReparametrization(fixed::F, indexed::I) where {F<:AbstractReparametrization,I<:_AdaptiveMap}
        # Fail at construction, not after a long warm-up first checkpoints.
        applicable(reparam_controls, fixed) || throw(ArgumentError(
            "a composed fixed map must implement WarmupHMC.reparam_controls " *
            "with a serializable description of its fixed coordinate definition"))
        new{F,I}(fixed, indexed)
    end
end

_indexed_map(ir::ComposedReparametrization) = ir.indexed

function with_logabsdet_jacobian!(y::AbstractVector, ir::ComposedReparametrization,
                                  x::AbstractVector)
    z = similar(x)
    first_jac, _ = _with_logabsdet_jacobian_into!(z, ir.indexed, x)
    last_jac, _ = _with_logabsdet_jacobian_into!(y, ir.fixed, z)
    first_jac + last_jac, y
end

struct InverseComposedReparametrization{R} <: AbstractReparametrization
    forward::R
end
InverseFunctions.inverse(ir::ComposedReparametrization) = InverseComposedReparametrization(ir)
InverseFunctions.inverse(ir::InverseComposedReparametrization) = ir.forward
function with_logabsdet_jacobian!(x::AbstractVector, ir::InverseComposedReparametrization,
                                  y::AbstractVector)
    z = similar(y)
    first_jac, _ = _inverse_with_logabsdet_jacobian!(z, ir.forward.fixed, y)
    last_jac, _ = _inverse_with_logabsdet_jacobian!(x, ir.forward.indexed, z)
    first_jac + last_jac, x
end

function _reparam_gradient(backend, ir::ComposedReparametrization, x, y, g_y)
    _, z = ir.indexed(x)
    g_z = _reparam_gradient(backend, ir.fixed, z, y, g_y)
    _reparam_gradient(backend, ir.indexed, x, z, g_z)
end

_composed_layout(ir::IndexedReparametrization) =
    (; pairs=first.(ir.pairs), chains=[copy(chain.states) for chain in ir.chains])
_composed_layout(ir::OrderedReparametrization) = _ordered_layout(ir)
reparam_controls(ir::ComposedReparametrization) =
    (; composed=true, fixed=deepcopy(reparam_controls(ir.fixed)),
       layout=_composed_layout(ir.indexed), indexed=reparam_controls(ir.indexed))

function restore_reparam_controls!(ir::ComposedReparametrization, controls)
    controls isa NamedTuple && keys(controls) == (:composed, :fixed, :layout, :indexed) &&
        controls.composed === true || throw(ArgumentError(
        "these controls were not recorded for a ComposedReparametrization"))
    isequal(controls.fixed, reparam_controls(ir.fixed)) || throw(ArgumentError(
        "the fixed map's compatibility description differs from the checkpoint"))
    isequal(controls.layout, _composed_layout(ir.indexed)) || throw(ArgumentError(
        "the composed indexed map's pair or chain coordinates differ from the checkpoint"))
    _check_composed_controls(ir.indexed, controls.indexed)
    # Validate in an independent copy: a late chain/pair mismatch cannot leave
    # earlier controls partly restored in the caller's live map.
    trial = snapshot_reparametrization(ir.indexed)
    restore_reparam_controls!(trial, controls.indexed)
    _restore_reparametrization!(ir.indexed, trial)
    ir
end

function _check_composed_controls(ir::IndexedReparametrization, controls)
    pairs = controls isa NamedTuple ? controls.pairs : controls
    isequal(first.(pairs), first.(ir.pairs)) || throw(ArgumentError(
        "the recorded pair controls do not match the composed indexed layout"))
end
# An ordered map's restore compares its own recorded layout.
_check_composed_controls(::OrderedReparametrization, controls) = nothing

snapshot_reparametrization(ir::ComposedReparametrization) =
    ComposedReparametrization(snapshot_reparametrization(ir.fixed),
                              snapshot_reparametrization(ir.indexed))
_scale_centering_reparametrizer(ir::ComposedReparametrization) =
    ComposedReparametrization(snapshot_reparametrization(ir.fixed),
                              _scale_centering_reparametrizer(ir.indexed))
_endpoints_at(ir::ComposedReparametrization, x, coordinates) =
    _endpoints_at(ir.indexed, x, coordinates)
_synchronize_stage_plans!(ir::ComposedReparametrization) = (_synchronize_stage_plans!(ir.indexed); ir)

# The fixed map cancels in inverse(old) ∘ new. Retain the optimized indexed
# pullback, including the chain adjoint, rather than differentiating F⁻¹ ∘ F.
# Full model-coordinate round-trip validation still follows transport.
function _transport_gradient_method(backend, new_ir::ComposedReparametrization,
                                     old_ir::ComposedReparametrization, x, g_old)
    isequal(reparam_controls(new_ir.fixed), reparam_controls(old_ir.fixed)) ||
        throw(ArgumentError("a composed map's fixed definition changed during adaptation"))
    _transport_gradient_method(backend, new_ir.indexed, old_ir.indexed, x, g_old)
end
