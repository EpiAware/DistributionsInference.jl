module DistributionsInferenceDynamicPPLExt

# DistributionsInference x DynamicPPL: `to_turing(obj, data)` builds a
# DynamicPPL model over the estimated rows, wrapping `to_logdensity` (docstring
# in `src/turing.jl`). Each row's dotted `name` becomes the `VarName`
# `<prefix>.<name>`, sampled from its own prior. The model is all this builds: a
# caller samples it with `Turing`'s own `sample`, and `from_inference` and
# `to_parameters` read the `VarName`-keyed chain that returns.

using DistributionsInference: DistributionsInference, FitLogDensity,
    to_logdensity, estimated_rows, _require_estimated, _checked_score_law,
    flat_priors, _check_keywords, _dimension, _write_slot!
import DistributionsInference: from_inference, to_parameters, to_turing
using Distributions: Gamma, mean
using DynamicPPL: DynamicPPL, @model, VarName
using FlexiChains: FlexiChains
using PrecompileTools: @compile_workload, @setup_workload

# There is no public constructor for a runtime dotted optic, so the two
# primitives `@varname` lowers to are reached through `AbstractPPL` itself:
# `Property{sym}(child)` for a `.sym` access and `Iden()` for the leaf.
const _AbstractPPL = parentmodule(VarName)
const _Property = _AbstractPPL.Property
const _Iden = _AbstractPPL.Iden

# Build a row's `VarName`, e.g. prefix `:d` and `Symbol("onset.shape")` give
# `"d.onset.shape"`. The optic is folded outermost-property-first (`reverse`)
# so the earliest segment renders nearest the prefix.
function _row_varname(prefix::Symbol, name::Symbol)
    segs = Tuple(Symbol(s) for s in split(string(name), "."))
    optic = foldl((acc, s) -> _Property{s}(acc), reverse(segs); init = _Iden())
    return VarName{prefix}(optic)
end

# Dispatch one runtime-named prior site directly through DynamicPPL's
# tilde pipeline, mirroring `DynamicPPL.compiler.jl`. Handling
# `contextual_isfixed` and `contextual_isassumption` preserves `DynamicPPL.fix`
# and `DynamicPPL.condition` semantics alongside ordinary sampling.
function _assume_or_observe!!(context, dist, vn, vi)
    if DynamicPPL.contextual_isfixed(context, vn)
        val = DynamicPPL.getfixed_nested(
            context, DynamicPPL.prefix(context, vn)
        )
        return val, vi
    elseif DynamicPPL.contextual_isassumption(context, vn)
        return DynamicPPL.tilde_assume!!(
            context, DynamicPPL.check_tilde_rhs(dist), vn,
            DynamicPPL.NoTemplate(), vi
        )
    else
        supplied = DynamicPPL.getconditioned_nested(
            context, DynamicPPL.prefix(context, vn)
        )
        return DynamicPPL.tilde_observe!!(
            context, DynamicPPL.check_tilde_rhs(dist), supplied, vn,
            DynamicPPL.NoTemplate(), vi
        )
    end
end

# Priors go through DynamicPPL's tilde pipeline at the readback `VarName` and
# everything else through `@addlogprob!`, so there is no double counting and
# the total equals `logdensity(prob, θ)`. AD values flow through
# `reconstruct_rows` unchanged.
# Store one row's draw in `θ`, widening the vector when the draw does not fit
# its element type. The draws share one type unless a parameter is fixed or
# conditioned on (a plain float among values that carry the AD number type), so
# the widening is rare and, when every draw has the same type, both branches
# return the same vector type and the model infers a concrete type.
function _store(θ::Vector{T}, slot, param) where {T}
    eltype(param) <: T && return _write_slot!(θ, slot, param)
    widened = Vector{promote_type(T, eltype(param))}(undef, length(θ))
    copyto!(widened, 1, θ, 1, first(slot) - 1)
    return _write_slot!(widened, slot, param)
end

# Draw the rows after the first into `θ`. Each has a prior and a name of its own
# type, so the steps are written out: a loop over vectors of them infers `Any`,
# and the log density of the whole model with it.
@generated function _draw_rows(
        context, priors::Tuple, vns::Tuple, slots::Tuple, θ, vi
    )
    steps = map(2:fieldcount(priors)) do i
        quote
            param, vi = _assume_or_observe!!(context, priors[$i], vns[$i], vi)
            θ = _store(θ, slots[$i], param)
        end
    end
    return quote
        $(steps...)
        return θ, vi
    end
end

# The body of the model, as a call of its own so that the model function is
# small enough to be inlined. A call to that copies the model, with the data
# beside the parameters, which Enzyme reverse refuses without runtime activity.
@noinline function _draw_and_score(context, vi, prob, priors, vns, slots)
    first_param, vi = _assume_or_observe!!(
        context, first(priors), first(vns), vi
    )
    θ = Vector{eltype(first_param)}(undef, _dimension(prob))
    θ = _write_slot!(θ, first(slots), first_param)
    θ, vi = _draw_rows(context, priors, vns, slots, θ, vi)
    law, score = _checked_score_law(
        prob.obj, prob.scored_data, prob.loglik, prob.bounds, prob.extra_state,
        prob.concrete_fields, θ
    )
    return law, score, vi
end

@model function _fit_turing_model(prob::FitLogDensity, priors, vns, slots)
    law, score, __varinfo__ = _draw_and_score(
        __model__.context, __varinfo__, prob, priors, vns, slots
    )
    DynamicPPL.@addlogprob! score
    return law
end

function to_turing(
        obj, data;
        prefix::Symbol = :d, loglik = DistributionsInference._default_loglik,
        kwargs...
    )
    _check_keywords(:to_turing, kwargs, (:prefix, :loglik))
    _require_estimated(:to_turing, obj)
    prob = to_logdensity(obj, data; loglik = loglik)
    vns = map(row -> _row_varname(prefix, row.name), estimated_rows(obj))
    return _fit_turing_model(
        prob, Tuple(flat_priors(prob)), Tuple(vns), Tuple(prob.slots)
    )
end

# --- Reading a chain back ----------------------------------------------------

# Rename a `VarName`-keyed chain's parameters onto the estimated rows' dotted
# `Symbol` names, the keying the `Symbol`-chain readback expects.
function _to_symbol_chain(
        obj, chain::FlexiChains.FlexiChain{<:VarName},
        prefix::Symbol
    )
    lookup = Dict(
        _row_varname(prefix, row.name) => row.name
            for row in estimated_rows(obj)
    )
    if isempty(FlexiChains.parameters(chain))
        # `FlexiChains.map_parameters` infers `Union{}` as the key type on a
        # chain with zero parameters, and a `FlexiChain{Union{}}` stack
        # overflows on its own reconstruction, so build the empty chain here.
        # The guard is on the chain, not on `obj`'s rows: an `obj` with
        # estimated rows against an empty chain is a mismatch and must still
        # reach the readback's `has_parameter` check.
        return FlexiChains.FlexiChain{Symbol}(
            FlexiChains.niters(chain), FlexiChains.nchains(chain),
            Dict{FlexiChains.ParameterOrExtra{<:Symbol}, Matrix}()
        )
    end
    return FlexiChains.map_parameters(chain) do vn
        haskey(lookup, vn) || throw(
            ArgumentError(
                "chain parameter $vn is not one of $(nameof(typeof(obj)))'s " *
                    "estimated rows at prefix $(repr(prefix))"
            )
        )
        lookup[vn]
    end
end

# `prefix` must match the one `to_turing` was called with; every
# other keyword forwards to the `Symbol`-keyed method.
function from_inference(
        obj, chain::FlexiChains.FlexiChain{<:VarName}, reduction = nothing;
        prefix::Symbol = :d, kwargs...
    )
    symbol_chain = _to_symbol_chain(obj, chain, prefix)
    return from_inference(obj, symbol_chain, reduction; kwargs...)
end

function to_parameters(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        prefix::Symbol = :d, kwargs...
    )
    symbol_chain = _to_symbol_chain(obj, chain, prefix)
    return to_parameters(obj, symbol_chain; kwargs...)
end

# The model of a `Gamma` fit, its first score, and reading its chain back. Left
# out of coverage: it runs at precompile time only.
# COV_EXCL_START
@setup_workload begin
    template = Gamma(2.0, 1.0)
    chain = FlexiChains.FlexiChain{VarName}(
        2, 1, Dict(
            FlexiChains.Parameter(_row_varname(:d, name)) => [2.0; 2.1;;]
                for name in (:alpha, :theta)
        )
    )
    @compile_workload begin
        model = to_turing(template, [1.5, 2.0, 3.2])
        DynamicPPL.logjoint(model, DynamicPPL.VarInfo(model))
        from_inference(template, chain, mean)
    end
end
# COV_EXCL_STOP

end # module DistributionsInferenceDynamicPPLExt
