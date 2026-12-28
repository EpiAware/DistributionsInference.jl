module DistributionsInferenceDynamicPPLExt

# DistributionsInference x DynamicPPL: `to_turing(obj, data)` builds a
# DynamicPPL model over the estimated rows, wrapping `to_logdensity` (docstring
# in `src/turing.jl`). Each row's dotted `name` becomes the `VarName`
# `<prefix>.<name>`, sampled from its own prior. The model is all this builds: a
# caller samples it with `Turing`'s own `sample`, and `from_inference` and
# `to_parameters` read the `VarName`-keyed chain that returns.

using DistributionsInference: DistributionsInference, FitLogDensity,
    to_logdensity, estimated_rows, _require_estimated, _checked_score_law,
    flat_priors, _check_keywords, _dimension, _write_slot!, _part_chain,
    _part_problem, _template_values, _NearValue, _start_values
import DistributionsInference: from_inference, to_parameters, to_turing
using Distributions: Distribution, Gamma, mean
using DynamicPPL: DynamicPPL, @model, VarName
using FlexiChains: FlexiChains
using PrecompileTools: @compile_workload, @setup_workload
using Random: AbstractRNG

# There is no public constructor for a runtime dotted optic, so the two
# primitives `@varname` lowers to are reached through `AbstractPPL` itself:
# `Property{sym}(child)` for a `.sym` access and `Iden()` for the leaf.
const _AbstractPPL = parentmodule(VarName)
const _Property = _AbstractPPL.Property
const _Iden = _AbstractPPL.Iden

# A row's `VarName`, as `d.onset.shape` for `Symbol("d.onset.shape")`.
function _row_varname(name::Symbol)
    outer, inner... = Symbol.(split(string(name), "."))
    optic = foldr((s, child) -> _Property{s}(child), inner; init = _Iden())
    return VarName{outer}(optic)
end

# Dispatch one runtime-named prior site directly through DynamicPPL's
# tilde pipeline, mirroring `DynamicPPL.compiler.jl`. Handling
# `contextual_isfixed` and `contextual_isassumption` preserves `DynamicPPL.fix`
# and `DynamicPPL.condition` semantics alongside ordinary sampling.
function _assume_or_observe!!(context, dist, start, vn, vi)
    # The context knows a parameter by its name in the whole model.
    whole = DynamicPPL.prefix(context, vn)
    if DynamicPPL.contextual_isfixed(context, whole)
        return DynamicPPL.getfixed_nested(context, whole), vi
    elseif DynamicPPL.contextual_isassumption(context, whole)
        return DynamicPPL.tilde_assume!!(
            _starting(context, start), DynamicPPL.check_tilde_rhs(dist), vn,
            DynamicPPL.NoTemplate(), vi
        )
    else
        supplied = DynamicPPL.getconditioned_nested(context, whole)
        return DynamicPPL.tilde_observe!!(
            context, DynamicPPL.check_tilde_rhs(dist), supplied, vn,
            DynamicPPL.NoTemplate(), vi
        )
    end
end

# A row with no prior starts near the value in the object where the model would
# draw from the prior.
struct _FromValue{S, V} <: DynamicPPL.AbstractInitStrategy
    strategy::S
    value::V
end
function DynamicPPL.init(
        rng::AbstractRNG, vn::VarName, dist::Distribution, s::_FromValue
    )
    return DynamicPPL.init(rng, vn, _NearValue(dist, s.value), s.strategy)
end

_starting(context, ::Nothing) = context
function _starting(context, value)
    leaf = DynamicPPL.leafcontext(context)
    leaf isa DynamicPPL.InitContext && _starts_near(leaf.strategy) ||
        return context
    strategy = _FromValue(leaf.strategy, value)
    return DynamicPPL.setleafcontext(
        context,
        DynamicPPL.InitContext(leaf.rng, strategy, leaf.transform_strategy)
    )
end
_starts_near(strategy) = false
_starts_near(::DynamicPPL.InitFromPrior) = true
_starts_near(s::DynamicPPL.InitFromParams) = _starts_near(s.fallback)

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
        context, priors::Tuple, starts::Tuple, vns::Tuple, slots::Tuple, θ, vi
    )
    steps = map(2:fieldcount(priors)) do i
        quote
            param, vi = _assume_or_observe!!(
                context, priors[$i], starts[$i], vns[$i], vi
            )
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
@noinline function _draw_and_score(
        context, vi, prob, priors, starts, vns, slots, values
    )
    first_param, vi = _assume_or_observe!!(
        context, first(priors), first(starts), first(vns), vi
    )
    θ = Vector{eltype(first_param)}(undef, _dimension(prob))
    θ = _write_slot!(θ, first(slots), first_param)
    θ, vi = _draw_rows(context, priors, starts, vns, slots, θ, vi)
    law, score = _checked_score_law(
        prob.obj, prob.scored_data, prob.loglik, prob.bounds, prob.extra_state,
        prob.concrete_fields, θ, values
    )
    return law, score, vi
end

@model function _fit_turing_model(
        prob::FitLogDensity, priors, starts, vns, slots, values
    )
    law, score, __varinfo__ = _draw_and_score(
        __model__.context, __varinfo__, prob, priors, starts, vns, slots, values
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
    return _turing_model(prob, name -> _row_varname(Symbol(prefix, ".", name)))
end

# With no data the model is a part of a larger one.
function to_turing(obj; kwargs...)
    _check_keywords(:to_turing, kwargs, ())
    _require_estimated(:to_turing, obj)
    return _turing_model(_part_problem(obj), _row_varname)
end

function _turing_model(prob, varname)
    vns = map(row -> varname(row.name), estimated_rows(prob.obj))
    return _fit_turing_model(
        prob, Tuple(flat_priors(prob)), _start_values(prob.obj), Tuple(vns),
        Tuple(prob.slots),
        _template_values(prob.obj)
    )
end

# --- Reading a chain back ----------------------------------------------------

function from_inference(
        obj, chain::FlexiChains.FlexiChain{<:VarName}, reduction = nothing;
        prefix = nothing, kwargs...
    )
    symbol_chain = _part_chain(obj, chain, prefix)
    return from_inference(obj, symbol_chain, reduction; kwargs...)
end

function to_parameters(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        prefix = nothing, kwargs...
    )
    symbol_chain = _part_chain(obj, chain, prefix)
    return to_parameters(obj, symbol_chain; kwargs...)
end

# The model of a `Gamma` fit, its first score, and reading its chain back. Left
# out of coverage: it runs at precompile time only.
# COV_EXCL_START
@setup_workload begin
    template = Gamma(2.0, 1.0)
    chain = FlexiChains.FlexiChain{VarName}(
        2, 1, Dict(
            FlexiChains.Parameter(_row_varname(name)) => [2.0; 2.1;;]
                for name in (Symbol("d.alpha"), Symbol("d.theta"))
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
