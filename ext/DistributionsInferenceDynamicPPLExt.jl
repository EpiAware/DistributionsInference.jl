module DistributionsInferenceDynamicPPLExt

# DistributionsInference x DynamicPPL: `distribution_to_turing(obj, data)`
# builds a DynamicPPL model over a fittable object's estimated rows, wrapping
# the `distribution_to_logdensity` codec (docstring in `src/turing.jl`). Each
# row's dotted `name` becomes the `VarName` `<prefix>.<name>`, sampled from
# its own prior. The model is all this builds: a caller samples it with
# `Turing`'s own `sample`, and the `VarName`-keyed chain that returns is read
# by `inference_to_distribution`
# (`DistributionsInferenceDynamicPPLReadbackExt`).
#
# `_row_varname` is the naming contract shared with the `VarName`-keyed
# readback in `DistributionsInferenceDynamicPPLReadbackExt` (the
# two-extension split); it is declared as a stub in `src/turing.jl` so that
# extension reaches it by dispatch rather than through a sibling extension's
# module.

using DistributionsInference: DistributionsInference, FitLogDensity,
    distribution_to_logdensity, _validate_sampled_rows,
    reconstruct_rows, extra_logprior,
    _check_generic_fields, template, observations,
    flat_priors, _check_keywords
import DistributionsInference: distribution_to_turing, _row_varname
using DynamicPPL: DynamicPPL, @model, VarName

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

# Uses the shared `_validate_sampled_rows` guard from `src/engine.jl`.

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
# the total equals `logdensity(prob, θ)`. `θ` takes the element type of its
# first draw, which every draw shares (they all come from the one parameter
# vector), so the model infers a concrete type and AD values flow through
# `reconstruct_rows` unchanged.
@model function _fit_turing_model(prob::FitLogDensity, vns)
    fp = flat_priors(prob)
    n = length(fp)
    first_param, __varinfo__ = _assume_or_observe!!(
        __model__.context, fp[1], vns[1], __varinfo__
    )
    θ = Vector{typeof(first_param)}(undef, n)
    θ[1] = first_param
    for i in 2:n
        param, __varinfo__ = _assume_or_observe!!(
            __model__.context, fp[i], vns[i], __varinfo__
        )
        θ[i] = param
    end
    obj_template = template(prob)
    _check_generic_fields(typeof(obj_template), prob.concrete_fields, θ)
    obj = reconstruct_rows(obj_template, θ)
    DynamicPPL.@addlogprob! extra_logprior(
        obj_template, obj, θ, prob.extra_state
    )
    DynamicPPL.@addlogprob! prob.loglik(obj, observations(prob))
    return obj
end

function distribution_to_turing(
        obj, data;
        prefix::Symbol = :d, loglik = DistributionsInference._default_loglik,
        kwargs...
    )
    _check_keywords(:distribution_to_turing, kwargs, (:prefix, :loglik))
    rows = _validate_sampled_rows(:distribution_to_turing, obj)
    prob = distribution_to_logdensity(obj, data; loglik = loglik)
    vns = [_row_varname(prefix, row.name) for row in rows]
    return _fit_turing_model(prob, vns)
end

end # module DistributionsInferenceDynamicPPLExt
