# InferenceAdapters × ModifiedDistributions: the fit protocol
# (`parameter_rows`/`reconstruct_rows`) for a STANDALONE modifier distribution
# (`affine(Gamma(...))`, `thin(...)`, `weight(...)`, `gate(...)`, ...). A
# modifier that is a leaf of a composed tree goes through the codec of
# ComposedDistributions instead.
#
# A modifier delegates to the law it wraps. The wrapped (native) law's rows are
# the modifier's rows, so the native parameters are estimated under their
# default priors exactly as for the bare family, and `reconstruct_rows` rebuilds
# the native law from the flat vector and wraps it again in the same layers. The
# parameters a layer adds itself (a thinning factor) are reported as FIXED
# rows after the native ones: a thinning probability is not identified by the
# observed event times alone, and nothing here attaches a prior to it.
#
# This extension cannot reach Composed's peel-through machinery, because it
# weakdeps ModifiedDistributions alone, so it walks the layers itself with
# ModifiedDistributions' public accessors and rebuilds them with its public
# constructors.
module InferenceAdaptersModifiedDistributionsExt

using Distributions: logpdf, partype
using InferenceAdapters: InferenceAdapters, _kind
using ModifiedDistributions: ModifiedDistributions,
    AbstractModifiedDistribution, Affine, ConditionedOn, Modified,
    PiecewiseEffect, PiecewiseProbability, TimeThinned, Tilted, Transformed,
    Weighted, affine, get_breaks, get_dist, get_effect, get_factor, get_link,
    get_multipliers, get_op, get_prob, get_rate, get_scale, get_shift,
    get_weight, modify, piecewise_effect, series_transform, thin,
    thin_factors, thin_layer_key, weight, _has_batched_method, _has_held
import InferenceAdapters: _flat_length, _is_law, _one_pass,
    estimated_rows, extra_logprior, extra_prior_state, model_priors,
    parameter_rows, reconstruct_rows

# Whether the records are scored in one call: where any layer shares work
# between them, such as an integrated hazard, and on a ReverseDiff tape, which
# then holds one step. Closed forms are quicker one at a time elsewhere.
function _one_pass(d::Union{Affine, Modified, Transformed, Weighted})
    return _shares_work(d) || !isbitstype(partype(d))
end
_shares_work(d) = _has_batched_method(logpdf, d)
function _shares_work(d::Union{Affine, Transformed, Weighted})
    return _has_batched_method(logpdf, d) || _shares_work(get_dist(d))
end

# The innermost non-modifier distribution, peeled with `get_dist`.
function _native(d)
    native = d
    while native isa AbstractModifiedDistribution
        native = get_dist(native)
    end
    return native
end

# Rebuild `d`'s modifier layers, outermost last, around a new native law. The
# `Modified` layer is rebuilt with `effect` when one is given (the fitted effect
# parameters), and with its own effect otherwise.
_rewrap(d, inner, effect) = inner
function _rewrap(d::AbstractModifiedDistribution, inner, effect)
    throw(
        ArgumentError(
            "cannot rebuild a $(_kind(d)) layer around new " *
                "parameters, so a law with one cannot be fitted"
        )
    )
end
_rewrap(d::Affine, inner, effect) = affine(
    _rewrap(get_dist(d), inner, effect);
    scale = get_scale(d), shift = get_shift(d)
)
function _rewrap(d::Weighted, inner, effect)
    return weight(_rewrap(get_dist(d), inner, effect), get_weight(d))
end
function _rewrap(d::Transformed, inner, effect)
    rebuilt = _rewrap(get_dist(d), inner, effect)
    factor = get_factor(d)
    return factor === nothing ? series_transform(rebuilt, get_op(d)) :
        thin(rebuilt, factor)
end
# A numeric `prob` is the probability of the event under the original
# parameters, so it does not hold for the rebuilt law.
function _rewrap(d::ConditionedOn, inner, effect)
    d.prob isa Real && throw(
        ArgumentError(
            "a `conditioned_on` law with a numeric `prob` cannot be fitted, " *
                "because `prob` changes with the parameters; give it as a " *
                "function of the base law"
        )
    )
    return ConditionedOn(
        _rewrap(get_dist(d), inner, effect), d.pred, d.prob, d.max_tries
    )
end
function _rewrap(d::TimeThinned, inner, effect)
    return TimeThinned(_rewrap(get_dist(d), inner, effect), get_prob(d))
end
function _rewrap(d::Tilted, inner, effect)
    return Tilted(_rewrap(get_dist(d), inner, effect), get_rate(d))
end
function _rewrap(d::Modified, inner, effect)
    return modify(
        _rewrap(get_dist(d), inner, effect), something(effect, get_effect(d));
        link = get_link(d)
    )
end

# The hazard effect of the one `Modified` layer, or `nothing`. Two layers with
# effects have no row names that tell them apart, so they are refused.
function _effect_layer(d)
    layers = filter(l -> l isa Modified, _layers(d))
    length(layers) <= 1 || throw(
        ArgumentError(
            "$(_kind(d)) has $(length(layers)) hazard-effect " *
                "layers; fitting effect parameters supports one `Modified` " *
                "layer"
        )
    )
    return isempty(layers) ? nothing : only(layers)
end

_layers(d) = ()
_layers(d::AbstractModifiedDistribution) = (d, _layers(get_dist(d))...)

_fixed(name, value, support) = (
    name = name, value = value, prior = nothing, support = support,
)

# The effect parameters of a layer as rows. A scalar effect is the row `effect`
# and a per-bin vector effect is `effect_1`, `effect_2`, ... (any real number,
# the log hazard multiplier under the log link). A piecewise effect has one row
# `multiplier_m` per segment and fixed `breaks_k` rows, since an ordering
# constraint is not a per-row support. The multipliers of a `gate` are fixed, so
# it has no rows for them. A callable effect carries no parameters. Only the
# estimated rows are read back by `reconstruct_rows`.
_effect_rows(layer::Nothing) = NamedTuple[]
_effect_rows(layer) = _effect_rows(get_effect(layer), layer)
_effect_rows(::Any, layer) = NamedTuple[]
_effect_rows(effect::Real, layer) = [_estimated(:effect, effect, (-Inf, Inf))]
function _effect_rows(effect::AbstractVector{<:Real}, layer)
    return [
        _estimated(Symbol(:effect_, i), v, (-Inf, Inf))
            for (i, v) in enumerate(effect)
    ]
end
function _effect_rows(::PiecewiseEffect, layer)
    breaks = [
        _fixed(Symbol(:breaks_, i), b, (-Inf, Inf))
            for (i, b) in enumerate(get_breaks(layer))
    ]
    _has_held(get_effect(layer)) && return breaks
    multipliers = [
        _estimated(Symbol(:multiplier_, i), m, (0.0, Inf))
            for (i, m) in enumerate(get_multipliers(layer))
    ]
    return vcat(multipliers, breaks)
end

function _estimated(name, value, support)
    row = (name = name, value = value, prior = nothing, support = support)
    return merge(row, (; prior = InferenceAdapters.default_prior(row)))
end

# The effect rebuilt from the effect part of the flat vector `x`, or `nothing`
# to keep the layer's own effect (a callable, or that of a `gate`).
_new_effect(layer::Nothing, x) = nothing
_new_effect(layer, x) = _new_effect(get_effect(layer), layer, x)
_new_effect(::Any, layer, x) = nothing
_new_effect(::Real, layer, x) = only(x)
_new_effect(::AbstractVector{<:Real}, layer, x) = collect(x)
function _new_effect(::PiecewiseEffect, layer, x)
    _has_held(get_effect(layer)) && return nothing
    # The breaks are copied: a constant array stored beside the active
    # multipliers needs runtime activity under Enzyme.
    return piecewise_effect(;
        breaks = copy(get_breaks(layer)), multipliers = collect(x)
    )
end

# The rows the layers add themselves, every one fixed: the thinning factors
# (outermost first, named by `ModifiedDistributions.thin_layer_key`, the keys
# the composed-tree table uses), the breaks and probabilities of a piecewise
# detection probability (`thin_breaks_k`, `thin_prob_k`) and the rate of a tilt.
# A thinning probability is not identified by the observed event times alone,
# so nothing here attaches a prior to it. Two layers of one kind would share
# row names and are refused.
function _extra_rows(d)
    factors = thin_factors(d)
    n = length(factors)
    thinned = [
        (
            name = thin_layer_key(i, n), value = factors[i], prior = nothing,
            support = (0.0, 1.0),
        ) for i in 1:n
    ]
    return vcat(thinned, _schedule_rows(d), _tilt_rows(d))
end

function _one_layer(d, ::Type{T}) where {T}
    layers = filter(l -> l isa T, _layers(d))
    length(layers) <= 1 || throw(
        ArgumentError(
            "$(_kind(d)) has $(length(layers)) `$(nameof(T))` " *
                "layers; their rows would share names"
        )
    )
    return isempty(layers) ? nothing : only(layers)
end

_schedule_rows(d) = _layer_schedule(_one_layer(d, TimeThinned))
_layer_schedule(::Nothing) = NamedTuple[]
_layer_schedule(layer::TimeThinned) = _probability_rows(get_prob(layer))
_probability_rows(::Any) = NamedTuple[]
function _probability_rows(schedule::PiecewiseProbability)
    breaks = [
        _fixed(Symbol(:thin_breaks_, k), b, (-Inf, Inf))
            for (k, b) in enumerate(schedule.breaks)
    ]
    probabilities = [
        _fixed(Symbol(:thin_prob_, k), p, (0.0, 1.0))
            for (k, p) in enumerate(schedule.probabilities)
    ]
    return vcat(breaks, probabilities)
end

function _tilt_rows(d)
    layer = _one_layer(d, Tilted)
    layer === nothing && return NamedTuple[]
    return [_fixed(:rate, get_rate(layer), (-Inf, Inf))]
end

# `parameter_rows`: the native law's rows (estimated under their default
# priors), then the hazard-effect rows, then each layer's own fixed rows.
function parameter_rows(d::AbstractModifiedDistribution)
    return vcat(
        collect(parameter_rows(_native(d))), _effect_rows(_effect_layer(d)),
        _extra_rows(d)
    )
end

# The wrapped law decides which of its own rows are estimated, since a pooled
# parameter has no prior of its own. Its extra prior carries over with its slice
# of the flat vector.
function estimated_rows(d::AbstractModifiedDistribution)
    effects = _effect_rows(_effect_layer(d))
    return vcat(
        collect(estimated_rows(_native(d))),
        filter(row -> row.prior !== nothing, effects)
    )
end

# The numbers of the native law are as known as they are there.
function InferenceAdapters.named_rows(d::AbstractModifiedDistribution)
    own = map(vcat(_effect_rows(_effect_layer(d)), _extra_rows(d))) do row
        row.prior === nothing || return (; row..., default = true)
        (; row..., prior = row.value, fixed = true)
    end
    return vcat(collect(InferenceAdapters.named_rows(_native(d))), own)
end

_is_law(d::AbstractModifiedDistribution) = _is_law(_native(d))

function extra_prior_state(d::AbstractModifiedDistribution)
    return extra_prior_state(_native(d))
end
model_priors(d::AbstractModifiedDistribution) = model_priors(_native(d))

function extra_logprior(
        d::AbstractModifiedDistribution, reconstructed, x::AbstractVector,
        state
    )
    n = length(x) - _effect_count(_effect_layer(d))
    return extra_logprior(
        _native(d), _native(reconstructed), view(x, 1:n), state
    )
end

# The number of estimated effect parameters, counted without building rows so
# that `reconstruct_rows` stays free of name and prior construction.
_effect_count(layer::Nothing) = 0
_effect_count(layer) = _effect_count(get_effect(layer), layer)
_effect_count(::Any, layer) = 0
_effect_count(::Real, layer) = 1
_effect_count(effect::AbstractVector{<:Real}, layer) = length(effect)
function _effect_count(::PiecewiseEffect, layer)
    return _has_held(get_effect(layer)) ? 0 : length(get_multipliers(layer))
end

function _flat_length(d::AbstractModifiedDistribution)
    return _flat_length(_native(d)) + _effect_count(_effect_layer(d))
end

# `reconstruct_rows`: the flat vector spans the native law's estimated rows,
# then the estimated effect rows. The native law and the effect are rebuilt from
# their slices and the layers are put back around them.
function reconstruct_rows(d::AbstractModifiedDistribution, x::AbstractVector)
    native = _native(d)
    layer = _effect_layer(d)
    n = length(x) - _effect_count(layer)
    n >= 0 || throw(
        DimensionMismatch(
            "$(_kind(d)) needs at least " *
                "$(_effect_count(layer)) effect " *
                "parameters, got a flat vector of length $(length(x))"
        )
    )
    effect = _new_effect(layer, view(x, (n + 1):length(x)))
    inner = reconstruct_rows(native, view(x, 1:n))
    return effect === nothing ? _rewrap(d, inner, nothing) :
        _rewrap(d, inner, effect)
end

end # module InferenceAdaptersModifiedDistributionsExt
