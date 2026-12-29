# The unconstrained <-> constrained transform for the PPL-neutral engine, both
# directions and the two things built on them: stubs declared here with their
# docstrings, whose methods live in `InferenceAdaptersBijectorsExt`.
# Each accepts either a `FitLogDensity` or the `UnconstrainedLogDensity`
# wrapper `to_logdensity(...; unconstrained = true)` returns.

@doc "

Map an unconstrained vector to the constrained scale and its log-Jacobian.

`to_constrained(prob, z)` returns `(x, logjac)`: the constrained estimated flat
parameters `x` corresponding to the unconstrained vector `z`, and the
log-determinant Jacobian of that (inverse) transform. The transform is built
per row from [`FitLogDensity`](@ref)'s stored `flat_priors` (each estimated
row's `Bijectors.bijector(prior)` — a positive-support prior pushes through an
exp-type link, a simplex-valued prior through a logit/stick-breaking-type
link, and so on). The unconstrained log-density a sampler works with is
`logdensity(prob, x) + logjac`.

An estimated row with no prior of its own (`prior === nothing`, scored through
[`extra_logprior`](@ref)) takes its transform from its `support`.

This has no method until `Bijectors` is loaded; the prior-driven transform
lives in the `InferenceAdaptersBijectorsExt` extension.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref) or
  [`UnconstrainedLogDensity`](@ref).
- `z`: an unconstrained flat vector, one entry per estimated value.

# Examples
```jldoctest
using InferenceAdapters, Distributions, Bijectors
using InferenceAdapters: to_logdensity

struct ConstrainedLeaf
    shape::Float64
    scale::Float64
end

function Distributions.logpdf(d::ConstrainedLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function InferenceAdapters.parameter_rows(d::ConstrainedLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(
        d::ConstrainedLeaf, x::AbstractVector
    )
    return ConstrainedLeaf(x[1], d.scale)
end

leaf = ConstrainedLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]
prob = to_logdensity(leaf, data)
# An unconstrained draw maps to the constrained (positive) shape plus a
# log-Jacobian.
x, logjac = InferenceAdapters.to_constrained(prob, [0.0])
x

# output

1-element Vector{Float64}:
 1.0
```

# See also
- [`to_logdensity`](@ref): assemble `prob`.
- [`logdensity`](@ref): the constrained-scale density this transform feeds.
- [`parameter_rows`](@ref), [`reconstruct_rows`](@ref): the fit protocol this
  reads.
"
function to_constrained(prob, z)
    return _extension_required(
        :to_constrained, "Bijectors",
        "InferenceAdaptersBijectorsExt"
    )
end

@doc "

Map constrained estimated parameters to the unconstrained scale.

`to_unconstrained(prob, x)` is the forward direction of
[`to_constrained`](@ref): the unconstrained vector `z` whose constrained image
is `x`, built per row from [`FitLogDensity`](@ref)'s stored `flat_priors` (each
estimated row's `Bijectors.bijector(prior)`). No log-Jacobian comes back, since
the value of the transform is what a caller wants here — most often a starting
point for an optimiser at the parameter values the template already carries,
rather than an arbitrary zero.

This has no method until `Bijectors` is loaded; the prior-driven transform
lives in the `InferenceAdaptersBijectorsExt` extension.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).
- `x`: a constrained estimated flat vector, one entry per estimated value.

# Examples
```jldoctest
using InferenceAdapters, Distributions, Bijectors
using InferenceAdapters: to_logdensity

struct UnconstrainedLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::UnconstrainedLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = UnconstrainedLeaf(2.0, 1.0)
prob = to_logdensity(leaf, [1.5, 2.0, 3.2])
# The positive shape maps onto the whole real line.
round.(InferenceAdapters.to_unconstrained(prob, [2.0]); digits = 6)

# output

1-element Vector{Float64}:
 0.693147
```

# See also
- [`to_constrained`](@ref): the inverse, plus its log-Jacobian.
- [`from_inference`](@ref): from an optimiser's answer back to an object.
"
function to_unconstrained(prob, x)
    return _extension_required(
        :to_unconstrained, "Bijectors",
        "InferenceAdaptersBijectorsExt"
    )
end

@doc "

The unconstrained start point at the template's own parameter values.

`to_unconstrained(prob)` is [`to_unconstrained`](@ref)`(prob, x)` at the
estimated values the template object already carries, in
[`estimated_rows`](@ref) order.
It is the natural start point for an optimiser: no vector to write by hand, and
every value is one the object was built with.
`prob` is a [`FitLogDensity`](@ref) or the [`UnconstrainedLogDensity`](@ref)
from `to_logdensity(obj, data; unconstrained = true)`.

A template value at an end of its range (a zero rate, a zero or one probability)
has no unconstrained image, and gives an error that names the parameter.

This has no method until `Bijectors` is loaded.

# Examples
```jldoctest
using InferenceAdapters, Distributions, Bijectors
using InferenceAdapters: to_logdensity

struct StartLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::StartLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

prob = to_logdensity(StartLeaf(2.0, 1.0), [1.5, 2.0])
round.(InferenceAdapters.to_unconstrained(prob); digits = 6)

# output

1-element Vector{Float64}:
 0.693147
```
"
function to_unconstrained(prob)
    values = [row.value for row in estimated_rows(template(prob))]
    return to_unconstrained(prob, _flatten(values))
end

@doc "

Read an optimiser's answer back onto the template object.

`from_inference(prob, values)` rebuilds the object that `prob` was assembled
from at `values`, with [`reconstruct_rows`](@ref). `values` is on the scale that
`prob` is scored on, so what an optimiser or sampler of `prob` returns is what
to pass:

- the parameters' own scale for `to_logdensity(obj, data)`;
- the unconstrained scale for `to_logdensity(obj, data; unconstrained = true)`.
  This needs `Bijectors` loaded.

Values at which the log density is `-Inf` are not a fit, so they are an
`ArgumentError` that names the record or the parameter that is impossible.

# Arguments
- `prob`: a [`FitLogDensity`](@ref) or an [`UnconstrainedLogDensity`](@ref).
- `values`: a flat vector with one entry per estimated value, for example an
  optimiser's minimiser.

# Examples
```jldoctest
using InferenceAdapters, Distributions, Bijectors
using InferenceAdapters: from_inference, to_logdensity

struct MinimiserLeaf
    shape::Float64
    scale::Float64
end

function Distributions.logpdf(d::MinimiserLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function InferenceAdapters.parameter_rows(d::MinimiserLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(
        d::MinimiserLeaf, x::AbstractVector
    )
    return MinimiserLeaf(x[1], d.scale)
end

leaf = MinimiserLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]
plain = to_logdensity(leaf, data)
unconstrained = to_logdensity(leaf, data; unconstrained = true)
(from_inference(plain, [1.5]).shape,
    round(from_inference(unconstrained, [log(1.5)]).shape; digits = 6))

# output

(1.5, 1.5)
```

# See also
- [`to_constrained`](@ref), [`reconstruct_rows`](@ref): the two steps it
  composes.
"
function from_inference(prob::FitLogDensity, values::AbstractVector{<:Real})
    length(values) == _dimension(prob) || _throw_logdensity_dimmismatch(
        values, _dimension(prob), template(prob)
    )
    _score(prob, values) == -Inf && _throw_no_density(prob, values)
    return reconstruct_rows(template(prob), values)
end

# An optimiser cannot leave a point with no density, so it returns the values it
# started from. This finds the parameter or the record to blame.
@noinline function _throw_no_density(prob::FitLogDensity, x)
    obj = template(prob)
    reason = _impossible_parameter(prob, x)
    if reason === nothing
        law = reconstruct_rows(obj, x)
        reason = if !_is_law(law)
            "the values do not make a law"
        elseif prob.loglik === _default_loglik
            _impossible_record(law, observations(prob))
        else
            "`loglik` or the extra prior is `-Inf` there"
        end
    end
    throw(
        ArgumentError(
            "the log density is `-Inf` at $x, so these values are not a fit: " *
                reason
        )
    )
end

function _impossible_parameter(prob::FitLogDensity, x)
    rows = estimated_rows(template(prob))
    for (row, prior, slot) in zip(rows, flat_priors(prob), prob.slots)
        value = _read_slot(x, slot, size(prior))
        outside = _out_of_range(view(prob.bounds, slot), value)
        outside || Distributions.logpdf(prior, value) == -Inf || continue
        return "`$(row.name)` cannot be $value under its range and its prior"
    end
    return nothing
end

function _impossible_record(law, data)
    if data isa AbstractVector
        for (i, record) in pairs(data)
            Distributions.logpdf(law, record) == -Inf || continue
            return "record $i, $record, has no density under $law"
        end
    end
    return "the data have no density under $law"
end

function from_inference(
        prob::UnconstrainedLogDensity, values::AbstractVector{<:Real}
    )
    x, _ = to_constrained(prob, values)
    return from_inference(prob.prob, x)
end

@doc "

The joint posterior approximated as a `MvNormal`, on the unconstrained scale.

`to_parameter_distribution(obj, chain; draws = nothing)` fits a
`Distributions.MvNormal` to `chain`'s selected draws (pooled across every
chain it carries, exactly as [`from_inference`](@ref) does) — the
Gaussian approximation to the *joint* posterior, capturing the correlations
between [`estimated_rows`](@ref)`(obj)`'s parameters that a set of marginal
summaries (a `mean` taken one row at a time) discards.

**The returned `MvNormal` lives on the unconstrained scale**, in
[`estimated_rows`](@ref)`(obj)` row order: every draw is mapped through
[`to_unconstrained`](@ref) before its mean and covariance are computed. A row
with positive support (a shape, a scale, ...) has a posterior skewed toward a
boundary the constrained scale cannot cross, and a Gaussian fitted there
directly would put mass on impossible values (e.g. a negative shape). The
unconstrained scale has no such boundary: a `log` link for a positive-support
prior, a `logit` link for a `[0, 1]`-supported one, and so on. Map a draw from
this `MvNormal` back to the constrained scale with [`to_constrained`](@ref).

The intended use is Markov melding: a fitted posterior from an upstream model
becomes a joint prior for a downstream one. Because this `MvNormal` carries
correlation, a downstream model scores it as a joint term through
[`extra_logprior`](@ref), which receives the whole flat vector. The priors of
separate rows are independent and would drop the correlation.

This has no method until `Bijectors` is loaded.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `chain`: the chain (or raw draws) to read from.

# Keyword Arguments
- `draws`: which pooled draws to fit over; see
  [`from_inference`](@ref) for the four accepted forms and the
  chain-major pooling caveat. Needs more selected draws than
  `obj` has estimated parameters, so the fitted covariance is non-singular.
- `nchains`: raw-draws form only (default `1`).
- `prefix`: the name `obj` has in the chain of a larger model; see
  [`from_inference`](@ref).
- `rng`: used when `draws` is an `Integer` (default `Random.default_rng()`).

# Examples
```jldoctest
using InferenceAdapters, Distributions, Bijectors
using InferenceAdapters: to_parameter_distribution
using FlexiChains: FlexiChain, Parameter

struct MeldLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::MeldLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale,
            prior = LogNormal(log(1.0), 0.2), support = (0.0, Inf))]
end

leaf = MeldLeaf(2.0, 1.0)
shape_draws = [2.1, 2.4, 2.0, 2.6]
scale_draws = [0.9, 1.1, 1.0, 1.2]
chain = FlexiChain{Symbol}(4, 1, Dict(
    Parameter(:shape) => reshape(shape_draws, 4, 1),
    Parameter(:scale) => reshape(scale_draws, 4, 1)))
mvn = to_parameter_distribution(leaf, chain)
mvn isa MvNormal

# output

true
```

# See also
- [`to_parameters`](@ref): the exact draws this fits over.
- [`to_unconstrained`](@ref), [`to_constrained`](@ref): the transform this
  scale lives on.
- [`extra_logprior`](@ref): where a downstream model scores this as a joint
  prior.
"
function to_parameter_distribution(obj, chain; kwargs...)
    _check_keywords(
        :to_parameter_distribution, kwargs, (:draws, :nchains, :prefix, :rng)
    )
    return _gaussian(obj, to_parameters(obj, chain; kwargs...))
end
# The parameters fitted by an `MvNormal`, from the Bijectors extension.
function _gaussian(obj, parameters)
    return _extension_required(
        :to_parameter_distribution,
        "Bijectors", "InferenceAdaptersBijectorsExt"
    )
end
