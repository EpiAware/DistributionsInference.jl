# The PPL-neutral log-density engine: assembles a `FitLogDensity` from any
# fit-protocol object (`protocol.jl`) and data, and evaluates its
# (unnormalised) log-posterior over the estimated flat parameter vector.
# Ported from ComposedDistributions.

function _default_loglik(obj, data)
    return sum(record -> Distributions.logpdf(obj, record), data)
end

# The batch a `FitLogDensity` actually scores `loglik` against, prepared once
# at construction rather than re-derived on every `logdensity` call.
# Generic no-op: an extension overrides this for its own object/record shape
# where a per-evaluation conversion would otherwise sit in the gradient loop
# (e.g. `ComposedDistributions`' `NamedTuple`-record batches). Only the
# *default* `loglik` gets a prepared batch: a caller-supplied `loglik` may
# read `data` in ways a converted form would silently break, so it always
# sees the untouched `data` it was handed at construction.
_prepare_scored_data(obj, data, loglik) = data
function _prepare_scored_data(obj, data, ::typeof(_default_loglik))
    return _prepare_default_loglik_data(obj, data)
end
_prepare_default_loglik_data(obj, data) = data

@doc "

A PPL-neutral log-density over a fit-protocol object's estimated parameters.

`FitLogDensity` carries everything needed to evaluate the (unnormalised)
log-posterior of a fittable object over its estimated flat parameter vector,
with no PPL dependency: the template `obj`, the observed `data`, a `loglik`
reducer scoring `data` against the object reconstructed at a draw, and the
estimated rows' priors flattened once at construction. Build it with
[`distribution_to_logdensity`](@ref); evaluate it on a flat vector with
[`logdensity`](@ref). It also implements the `LogDensityProblems` interface
directly, so it is sampleable by any LogDensityProblems consumer.

# Fields
- `obj`: the template fittable object (the structure [`reconstruct_rows`](@ref)
  rebuilds).
- `data`: the observed records scored by `loglik`.
- `loglik`: a reducer `(obj, data) -> Real` (default sums `logpdf(obj,
  record)`).
- `scored_data`: the batch `loglik` is actually called against, prepared once
  from `data` at construction (`_prepare_scored_data`). Equal to `data`
  unless `loglik` is the default reducer and an extension has registered a
  cheaper per-evaluation form for `obj`'s and `data`'s shape (e.g.
  `ComposedDistributions` converting a `NamedTuple`-record batch to its
  `Missing`-admitting vector form once, rather than on every evaluation).
- `flat_priors`: the estimated rows' priors, in [`parameter_rows`](@ref) order,
  collected once at construction. An entry is `nothing` for an estimated row
  scored instead through [`extra_logprior`](@ref) (an object-dependent prior;
  see [`parameter_rows`](@ref)), which then contributes no per-row term. A tree
  mixing several prior families makes this vector abstractly typed.
- `grouped_priors`: the same priors grouped by concrete type, each group with
  the flat positions it scores, so [`logdensity`](@ref) sums them without a
  dynamic dispatch per row.
- `extra_state`: [`extra_prior_state`](@ref)`(obj)`, collected once at
  construction and threaded into every [`extra_logprior`](@ref) call.
- `concrete_fields`: `_concrete_field_candidates(obj)`, the concrete-field-
  under-AD guard's structural state, collected once at construction and empty
  for a properly generic object.

# See also
- [`distribution_to_logdensity`](@ref): the assembler.
- [`logdensity`](@ref): evaluate on a flat vector.
"
struct FitLogDensity{D, T, L, SD, FP, GP, ES, CF}
    obj::D
    data::T
    loglik::L
    scored_data::SD
    flat_priors::FP
    grouped_priors::GP
    extra_state::ES
    concrete_fields::CF
end

# The priors of one concrete type, with the flat positions they score. A fit
# mixing prior families has an abstractly typed `flat_priors`, whose per-row
# terms infer `Any`; scoring group by group keeps every term concretely typed
# whatever the element types (a tracer in a prior's hyperparameters included),
# and the number of groups is the number of distinct prior types, not the
# number of rows.
struct PriorGroup{P}
    idx::Vector{Int}
    priors::Vector{P}
end

function _group_priors(priors::AbstractVector)
    types = unique(typeof.(priors))
    return Tuple(
        PriorGroup(
            findall(p -> typeof(p) === T, priors),
            T[p for p in priors if typeof(p) === T],
        ) for T in types
    )
end

function FitLogDensity(obj, data, loglik)
    rows = estimated_rows(obj)
    flat_priors = [row.prior for row in rows]
    extra_state = extra_prior_state(obj)
    concrete_fields = _concrete_field_candidates(typeof(obj), rows)
    scored_data = _prepare_scored_data(obj, data, loglik)
    return FitLogDensity(
        obj, data, loglik, scored_data, flat_priors,
        _group_priors(flat_priors), extra_state, concrete_fields
    )
end

@doc "

The template fittable object a [`FitLogDensity`](@ref) was assembled from.

`template(prob)` is the accessor onto `prob`'s `obj` field: the structure
[`reconstruct_rows`](@ref) rebuilds. An engine author reaches it through this
function rather than `prob.obj` directly, so a struct-field rename in a
future release does not break an engine implemented outside this package.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using DistributionsInference, Distributions

struct AccessorLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::AccessorLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = AccessorLeaf(2.0, 1.0)
prob = distribution_to_logdensity(leaf, [1.5, 2.0, 3.2])
DistributionsInference.template(prob) === leaf

# output

true
```

# See also
- [`observations`](@ref), [`flat_priors`](@ref): the other two accessors.
- [`distribution_to_logdensity`](@ref): assembles `prob`.
"
template(prob::FitLogDensity) = prob.obj

@doc "

The observed data a [`FitLogDensity`](@ref) scores against.

`observations(prob)` is the accessor onto `prob`'s `data` field: the records
`prob`'s `loglik` reducer is scored against at each [`logdensity`](@ref) call.
An engine author reaches it through this function rather than `prob.data`
directly, for the same reason as [`template`](@ref).

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using DistributionsInference, Distributions

struct AccessorLeaf2
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::AccessorLeaf2)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = AccessorLeaf2(2.0, 1.0)
data = [1.5, 2.0, 3.2]
prob = distribution_to_logdensity(leaf, data)
DistributionsInference.observations(prob) === data

# output

true
```

# See also
- [`template`](@ref), [`flat_priors`](@ref): the other two accessors.
- [`distribution_to_logdensity`](@ref): assembles `prob`.
"
observations(prob::FitLogDensity) = prob.data

@doc "

The estimated rows' priors a [`FitLogDensity`](@ref) was assembled with.

`flat_priors(prob)` is the accessor onto `prob`'s `flat_priors` field: the
[`estimated_rows`](@ref)`(template(prob))` priors, collected once at
construction, in [`parameter_rows`](@ref) order. An entry is `nothing` for a
row scored instead through [`extra_logprior`](@ref) (an object-dependent
prior). An engine author reaches it through this function rather than
`prob.flat_priors` directly, for the same reason as [`template`](@ref) — this
is also the vector [`to_constrained`](@ref)/[`to_unconstrained`](@ref) build
their per-row transform from.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using DistributionsInference, Distributions

struct AccessorLeaf3
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::AccessorLeaf3)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = AccessorLeaf3(2.0, 1.0)
prob = distribution_to_logdensity(leaf, [1.5, 2.0, 3.2])
length(DistributionsInference.flat_priors(prob))

# output

1
```

# See also
- [`template`](@ref), [`observations`](@ref): the other two accessors.
- [`to_constrained`](@ref), [`to_unconstrained`](@ref): built from this vector.
"
flat_priors(prob::FitLogDensity) = prob.flat_priors

@doc "

Assemble a [`FitLogDensity`](@ref) from a fittable object and data.

`distribution_to_logdensity(obj, data; loglik)` packages the template `obj`
and the observed `data` into the PPL-neutral log-density spec, reading the
priors off `obj`'s [`parameter_rows`](@ref) (the estimation boundary). The
result evaluates the (unnormalised) log-posterior over the estimated flat
parameter vector via [`logdensity`](@ref), on the constrained scale: each
prior is scored directly against its row's value with no Jacobian correction.
Sampling or optimising on the unconstrained scale (the transform and its
log-Jacobian) is a `Bijectors` extension concern, reached with
`unconstrained = true`.

A conditionally available exact likelihood is a `loglik` the caller writes and
passes in, not a helper this package adds. Choose between the exact and
approximate branch with an explicit predicate or by dispatch, never by
catching an exception from the exact path, which would hide a genuine bug in
the exact branch. Where the exact form does not apply, refuse loudly with a
named structural reason, the convention [`to_constrained`](@ref) and
[`distribution_to_turing`](@ref) follow for a row kind they do not support.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records.

# Keyword Arguments
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`).
- `unconstrained`: when `true`, return an [`UnconstrainedLogDensity`](@ref)
  whose flat vector lives on the unconstrained scale and whose
  [`logdensity`](@ref) carries the transform's log-Jacobian, ready for an
  optimiser or a sampler that wants an unconstrained target (default `false`).
  This needs `Bijectors` loaded.

An unknown keyword is an `ArgumentError` naming it and the valid set.
An object that estimates nothing is an `ArgumentError` too: every verb here
works on the estimated parameters, so give a parameter a prior (see
[`with_priors`](@ref)) or read [`parameter_rows`](@ref) to see which rows are
fixed.

# Examples
```jldoctest
using DistributionsInference, Distributions

struct ToyLeaf
    shape::Float64
    scale::Float64
end

Distributions.logpdf(d::ToyLeaf, y::Real) = logpdf(Gamma(d.shape, d.scale), y)

function DistributionsInference.parameter_rows(d::ToyLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(d::ToyLeaf, x::AbstractVector)
    return ToyLeaf(x[1], d.scale)
end

leaf = ToyLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]
prob = distribution_to_logdensity(leaf, data)
DistributionsInference.flat_dimension(leaf)

# output

1
```

A conditionally exact likelihood, chosen by predicate and passed straight in
as `loglik`:

```jldoctest
using DistributionsInference, Distributions

struct ToyLeaf2
    shape::Float64
    scale::Float64
end

Distributions.logpdf(d::ToyLeaf2, y::Real) = logpdf(Gamma(d.shape, d.scale), y)

function DistributionsInference.parameter_rows(d::ToyLeaf2)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(d::ToyLeaf2, x::AbstractVector)
    return ToyLeaf2(x[1], d.scale)
end

has_exact_form(::ToyLeaf2) = false   # a structural property of the object

function chosen_loglik(obj, data)
    if has_exact_form(obj)
        return sum(y -> logpdf(obj, y), data)  # closed form
    else
        throw(ArgumentError(
            \"no exact likelihood for ToyLeaf2: <named structural reason>\"))
    end
end

# Decide by an explicit predicate and refuse loudly when it does not apply,
# never by catching an exception from the exact path.
leaf2 = ToyLeaf2(2.0, 1.0)
data2 = [1.5, 2.0, 3.2]
prob2 = distribution_to_logdensity(leaf2, data2; loglik = chosen_loglik)
DistributionsInference.flat_dimension(leaf2)

# output

1
```

# See also
- [`logdensity`](@ref): evaluate the assembled spec on a flat vector.
- [`parameter_rows`](@ref), [`reconstruct_rows`](@ref): the fit protocol this
  reads.
"
function distribution_to_logdensity(
        obj, data; loglik = _default_loglik, unconstrained::Bool = false,
        kwargs...
    )
    _check_keywords(
        :distribution_to_logdensity, kwargs, (:loglik, :unconstrained)
    )
    prob = FitLogDensity(obj, data, loglik)
    isempty(prob.flat_priors) &&
        _throw_nothing_estimated(:distribution_to_logdensity, obj)
    return unconstrained ? UnconstrainedLogDensity(prob) : prob
end

function distribution_to_logdensity(
        rows::AbstractVector{<:NamedTuple}, data; kwargs...
    )
    return distribution_to_logdensity(_RowsObject(rows), data; kwargs...)
end

@doc "

A [`FitLogDensity`](@ref) on the unconstrained scale.

`UnconstrainedLogDensity` is what
[`distribution_to_logdensity`](@ref)`(obj, data; unconstrained = true)` returns.
It wraps the constrained problem and implements `LogDensityProblems` over the
unconstrained flat vector `z`: its [`logdensity`](@ref) is
`logdensity(prob, x) + logjac` at
`(x, logjac) = `[`to_constrained`](@ref)`(prob, z)`, so an optimiser or a
sampler works on the whole real line with no further setup.
[`to_unconstrained`](@ref)`(prob)` gives a start point from the template's own
values, and [`objective_to_distribution`](@ref)`(prob, z)` rebuilds the fitted
object from a minimiser.

The transform needs `Bijectors` loaded; without it, evaluating this raises the
usual `ArgumentError` naming the package.

# Fields
- `prob`: the wrapped constrained [`FitLogDensity`](@ref).

# See also
- [`distribution_to_logdensity`](@ref): the constructor.
- [`to_constrained`](@ref), [`to_unconstrained`](@ref): the transform.
"
struct UnconstrainedLogDensity{P <: FitLogDensity}
    prob::P
end

template(prob::UnconstrainedLogDensity) = template(prob.prob)
observations(prob::UnconstrainedLogDensity) = observations(prob.prob)

function logdensity(prob::UnconstrainedLogDensity, z::AbstractVector)
    x, logjac = to_constrained(prob.prob, z)
    return logdensity(prob.prob, x) + logjac
end

# `@noinline` keeps the error-message construction (which `show`s `obj`) out
# of the hot evaluation path.
@noinline function _throw_logdensity_dimmismatch(x, flat_priors, obj)
    throw(
        DimensionMismatch(
            "flat parameter vector has length $(length(x)) but $obj has " *
                "$(length(flat_priors)) estimated parameters"
        )
    )
end

@doc "

Evaluate a [`FitLogDensity`](@ref) on its estimated flat parameter vector.

`logdensity(prob, x)` is the (unnormalised) log-posterior at the estimated
flat vector `x` (in [`parameter_rows`](@ref)`(prob.obj)` row order restricted
to the estimated rows), on the constrained scale: each prior in `x` is scored
directly, with no Jacobian correction (an unconstrained-scale transform is a
`Bijectors` extension concern). The value is the sum of the priors'
log-densities at `x`, plus [`extra_logprior`](@ref) (an object-dependent
prior term; `0.0` unless `prob.obj` overrides it), plus the data
log-likelihood of the object reconstructed there via [`reconstruct_rows`](@ref).
`x` is [`flat_dimension`](@ref)`(prob.obj)` long — empty when `prob.obj`
estimates nothing, where `logdensity` is just the data likelihood.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).
- `x`: an estimated flat parameter vector of length
  [`flat_dimension`](@ref)`(prob.obj)`.

# Examples
```jldoctest
using DistributionsInference, Distributions

struct FitLeaf
    shape::Float64
    scale::Float64
end

Distributions.logpdf(d::FitLeaf, y::Real) = logpdf(Gamma(d.shape, d.scale), y)

function DistributionsInference.parameter_rows(d::FitLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(d::FitLeaf, x::AbstractVector)
    return FitLeaf(x[1], d.scale)
end

leaf = FitLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]
prob = distribution_to_logdensity(leaf, data)
isfinite(DistributionsInference.logdensity(prob, [2.5]))

# output

true
```

# See also
- [`distribution_to_logdensity`](@ref): assemble `prob`.
- [`reconstruct_rows`](@ref): the flat vector -> concrete object hook this
  calls.
"
function logdensity(prob::FitLogDensity, x::AbstractVector)
    flat_priors = prob.flat_priors
    length(x) == length(flat_priors) ||
        _throw_logdensity_dimmismatch(x, flat_priors, prob.obj)
    lp = _logprior_sum(prob.grouped_priors, x)
    _check_generic_fields(typeof(prob.obj), prob.concrete_fields, x)
    obj = reconstruct_rows(prob.obj, x)
    lp += extra_logprior(prob.obj, obj, x, prob.extra_state)
    return lp + prob.loglik(obj, prob.scored_data)
end

# Validate that every estimated row has a sampling prior (for PPL extensions
# such as `DynamicPPL` and `Wren` that draw each row from its own `~` prior).
function _validate_sampled_rows(fn::Symbol, obj)
    _require_estimated(fn, obj)
    rows = estimated_rows(obj)
    missing_prior = [row.name for row in rows if row.prior === nothing]
    isempty(missing_prior) || throw(
        ArgumentError(
            "$fn does not support estimated parameter(s) $missing_prior with " *
                "no fixed `~` prior (scored instead through " *
                "`extra_logprior`, an object-dependent prior term whose " *
                "sampling path does not exist here). Sample with " *
                "`distribution_to_logdensity(obj, data)` + " *
                "LogDensityProblemsAD instead."
        )
    )
    return rows
end

# A `nothing` prior (a fixed row, or an estimated one scored through
# `extra_logprior`) contributes nothing here.
function _row_logprior(prior, xi)
    return prior === nothing ? zero(xi) : Distributions.logpdf(prior, xi)
end

# The summed row priors, group by group. A `sum` over a generator of loaded
# priors needs runtime activity under Enzyme, a plain loop does not; and a loop
# over one concrete prior type infers its term, which a loop over the abstract
# `flat_priors` vector does not.
function _logprior_sum(groups::Tuple, x::AbstractVector)
    return foldl(
        (acc, group) -> acc + _group_logprior(group, x), groups;
        init = zero(float(eltype(x)))
    )
end

function _group_logprior(group::PriorGroup, x::AbstractVector)
    lp = _row_logprior(group.priors[1], x[group.idx[1]])
    for k in 2:length(group.priors)
        lp += _row_logprior(group.priors[k], x[group.idx[k]])
    end
    return lp
end

# --- LogDensityProblems interface ------------------------------------------

# Gradients are delegated to LogDensityProblemsAD downstream, so only the
# zeroth-order capability is claimed.
function LogDensityProblems.capabilities(::Type{<:FitLogDensity})
    return LogDensityProblems.LogDensityOrder{0}()
end

function LogDensityProblems.capabilities(::Type{<:UnconstrainedLogDensity})
    return LogDensityProblems.LogDensityOrder{0}()
end

function LogDensityProblems.dimension(prob::UnconstrainedLogDensity)
    return LogDensityProblems.dimension(prob.prob)
end

function LogDensityProblems.logdensity(
        prob::UnconstrainedLogDensity, z::AbstractVector
    )
    return logdensity(prob, z)
end

function LogDensityProblems.dimension(prob::FitLogDensity)
    return flat_dimension(prob.obj)
end

# The unqualified `logdensity` on the right is this module's own evaluator,
# not the `LogDensityProblems` function being defined.
function LogDensityProblems.logdensity(prob::FitLogDensity, x::AbstractVector)
    return logdensity(prob, x)
end
