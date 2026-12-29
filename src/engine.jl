# The PPL-neutral log-density engine: assembles a `FitLogDensity` from any
# fit-protocol object (`protocol.jl`) and data, and evaluates its
# (unnormalised) log-posterior over the estimated flat parameter vector.

@doc "

The likelihood that an object is scored with when none is given.

`default_loglik(obj)` returns a function `(law, data) -> Real`, where `law` is
what [`reconstruct_rows`](@ref)`(obj, x)` returns.
It is the default of `loglik` in [`to_logdensity`](@ref), [`to_turing`](@ref)
and [`to_wren`](@ref).
Unless an object has a method of its own, the function sums
`logpdf(law, record)` over the records.

Define it for an object that knows how to score its data, so that a caller need
not pass `loglik`.
The method gets `obj` as it is, before any value changes, so it can keep what
does not depend on the parameters in the function it returns.
That function is given `data` as the caller passed it.

# Arguments
- `obj`: the object being fitted.

# Examples
```jldoctest
using InferenceAdapters, Distributions

# Cases for each day around a mean that is fitted.
struct DailyCases{T <: Real}
    mean::T
    weekend::Float64
end

InferenceAdapters.parameter_rows(d::DailyCases) = [
    (name = :mean, value = d.mean, prior = LogNormal(2.0, 1.0),
        support = (0.0, Inf)),
]
InferenceAdapters.reconstruct_rows(d::DailyCases, x::AbstractVector) =
    DailyCases(x[1], d.weekend)

function InferenceAdapters.default_loglik(model::DailyCases)
    effects = [day in (6, 7) ? model.weekend : 1.0 for day in 1:7]
    return (law, cases) -> sum(logpdf.(Poisson.(law.mean .* effects), cases))
end

model = DailyCases(10.0, 0.5)
problem = InferenceAdapters.to_logdensity(model, [9, 12, 8, 11, 10, 4, 6])
round(InferenceAdapters.logdensity(problem, [10.0]); digits = 3)

# output

-17.801
```

# See also
- [`default_prior`](@ref): the prior of a parameter that has none.
"
default_loglik(obj) = _default_loglik

function _default_loglik(obj, data)
    return sum(record -> Distributions.logpdf(obj, record), data)
end

# Whether `logpdf(obj, records)` shares work between the records, so that a
# whole vector costs less than one call for each.
_one_pass(obj) = false

# A loop, because `sum` calls its function from several places and Enzyme
# compiles the density again for each.
function _default_loglik(obj, data::AbstractVector)
    if eltype(data) <: Real && _one_pass(obj)
        return sum(Distributions.logpdf(obj, data))
    end
    total = Distributions.logpdf(obj, data[begin])
    for i in (firstindex(data) + 1):lastindex(data)
        total += Distributions.logpdf(obj, data[i])
    end
    return total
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
    records = _narrow(data)
    _check_records(obj, records)
    return _count_repeats(_prepare_default_loglik_data(obj, records))
end
_prepare_default_loglik_data(obj, data) = data

# Records collected into a `Vector{Any}` have a narrower type in common.
_narrow(data) = data
function _narrow(data::AbstractVector)
    return isconcretetype(eltype(data)) ? data : map(identity, data)
end

# The distinct records of a batch and how often each occurs. Delays recorded in
# days repeat a few values many times, and a record scores the same each time.
struct _RepeatedRecords{R <: AbstractVector}
    records::R
    counts::Vector{Int}
end

# A batch with no records, which leaves the prior as the score. `false` adds
# nothing to a number of any type.
struct _NoRecords end
_default_loglik(obj, ::_NoRecords) = false

_count_repeats(data) = data
function _count_repeats(data::AbstractVector)
    isempty(data) && return _NoRecords()
    records = unique(data)
    2 * length(records) <= length(data) || return data
    position = Dict(record => i for (i, record) in enumerate(records))
    counts = zeros(Int, length(records))
    foreach(record -> counts[position[record]] += 1, data)
    return _RepeatedRecords(records, counts)
end

# A loop, because a closure over the constant records next to an active law is
# rejected by strict Enzyme.
function _default_loglik(obj, data::_RepeatedRecords)
    (; records, counts) = data
    if eltype(records) <: Real && _one_pass(obj)
        return _weighted_sum(counts, Distributions.logpdf(obj, records))
    end
    total = counts[1] * Distributions.logpdf(obj, records[1])
    for i in 2:length(records)
        total += counts[i] * Distributions.logpdf(obj, records[i])
    end
    return total
end

function _weighted_sum(counts, values)
    total = counts[1] * values[1]
    for i in 2:length(counts)
        total += counts[i] * values[i]
    end
    return total
end

@doc "

A PPL-neutral log-density over a fit-protocol object's estimated parameters.

`FitLogDensity` carries everything needed to evaluate the (unnormalised)
log-posterior of a fittable object over its estimated flat parameter vector,
with no PPL dependency: the template `obj`, the observed `data`, a `loglik`
reducer scoring `data` against the object reconstructed at a draw, and the
estimated rows' priors flattened once at construction. Build it with
[`to_logdensity`](@ref); evaluate it on a flat vector with
[`logdensity`](@ref). It also implements the `LogDensityProblems` interface
directly, so it is sampleable by any LogDensityProblems consumer.

# Fields
- `obj`: the template fittable object (the structure [`reconstruct_rows`](@ref)
  rebuilds).
- `data`: the observed records scored by `loglik`.
- `loglik`: a reducer `(obj, data) -> Real` (default sums `logpdf(obj,
  record)`).
- `scored_data`: the batch `loglik` is actually called against, prepared once
  from `data` at construction. It is `data` for a `loglik` of your own. For the
  default one, a batch in which most records are repeats is held as the
  distinct records and their counts. `NamedTuple` records of a composed
  distribution are converted to vectors, or grouped by which dates are missing.
- `flat_priors`: the estimated rows' priors, one per row in
  [`parameter_rows`](@ref) order,
  collected once at construction. An estimated row scored through
  [`extra_logprior`](@ref) has a flat density on its support here. A tree
  mixing several prior families makes this vector abstractly typed.
- `slots`: where each of those rows sits in the flat vector, an index for a
  number and a range for an array.
- `grouped_priors`: the same priors grouped by concrete type, each group with
  the flat positions it scores, so [`logdensity`](@ref) sums them without a
  dynamic dispatch per row.
- `bounds`: the range of each entry of the flat vector, from the `support` of
  its row. A value outside its range scores `-Inf`.
- `extra_state`: [`extra_prior_state`](@ref)`(obj)`, collected once at
  construction and threaded into every [`extra_logprior`](@ref) call. It is a
  marker that skips the call when the priors are left out.
- `concrete_fields`: the estimated rows whose field in `obj` has a concrete
  type, which cannot hold the number type of a gradient. They are named in the
  error when one is taken. Empty when every field is generic.
- `priors`: whether the priors are scored. Without them
  [`logdensity`](@ref) is the log-likelihood on either scale, and
  `flat_priors` holds a flat density on each row's support.

# See also
- [`to_logdensity`](@ref): the assembler.
- [`logdensity`](@ref): evaluate on a flat vector.
"
struct FitLogDensity{D, T, L, SD, FP, GP, ES, CF}
    obj::D
    data::T
    loglik::L
    scored_data::SD
    flat_priors::FP
    slots::Vector{Union{Int, UnitRange{Int}}}
    grouped_priors::GP
    bounds::Vector{NTuple{2, Float64}}
    extra_state::ES
    concrete_fields::CF
    priors::Bool
end

# The density an estimated row takes when `extra_logprior` scores it instead of
# a prior of its own: zero on the log scale inside the row's support. The
# support is all that the unconstrained transform and a model's `~` site need.
struct SupportFlat{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    lower::T
    upper::T
end

SupportFlat(lower::Real, upper::Real) = SupportFlat(promote(lower, upper)...)

Base.minimum(d::SupportFlat) = d.lower
Base.maximum(d::SupportFlat) = d.upper
Distributions.insupport(d::SupportFlat, x::Real) = d.lower <= x <= d.upper
function Distributions.logpdf(d::SupportFlat, x::Real)
    lp = zero(float(x))
    return Distributions.insupport(d, x) ? lp : oftype(lp, -Inf)
end

# A point inside the support, for where the object holds no value to start from.
# It is not a draw from the parameter's prior.
function Base.rand(rng::Random.AbstractRNG, d::SupportFlat)
    lower, upper = isfinite(d.lower), isfinite(d.upper)
    lower && upper && return d.lower + (d.upper - d.lower) * rand(rng)
    lower && return d.lower + Random.randexp(rng)
    upper && return d.upper - Random.randexp(rng)
    return randn(rng)
end

function _flat_prior(row)
    dims = _row_size(row)
    if row.prior === nothing
        isnothing(row.support) && _throw_no_range(row.name)
        flat = SupportFlat(row.support...)
        return _for_each(flat, dims)
    end
    _check_prior(row.name, row.prior)
    row.prior isa Distributions.UnivariateDistribution &&
        return _for_each(row.prior, dims)
    size(row.prior) == dims || _throw_prior_size(row, dims)
    return on_real_line(row.prior) ? _OnRealLine(row.prior) : row.prior
end

@doc "

Whether a vector prior of your own allows every value and needs no change of
scale.

`on_real_line(law)` is `false` unless a law has a method.
Samplers work on an unconstrained scale, and the packages that change to it go
by the type of a law, so one of your own is an error there.
With a method that is `true`, the values are used as they are by
[`to_turing`](@ref), [`to_wren`](@ref) and [`to_logdensity`](@ref).
A law that does not allow every value needs a change of scale of its own
instead, as a method of `Bijectors.bijector`.

# Arguments
- `law`: a multivariate distribution.

# Examples
```jldoctest
using InferenceAdapters, Distributions

# Heavy tails for the first value, and normal ones for the rest.
struct Slopes <: ContinuousMultivariateDistribution
    n::Int
end
Base.length(d::Slopes) = d.n
Distributions._logpdf(::Slopes, x::AbstractVector{<:Real}) =
    logpdf(TDist(3), x[1]) + sum(logpdf.(Normal(), x[2:end]))
InferenceAdapters.on_real_line(::Slopes) = true

InferenceAdapters.on_real_line(Slopes(3))

# output

true
```

# See also
- [`parameter_rows`](@ref): the rows that such a law is the prior of.
"
on_real_line(law) = false

# A vector prior that says so, for the extensions to use its values as they are.
struct _OnRealLine{F <: Distributions.ValueSupport, D} <:
    Distributions.MultivariateDistribution{F}
    law::D
end
_OnRealLine(
    law::D
) where {F, D <: Distributions.MultivariateDistribution{F}} =
    _OnRealLine{F, D}(law)
Base.length(d::_OnRealLine) = length(d.law)
Base.eltype(::Type{<:_OnRealLine{<:Any, D}}) where {D} = eltype(D)
Base.show(io::IO, d::_OnRealLine) = show(io, d.law)
Distributions.logpdf(d::_OnRealLine, x::AbstractVector{<:Real}) =
    Distributions.logpdf(d.law, x)
Distributions._logpdf(d::_OnRealLine, x::AbstractVector{<:Real}) =
    Distributions.logpdf(d.law, x)
Distributions.insupport(d::_OnRealLine, x::AbstractVector) =
    Distributions.insupport(d.law, x)
Base.rand(rng::Random.AbstractRNG, d::_OnRealLine) = rand(rng, d.law)

# One law for every element of an array. It is held once, as Wren and Turing
# transform an array much faster when its type says that.
_for_each(law, dims) = isempty(dims) ? law :
    Distributions.product_distribution(Fill(law, dims))

@noinline function _throw_prior_size(row, dims)
    throw(
        ArgumentError(
            "the prior of $(repr(row.name)) has size $(size(row.prior)) but " *
                "its value has size $dims; give one distribution of a " *
                "number for every element to have it, or for one each use " *
                "`product_distribution` on an array of priors of that size"
        )
    )
end

# The priors of one concrete type, with the flat positions they score. A fit
# mixing prior families has an abstractly typed `flat_priors`, whose per-row
# terms infer `Any`; scoring group by group keeps every term concretely typed
# whatever the element types (a tracer in a prior's hyperparameters included),
# and the number of groups is the number of distinct prior types, not the
# number of rows.
struct PriorGroup{P, I}
    slots::Vector{I}
    priors::Vector{P}
end

function _group_priors(priors::AbstractVector, slots)
    terms = mapreduce(_terms, vcat, priors, slots; init = Tuple{Any, Any}[])
    types = unique(typeof(prior) for (prior, _) in terms)
    return map(Tuple(types)) do T
        group = filter(term -> typeof(first(term)) === T, terms)
        PriorGroup([slot for (_, slot) in group], T[p for (p, _) in group])
    end
end

const _Independent = Union{
    Distributions.Product, Distributions.ProductDistribution{<:Any, 0},
}

# The priors one row is scored by, with their slots. Independent elements are
# scored one by one, because the `logpdf` of a product sums a generator, which
# needs runtime activity under Enzyme.
_terms(prior, slot) = [(prior, slot)]
_terms(prior::_Independent, slot) = vec(collect(zip(_elements(prior), slot)))
_elements(d::Distributions.Product) = d.v
_elements(d::Distributions.ProductDistribution) = d.dists

_group_read(group, k, x) =
    _read_slot(x, group.slots[k], size(group.priors[k]))

# With and without the priors are two functions, because Enzyme cannot follow a
# problem built from rows that may have one of two types.
FitLogDensity(obj, data, loglik) = _assemble(
    obj, data, loglik, estimated_rows(obj), extra_prior_state(obj), true
)
function _without_priors(obj, data, loglik)
    rows = estimated_rows(obj)
    _check_free_of_priors(obj, rows)
    bare = [merge(row, (; prior = nothing)) for row in rows]
    return _assemble(obj, data, loglik, bare, _NoExtraPrior(), false)
end

function _assemble(obj, data, loglik, rows, extra_state, priors)
    _require_unique_names(:to_logdensity, rows)
    flat_priors = [_flat_prior(row) for row in rows]
    slots = _row_slots(rows)
    concrete_fields = _concrete_field_candidates(typeof(obj), rows)
    scored_data = _prepare_scored_data(obj, data, loglik)
    return FitLogDensity(
        obj, data, loglik, scored_data, flat_priors, slots,
        _group_priors(flat_priors, slots), _flat_bounds(rows, flat_priors),
        extra_state, concrete_fields, priors
    )
end

# Whether the priors can be left out. One that is part of the model cannot, nor
# can one that ties the values of an array together, as nothing else does.
function _check_free_of_priors(obj, rows)
    names = model_priors(obj)
    isempty(names) || throw(
        ArgumentError(
            "`priors = false` cannot leave out the priors of " *
                "$(join(["`$name`" for name in names], ", ")), which are " *
                "part of the model: without them its parameters have no " *
                "most likely values. Sample the model instead, with its " *
                "priors"
        )
    )
    row = _tied(rows)
    row === nothing || throw(
        ArgumentError(
            "`priors = false` cannot leave out the prior of " *
                "`$(row.name)`, as a $(nameof(typeof(row.prior))) can " *
                "tie its values together"
        )
    )
    return nothing
end
# A row whose prior can tie its values together, or `nothing`.
function _tied(rows)
    i = findfirst(rows) do row
        row.prior isa _MayTie && !(row.prior isa _Untied) &&
            !on_real_line(row.prior)
    end
    return i === nothing ? nothing : rows[i]
end
const _MayTie = Union{
    Distributions.MultivariateDistribution, Distributions.MatrixDistribution,
}
const _Untied = Union{
    _Independent, Distributions.AbstractMvNormal,
    Distributions.AbstractMvLogNormal, Distributions.AbstractMvTDist,
}

# The range of each entry of the flat vector, inside which both the law and the
# prior exist.
function _flat_bounds(rows, priors)
    bounds = NTuple{2, Float64}[]
    for (row, prior) in zip(rows, priors)
        row_range, prior_range = _row_range(row, prior), _prior_range(prior)
        range = (
            max(row_range[1], prior_range[1]),
            min(row_range[2], prior_range[2]),
        )
        append!(bounds, fill(range, _row_length(row)))
    end
    return bounds
end

_row_range(row, prior) = isnothing(row.support) ? _prior_range(prior) :
    _as_range(row.support)
_prior_range(prior::Distributions.UnivariateDistribution) =
    _as_range((minimum(prior), maximum(prior)))
_prior_range(_) = (-Inf, Inf)
# A range decides whether there is a score, and is not itself differentiated.
_as_range((lower, upper)) = (Float64(primal(lower)), Float64(primal(upper)))

# Whether a value is outside its range, where no law exists. A value that is not
# a number is not hidden here: it makes the score one too. `primal` drops the
# derivative of a `ForwardDiff.Dual`, which `<` and `==` compare in a tie.
function _out_of_range(bounds, x)
    for (range, value) in zip(bounds, x)
        v = primal(value)
        (v < range[1] || v > range[2]) && return true
    end
    return false
end

function _on_an_end(bounds, x)
    for (range, value) in zip(bounds, x)
        primal(value) in range && return true
    end
    return false
end

# A law may exist at the end of a range, as a `Poisson` does at a rate of zero,
# or not, as a `Gamma` does not at a scale of zero and then scores `NaN`, and a
# `Normal` whose mean is an observation scores `Inf`.
function _score_at_end(score, bounds, x)
    return score < Inf || !_on_an_end(bounds, x) ? score : oftype(score, -Inf)
end

# Two rows with one name would overwrite each other in a chain.
function _require_unique_names(f::Symbol, rows)
    names = [row.name for row in rows]
    allunique(names) && return nothing
    repeated = unique(filter(name -> count(==(name), names) > 1, names))
    throw(
        ArgumentError(
            "`$f` needs a name of its own for each estimated parameter; " *
                "these occur more than once: $(join(repeated, ", "))"
        )
    )
end

# The length of the flat vector.
function _dimension(prob::FitLogDensity)
    return isempty(prob.slots) ? 0 : last(prob.slots[end])
end

@doc "

The template fittable object a [`FitLogDensity`](@ref) was assembled from.

This is the object [`reconstruct_rows`](@ref) rebuilds. An engine should read a
problem through `template`, [`observations`](@ref) and [`flat_priors`](@ref),
as the fields of `FitLogDensity` are internal.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: template, to_logdensity

delay = Gamma(2.0, 1.0)
prob = to_logdensity(delay, [1.5, 2.0, 3.2])
template(prob) === delay

# output

true
```

# See also
- [`observations`](@ref), [`flat_priors`](@ref): the other two accessors.
- [`to_logdensity`](@ref): assembles `prob`.
"
template(prob::FitLogDensity) = prob.obj

@doc "

The observed data a [`FitLogDensity`](@ref) scores against.

These are the records each [`logdensity`](@ref) call scores.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: observations, to_logdensity

data = [1.5, 2.0, 3.2]
prob = to_logdensity(Gamma(2.0, 1.0), data)
observations(prob) === data

# output

true
```

# See also
- [`template`](@ref), [`flat_priors`](@ref): the other two accessors.
- [`to_logdensity`](@ref): assembles `prob`.
"
observations(prob::FitLogDensity) = prob.data

@doc "

The estimated rows' priors a [`FitLogDensity`](@ref) was assembled with.

There is one for each of the [`estimated_rows`](@ref) of `template(prob)`, in
the same order. A row scored through [`extra_logprior`](@ref) has a flat density
on its support. [`to_constrained`](@ref) and [`to_unconstrained`](@ref) build
the transform of each parameter from them.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: flat_priors, to_logdensity

delay = with_priors(
    Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0), theta = nothing
)
prob = to_logdensity(delay, [1.5, 2.0, 3.2])
flat_priors(prob) == [LogNormal(0.0, 1.0)]

# output

true
```

# See also
- [`template`](@ref), [`observations`](@ref): the other two accessors.
- [`to_constrained`](@ref), [`to_unconstrained`](@ref): built from this vector.
"
flat_priors(prob::FitLogDensity) = prob.flat_priors

@doc "

Assemble a [`FitLogDensity`](@ref) from a fittable object and data.

`to_logdensity(obj, data; loglik)` packages the template `obj`
and the observed `data` into the PPL-neutral log-density spec, reading the
priors off `obj`'s [`parameter_rows`](@ref) (the estimation boundary). The
result evaluates the (unnormalised) log-posterior over the estimated flat
parameter vector via [`logdensity`](@ref), on the constrained scale: each
prior is scored directly against its row's value with no Jacobian correction.
Sampling or optimising on the unconstrained scale (the transform and its
log-Jacobian) is a `Bijectors` extension concern, reached with
`unconstrained = true`.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records. Build a new problem for new data, because a
  change to `data` afterwards may have no effect.

# Keyword Arguments
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: [`default_loglik`](@ref)`(obj)`, which sums
  `logpdf(obj, record)` unless `obj` has a likelihood of its own).
- `unconstrained`: when `true`, return an [`UnconstrainedLogDensity`](@ref)
  whose flat vector lives on the unconstrained scale and whose
  [`logdensity`](@ref) carries the transform's log-Jacobian, ready for an
  optimiser or a sampler that wants an unconstrained target (default `false`).
  This needs `Bijectors` loaded.
- `priors`: when `false`, leave out the priors, [`extra_logprior`](@ref) and the
  log-Jacobian, for a maximum likelihood fit (default `true`).
  [`logdensity`](@ref) is then
  the log-likelihood on either scale. The same parameters are estimated, each
  over the whole of its `support`. It is an error for an object with
  [`model_priors`](@ref).

Printed at the prompt, the result lists the parameters with their priors, and
marks the ones that are a [`default_prior`](@ref).

An unknown keyword is an `ArgumentError` naming it and the valid set.
An object that estimates nothing is an `ArgumentError` too. Read
[`parameter_rows`](@ref) to see which rows are fixed.

A log density of `-Inf` at the starting values means that a record or a value is
impossible there, such as a delay of zero under a `LogNormal`. An optimiser
cannot leave such a point, and [`from_inference`](@ref) refuses it as a fit.

# Examples
```jldoctest
using InferenceAdapters, Distributions, LogDensityProblems
using InferenceAdapters: to_logdensity

struct ToyLeaf
    shape::Float64
    scale::Float64
end

Distributions.logpdf(d::ToyLeaf, y::Real) = logpdf(Gamma(d.shape, d.scale), y)

function InferenceAdapters.parameter_rows(d::ToyLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(d::ToyLeaf, x::AbstractVector)
    return ToyLeaf(x[1], d.scale)
end

leaf = ToyLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]
prob = to_logdensity(leaf, data)
LogDensityProblems.dimension(prob)

# output

1
```

A likelihood of your own goes in as `loglik`.
This one counts every record twice:

```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: logdensity, to_logdensity

data = [1.5, 2.0, 3.2]
twice = (d, records) -> 2 * sum(logpdf.(d, records))
once = to_logdensity(Exponential(2.0), data)
double = to_logdensity(Exponential(2.0), data; loglik = twice)
extra = logdensity(double, [2.5]) - logdensity(once, [2.5])
extra ≈ sum(logpdf.(Exponential(2.5), data))

# output

true
```

Without the priors, the log density is the likelihood:

```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: logdensity, to_logdensity

data = [1.5, 2.0, 3.2]
prob = to_logdensity(Exponential(1.0), data; priors = false)
logdensity(prob, [2.5]) ≈ loglikelihood(Exponential(2.5), data)

# output

true
```

# See also
- [`logdensity`](@ref): evaluate the assembled spec on a flat vector.
- [`parameter_rows`](@ref), [`reconstruct_rows`](@ref): the fit protocol this
  reads.
"
function to_logdensity(
        obj, data; loglik = default_loglik(obj), unconstrained::Bool = false,
        priors = true, kwargs...
    )
    _check_keywords(
        :to_logdensity, kwargs, (:loglik, :priors, :unconstrained)
    )
    priors isa Bool || _throw_priors_not_bool(priors)
    priors && return _on_scale(FitLogDensity(obj, data, loglik), unconstrained)
    return _on_scale(_without_priors(obj, data, loglik), unconstrained)
end
function _on_scale(prob, unconstrained)
    isempty(prob.flat_priors) &&
        _throw_nothing_estimated(:to_logdensity, template(prob))
    return unconstrained ? UnconstrainedLogDensity(prob) : prob
end

@noinline _throw_priors_not_bool(priors) = throw(
    ArgumentError(
        "`priors` says whether to use the priors, as `true` or `false`; got " *
            "a $(typeof(priors)). Choose the priors themselves with " *
            "`with_priors`"
    )
)

@doc "

A [`FitLogDensity`](@ref) on the unconstrained scale.

`UnconstrainedLogDensity` is what
[`to_logdensity`](@ref)`(obj, data; unconstrained = true)` returns.
It wraps the constrained problem and implements `LogDensityProblems` over the
unconstrained flat vector `z`: its [`logdensity`](@ref) is
`logdensity(prob, x) + logjac` at
`(x, logjac) = `[`to_constrained`](@ref)`(prob, z)`, so an optimiser or a
sampler works on the whole real line with no further setup.
With `priors = false` it is `logdensity(prob, x)`, as a likelihood has no
Jacobian.
[`to_unconstrained`](@ref)`(prob)` gives a start point from the template's own
values, and [`from_inference`](@ref)`(prob, z)` rebuilds the fitted
object from a minimiser.

The transform needs `Bijectors` loaded; without it, evaluating this raises the
usual `ArgumentError` naming the package.

# Fields
- `prob`: the wrapped constrained [`FitLogDensity`](@ref).

# See also
- [`to_logdensity`](@ref): the constructor.
- [`to_constrained`](@ref), [`to_unconstrained`](@ref): the transform.
"
struct UnconstrainedLogDensity{P <: FitLogDensity}
    prob::P
end

template(prob::UnconstrainedLogDensity) = template(prob.prob)
observations(prob::UnconstrainedLogDensity) = observations(prob.prob)

function logdensity(prob::UnconstrainedLogDensity, z::AbstractVector)
    return _score(prob, z)
end
function _score(prob::UnconstrainedLogDensity, z::AbstractVector)
    x, logjac = to_constrained(prob.prob, z)
    # Only rounding, far enough out, puts a value on the end of its range.
    _on_an_end(prob.prob.bounds, x) && return oftype(logjac, -Inf)
    lp = _score(prob.prob, x)
    # A likelihood is not a density of the parameters, so it has no Jacobian.
    return lp == -Inf || !prob.prob.priors ? lp : lp + logjac
end

# `@noinline` keeps the error-message construction (which `show`s `obj`) out
# of the hot evaluation path.
@noinline function _throw_logdensity_dimmismatch(x, n, obj)
    throw(
        DimensionMismatch(
            "flat parameter vector has length $(length(x)) but $obj has " *
                "$n estimated parameters"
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
`x` is `LogDensityProblems.dimension(prob)` long.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).
- `x`: an estimated flat parameter vector, one entry per estimated value.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: to_logdensity

struct FitLeaf
    shape::Float64
    scale::Float64
end

Distributions.logpdf(d::FitLeaf, y::Real) = logpdf(Gamma(d.shape, d.scale), y)

function InferenceAdapters.parameter_rows(d::FitLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(d::FitLeaf, x::AbstractVector)
    return FitLeaf(x[1], d.scale)
end

leaf = FitLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]
prob = to_logdensity(leaf, data)
isfinite(InferenceAdapters.logdensity(prob, [2.5]))

# output

true
```

# See also
- [`to_logdensity`](@ref): assemble `prob`.
- [`reconstruct_rows`](@ref): the flat vector -> concrete object hook this
  calls.
"
function logdensity(prob::FitLogDensity, x::AbstractVector)
    return _score(prob, x)
end
function _score(prob::FitLogDensity, x::AbstractVector)
    length(x) == _dimension(prob) ||
        _throw_logdensity_dimmismatch(x, _dimension(prob), prob.obj)
    _out_of_range(prob.bounds, x) && return convert(float(eltype(x)), -Inf)
    lp = _logprior_sum(prob.grouped_priors, x)
    # A point the priors rule out may not be a valid law, so it is not scored.
    lp == -Inf && return lp
    _, score = _score_law(
        prob.obj, prob.scored_data, prob.loglik, prob.bounds, prob.extra_state,
        prob.concrete_fields, x
    )
    return lp + score
end

# The law at `x` and its score: the extra prior and the likelihood, without the
# priors of the rows. The Turing and Wren models score those themselves and call
# `_checked_score_law` for the rest. They return the law, for a larger model to
# use, so where the parameters give none the one at `values`, those of the
# template, stands in. Without `values` it is `nothing`.
# Inlined, because Enzyme cannot follow the union it then returns through a
# call.
@inline function _score_law(
        template, scored_data, loglik, bounds, extra_state, concrete_fields, x,
        values = nothing
    )
    none = convert(float(eltype(x)), -Inf)
    _out_of_range(bounds, x) && return _stand_in(template, values, x), none
    _check_generic_fields(typeof(template), concrete_fields, x)
    law = reconstruct_rows(template, x)
    _is_law(law) || return _stand_in(template, values, x), none
    extra = _extra(template, law, x, extra_state)
    extra == -Inf && return _stand_in(template, values, x), oftype(none, extra)
    score = extra + loglik(law, scored_data)
    return law, _score_at_end(score, bounds, x)
end

# In place of the state of the extra prior when the priors are left out.
struct _NoExtraPrior end
_extra(template, law, x, state) = extra_logprior(template, law, x, state)
_extra(template, law, x, ::_NoExtraPrior) = zero(float(eltype(x)))

_stand_in(template, ::Nothing, x) = nothing
_stand_in(template, values, x) =
    reconstruct_rows(template, convert(Vector{eltype(x)}, values))

_part_problem(obj) = FitLogDensity(obj, nothing, _no_loglik)
_no_loglik(law, data) = false
_template_values(obj) =
    float(_flatten([row.value for row in estimated_rows(obj)]))

# Where a model starts a row with no prior: near the value in the object. `rand`
# moves it by a tenth of a standard normal on the unconstrained scale, so that
# chains differ.
struct _NearValue{F, S, D <: Distributions.Distribution{F, S}, V} <:
    Distributions.Distribution{F, S}
    flat::D
    value::V
end
Base.rand(rng::Random.AbstractRNG, d::_NearValue) =
    _near(rng, d.flat, d.value)
_near(rng, flat, value) = map(v -> _near(rng, first(_elements(flat)), v), value)
function _near(rng, flat::SupportFlat, value)
    lower, upper = flat.lower, flat.upper
    step = randn(rng) / 10
    near = if isfinite(lower) && isfinite(upper)
        odds = (value - lower) / (upper - value) * exp(step)
        lower + (upper - lower) * odds / (1 + odds)
    elseif isfinite(lower)
        lower + (value - lower) * exp(step)
    elseif isfinite(upper)
        upper - (upper - value) * exp(step)
    else
        value + step
    end
    # A value on the edge of its support stays there, or gives no number.
    return isfinite(near) && lower < near < upper ? near : rand(rng, flat)
end

# The values to start from, and `nothing` for a row that has a prior.
_start_values(obj) = Tuple(
    row.prior === nothing ? row.value : nothing for row in estimated_rows(obj)
)

# A compiled ReverseDiff tape keeps the side of a branch it was recorded on, so
# the ReverseDiff extension checks the score of each replay. `logdensity` has
# the same check around `_score`.
#
# The arguments are named, and the type of `loglik` is a parameter, because
# Julia compiles one method for any `args...`, and for any function that is only
# passed on. A gradient then looks the call up each time, which costs more than
# the rest of a small model.
@inline function _checked_score_law(
        template, scored_data, loglik::L, bounds, extra_state, concrete_fields,
        x, values = nothing
    ) where {L}
    return _score_law(
        template, scored_data, loglik, bounds, extra_state, concrete_fields, x,
        values
    )
end

# The summed row priors, group by group. A `sum` over a generator of loaded
# priors needs runtime activity under Enzyme, a plain loop does not; and a loop
# over one concrete prior type infers its term, which a loop over the abstract
# `flat_priors` vector does not.
#
# Each group has a line of its own. Julia gives up on the type of a `foldl` over
# groups where the density of a prior, such as a `Dirichlet`, is itself a fold.
@generated function _logprior_sum(groups::Tuple, x::AbstractVector)
    terms = [
        :(lp += _group_logprior(groups[$i], x)) for i in 1:fieldcount(groups)
    ]
    return quote
        lp = zero(float(eltype(x)))
        $(terms...)
        return lp
    end
end

function _group_logprior(group::PriorGroup, x::AbstractVector)
    lp = Distributions.logpdf(group.priors[1], _group_read(group, 1, x))
    for k in 2:length(group.priors)
        lp += Distributions.logpdf(group.priors[k], _group_read(group, k, x))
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
    return _dimension(prob)
end

# The unqualified `logdensity` on the right is this module's own evaluator,
# not the `LogDensityProblems` function being defined.
function LogDensityProblems.logdensity(prob::FitLogDensity, x::AbstractVector)
    return logdensity(prob, x)
end
