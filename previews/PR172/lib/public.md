# Public API — DistributionsInference.jl

    DistributionsInference

The inference layer for the EpiAware composable-modelling stack.

A distribution names its own parameters (`parameter_rows`) and rebuilds itself
from a flat vector of them (`reconstruct_rows`). This package turns that
protocol into a `LogDensityProblems` log-density (`to_logdensity`,
with `unconstrained = true` for the unconstrained scale) and reads fitted draws
back onto the distribution (`from_inference`, and
`to_parameters` for the draws themselves). Default priors come from
`default_prior` and `with_priors`.

Extensions add the rest. `Bijectors` provides the unconstrained transform
(`to_constrained`, `to_unconstrained`) and
`to_parameter_distribution`, the joint posterior fitted as an
`MvNormal` on the unconstrained scale. `DynamicPPL` (`to_turing`)
and `Wren` (`to_wren`) return models for their samplers, with a
`VarName`-keyed readback. `ModifiedDistributions`, `CensoredDistributions`,
`ConvolvedDistributions` and `LoweredDistributions` make those types fittable
on their own, not only as a leaf inside a composed tree.

Sampling and optimising are left to each package's own tools.

# Examples
```jldoctest
using DistributionsInference, Distributions

[row.name for row in parameter_rows(Gamma(2.0, 1.0))]

# output

2-element Vector{Symbol}:
 :alpha
 :theta
```

## `FitLogDensity`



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
  distinct records and their counts, and `NamedTuple` records of a composed
  distribution are converted to vectors.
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
  construction and threaded into every [`extra_logprior`](@ref) call.
- `concrete_fields`: `_concrete_field_candidates(obj)`, the concrete-field-
  under-AD guard's structural state, collected once at construction and empty
  for a properly generic object.

# See also
- [`to_logdensity`](@ref): the assembler.
- [`logdensity`](@ref): evaluate on a flat vector.

## `NegBin`



A negative binomial with mean `R` and dispersion `k`.

`NegBin(R, k)` has mean `R` and variance `R + R^2 / k`, so a small `k` is a
heavy-tailed, over-dispersed law and `k -> Inf` approaches a `Poisson(R)`. It is
the same law as `NegativeBinomial(k, k / (k + R))`, to which `pdf`, `logpdf`,
`cdf`, `logcdf` and `rand` delegate.

It is fittable as it stands: [`parameter_rows`](@ref) gives the rows `:R` and
`:k`, both positive, each with a weakly informative default prior
([`default_prior`](@ref)), and [`reconstruct_rows`](@ref) rebuilds a `NegBin`. A
fitted result read back with [`from_inference`](@ref) is a `NegBin`
with fields `R` and `k`.

# Arguments
- `R`: the mean, positive.
- `k`: the dispersion, positive.

# Examples
```jldoctest
using DistributionsInference, Distributions

d = NegBin(1.5, 0.5)
(mean(d), var(d))

# output

(1.5, 6.0)
```

# See also
- [`parameter_rows`](@ref), [`reconstruct_rows`](@ref): the fit protocol it
  carries.

## `UnconstrainedLogDensity`



A [`FitLogDensity`](@ref) on the unconstrained scale.

`UnconstrainedLogDensity` is what
[`to_logdensity`](@ref)`(obj, data; unconstrained = true)` returns.
It wraps the constrained problem and implements `LogDensityProblems` over the
unconstrained flat vector `z`: its [`logdensity`](@ref) is
`logdensity(prob, x) + logjac` at
`(x, logjac) = `[`to_constrained`](@ref)`(prob, z)`, so an optimiser or a
sampler works on the whole real line with no further setup.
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

## `WithPriors`



The fittable object [`with_priors`](@ref)`(obj; priors)` returns.

`parameter_rows(w)` is `obj`'s rows with the prior overrides applied;
`reconstruct_rows(w, x)` is `reconstruct_rows(obj, x)`. The object-dependent
hooks ([`extra_logprior`](@ref), [`extra_prior_state`](@ref), the data
preparation and the concrete-field guard) forward to `obj`, which also decides
which rows are estimated.

## `default_prior`



Pick a default prior for one `parameter_rows` row, brms-style.

`default_prior(row)` is [`with_priors`](@ref)'s per-row default for
rows the caller does not override. `row` is a [`parameter_rows`](@ref)-shaped
`NamedTuple` `(; name, value, prior, support)`, and the prior follows its
`support`, the range the parameter can take:

- `(0, 1)`, a probability -> `Uniform(0, 1)`.
- the whole line, a location -> `Normal(value, scale)`.
- any other range, such as the `(0, Inf)` of a scale or a shape ->
  `truncated(Normal(value, scale), lower, upper)`.

A row whose `support` is `nothing` has no known range, which is an
`ArgumentError`.

The spread `scale` is `max(abs(value), 1)`, a weakly-informative width that
scales with the parameter's magnitude.
A row that holds an array gets this prior for each element.

# Arguments
- `row`: a [`parameter_rows`](@ref) row `(; name, value, prior, support)`.

# Examples
```jldoctest
using DistributionsInference, Distributions

row = (name = Symbol("onset.shape"), value = 2.0, prior = nothing,
    support = (0.0, Inf))
DistributionsInference.default_prior(row) ==
    truncated(Normal(2.0, 2.0); lower = 0)

# output

true
```

# See also
- [`with_priors`](@ref): assembles a full row set from this default.

## `estimated_rows`



The estimated rows of a fittable object: those with a non-`nothing` `prior`.

`estimated_rows(obj)` filters [`parameter_rows`](@ref)`(obj)` to the rows whose
`prior` field is set, in the same order. These are the free parameters the
engine estimates; a fixed row (`prior === nothing`) is excluded.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using DistributionsInference, Distributions

rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
        support = (0.0, Inf)),
    (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf))]
length(DistributionsInference.estimated_rows(rows))

# output

1
```

# See also
- [`parameter_rows`](@ref): the full row inventory this filters.

## `extra_logprior`



Additional log-prior mass that depends on the reconstructed object.

`extra_logprior(obj, reconstructed, x, state)` is the neutral extension point
for a prior term that cannot be scored per-row against `x` alone — a
hierarchical population term is the motivating case, where a pooled member's
log-density depends on the (reconstructed) population hyperparameters, not
just on its own flat coordinate. The default returns `0.0`: most fittable
objects need no such term, since an ordinary per-parameter prior is already
scored from [`parameter_rows`](@ref)`(obj)`'s `prior` column in the engine's
[`logdensity`](@ref). A type with an object-dependent prior overrides this
with its own method and gives the corresponding row(s) `prior = nothing` (see
[`parameter_rows`](@ref)).

# Arguments
- `obj`: the template fittable object.
- `reconstructed`: `obj` rebuilt at `x` (i.e. [`reconstruct_rows`](@ref)`(obj,
  x)`), the object the extra term is scored against.
- `x`: the estimated flat parameter vector `reconstructed` was built from.
- `state`: [`extra_prior_state`](@ref)`(obj)`, computed once at construction.

# Examples
```jldoctest
using DistributionsInference, Distributions

struct PooledPair
    a::Float64
    b::Float64
    mu::Float64
end

function DistributionsInference.parameter_rows(p::PooledPair)
    return [(name = :mu, value = p.mu, prior = Normal(0.0, 1.0),
            support = (-Inf, Inf)),
        (name = :a, value = p.a, prior = nothing, support = (-Inf, Inf)),
        (name = :b, value = p.b, prior = nothing, support = (-Inf, Inf))]
end

function DistributionsInference.reconstruct_rows(
        p::PooledPair, x::AbstractVector
    )
    return PooledPair(p.a, p.b, x[1])
end

# a and b share the population Normal(mu, 1): an object-dependent prior,
# scored here rather than per row.
function DistributionsInference.extra_logprior(p::PooledPair, r, x, ::Any)
    return logpdf(Normal(r.mu, 1.0), r.a) + logpdf(Normal(r.mu, 1.0), r.b)
end

round(DistributionsInference.extra_logprior(
    PooledPair(0.2, -0.1, 0.0), PooledPair(0.2, -0.1, 0.5), [0.5], nothing);
    digits = 6)

# output

-2.062877
```

# See also
- [`logdensity`](@ref): adds this term after the per-row priors.
- [`parameter_rows`](@ref): the row schema this keeps to four fields.
- [`extra_prior_state`](@ref): precomputed once, threaded in as `state`.

## `extra_prior_state`



Structure-dependent state [`extra_logprior`](@ref) needs, computed once.

`extra_prior_state(obj)` runs once, when [`to_logdensity`](@ref)
assembles a [`FitLogDensity`](@ref), and the result is threaded into every
[`extra_logprior`](@ref) call for that `obj`. The default returns `nothing`,
which suits most fittable objects since [`extra_logprior`](@ref)'s default is
a constant `0.0`.

Override this alongside [`extra_logprior`](@ref) when computing the extra term
needs a walk of `obj`'s own structure (e.g. finding which rows carry an
object-dependent prior). That walk depends only on `obj`, never on the flat
vector, so paying it here turns a per-evaluation cost into a one-off.

# Arguments
- `obj`: the template fittable object.

# Examples
```jldoctest
using DistributionsInference

struct ToyLeaf
    shape::Float64
    scale::Float64
end

DistributionsInference.extra_prior_state(ToyLeaf(2.0, 1.0)) === nothing

# output

true
```

# See also
- [`extra_logprior`](@ref): consumes this state.
- [`to_logdensity`](@ref): computes it once, at construction.

## `flat_priors`



The estimated rows' priors a [`FitLogDensity`](@ref) was assembled with.

`flat_priors(prob)` is the accessor onto `prob`'s `flat_priors` field: the
[`estimated_rows`](@ref)`(template(prob))` priors, collected once at
construction, in [`parameter_rows`](@ref) order. A row scored through
[`extra_logprior`](@ref) has a flat density on its support. An engine author
reaches it through this function rather than `prob.flat_priors` directly, for
the same reason as [`template`](@ref) — this is also the vector
[`to_constrained`](@ref)/[`to_unconstrained`](@ref) build their per-row
transform from.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using DistributionsInference, Distributions
using DistributionsInference: to_logdensity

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
prob = to_logdensity(leaf, [1.5, 2.0, 3.2])
length(DistributionsInference.flat_priors(prob))

# output

1
```

# See also
- [`template`](@ref), [`observations`](@ref): the other two accessors.
- [`to_constrained`](@ref), [`to_unconstrained`](@ref): built from this vector.

## `from_inference`



Read a fitted chain back onto the template object.

`from_inference(obj, result, reduction = nothing; draws, rng, each)`
reconstructs `obj` at the posterior draws held in `result`.
Three results share this one verb, picked by the keyword and the optional
`reduction`:

- `from_inference(obj, result)`: the equal-weight `MixtureModel`
  over the selected draws, one [`reconstruct_rows`](@ref)`(obj, x)` per draw.
  This is the Monte Carlo posterior predictive distribution and needs
  `reconstruct_rows` to return a `Distribution`, since mixing other objects has
  no meaning.
- `from_inference(obj, result, reduction)`: the plug-in point
  estimate.
  Each estimated row's selected draws are reduced by `reduction` (for example
  `mean` or `median`) and `obj` is reconstructed once at the reduced values.
  This works for any fittable object.
- `from_inference(obj, result; each = true)`: the `Vector` of every
  selected draw reconstructed, with no mixing.
  The reconstructed element need not be a `Distribution`.
  `each = true` takes no `reduction`, and passing one is an `ArgumentError`.

`result` is a dotted-name `FlexiChain`, a `VarName`-keyed chain (once
`DynamicPPL` is loaded, or `Wren` for the `VNChain` `Wren.nuts` returns), or raw
draws with no chain of their own: a `dim x ndraws` matrix or an
`ndraws`-length vector of `dim`-length vectors, built into a chain through
[`to_chain`](@ref).
Raw draws from a sampler run on a problem are read with that problem in place
of `obj`, as in `from_inference(prob, draws)`.
They are taken on its own scale, so those of
`to_logdensity(obj, data; unconstrained = true)` are mapped back first.
A raw draw outside the range of its parameter is an `ArgumentError`.
An object that estimates nothing has no draws to read, and is an
`ArgumentError`.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `result`: the chain (or raw draws) to read from.
- `reduction`: `nothing` for the mixture, or a function reducing a vector of
  draws to one value (default `nothing`).

# Keyword Arguments
- `draws`: which pooled draws to keep; see "The `draws` keyword" below.
- `each`: return the vector of every selected draw reconstructed
  (default `false`).
- `nchains`: raw-draws form only; splits the pooled columns into this many
  equal chains, chain-major (default `1`).
- `rng`: the random-number generator used when `draws` is an `Integer`
  (default `Random.default_rng()`).

An unknown keyword is an `ArgumentError` naming it and the valid set.

# The `draws` keyword

Every chain this reads pools its iterations across every chain it carries,
**chain-major**: chain 1 occupies the first `niters` pooled entries, chain 2
occupies the next `niters`, and so on.
`draws = 1:200` on a chain with 4 chains of 2000 iterations each returns 200
draws from chain 1 only.
It looks like a subsample of the whole run and is not.

- `nothing` (default): every pooled draw.
- an `AbstractRange` or `AbstractVector{<:Integer}`: exactly those pooled
  indices, in the chain-major order above.
  Every index must fall within `1:n` (`n` the pooled draw count).
  An out-of-range index (including `0` or negative: there is no
  wraparound-from-the-end indexing here) raises an `ArgumentError` naming `n`
  and the offending index.
- an `Integer` `n`: `n` draws sampled at random from the whole pooled set, so
  this, not a range, is the way to get "some draws" that span every chain.
  `0 <= n <= (the pooled draw count)`, checked the same way.

An empty selection (`draws = 0`, or an empty range or vector) is allowed with
`each = true` and returns an empty `Vector`.
The mixture and the plug-in refuse an empty selection, since a
`MixtureModel` over zero components and a reduction over an empty collection
have no sensible answer.

# Examples
```jldoctest
using DistributionsInference, Distributions
using DistributionsInference: from_inference
using FlexiChains: FlexiChain, Parameter

struct ReadbackLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::ReadbackLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(
        d::ReadbackLeaf, x::AbstractVector
    )
    return Gamma(x[1], d.scale)
end

leaf = ReadbackLeaf(2.0, 1.0)
draws = [2.1, 2.4, 2.0, 2.6]
chain = FlexiChain{Symbol}(
    4, 1, Dict(Parameter(:shape) => reshape(draws, 4, 1)))

mixture = from_inference(leaf, chain)
plugin = from_inference(leaf, chain, median)
each_draw = from_inference(leaf, chain; each = true)
(length(components(mixture)), shape(plugin), length(each_draw))

# output

(4, 2.25, 4)
```

# See also
- [`to_parameters`](@ref): the exact parameter draws, with no
  `reconstruct_rows`.
- [`to_parameter_distribution`](@ref): the joint Gaussian
  approximation to the posterior.
- [`to_chain`](@ref): the raw-draws-to-chain step.
- `from_inference(prob, values)`: the same for the answer of an optimiser.



Read an optimiser's answer back onto the template object.

`from_inference(prob, values)` rebuilds the object that `prob` was assembled
from at `values`, with [`reconstruct_rows`](@ref). `values` is on the scale that
`prob` is scored on, so what an optimiser or sampler of `prob` returns is what
to pass:

- the parameters' own scale for `to_logdensity(obj, data)`;
- the unconstrained scale for `to_logdensity(obj, data; unconstrained = true)`.
  This needs `Bijectors` loaded.

# Arguments
- `prob`: a [`FitLogDensity`](@ref) or an [`UnconstrainedLogDensity`](@ref).
- `values`: a flat vector with one entry per estimated value, for example an
  optimiser's minimiser.

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors
using DistributionsInference: from_inference, to_logdensity

struct MinimiserLeaf
    shape::Float64
    scale::Float64
end

function Distributions.logpdf(d::MinimiserLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::MinimiserLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(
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

## `logdensity`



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
using DistributionsInference, Distributions
using DistributionsInference: to_logdensity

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
prob = to_logdensity(leaf, data)
isfinite(DistributionsInference.logdensity(prob, [2.5]))

# output

true
```

# See also
- [`to_logdensity`](@ref): assemble `prob`.
- [`reconstruct_rows`](@ref): the flat vector -> concrete object hook this
  calls.

## `observations`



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
using DistributionsInference: to_logdensity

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
prob = to_logdensity(leaf, data)
DistributionsInference.observations(prob) === data

# output

true
```

# See also
- [`template`](@ref), [`flat_priors`](@ref): the other two accessors.
- [`to_logdensity`](@ref): assembles `prob`.

## `parameter_rows`



The parameter rows of a fittable object.

`parameter_rows(obj)` returns an iterable of rows, one per parameter of `obj`,
each a `NamedTuple` with fields:

- `name`: a `Symbol` identifying the parameter (a dotted path for a nested
  parameter, e.g. `Symbol("onset.shape")`).
- `value`: the parameter's current value, a number or an array of any shape.
- `prior`: the attached prior if the parameter is estimated, or `nothing` if it
  is fixed at `value`. It is a distribution of the same size as `value`: a
  univariate one for a number, and one distribution over the whole array for an
  array. `product_distribution(priors)` gives each element its own prior.
- `support`: the `(lower, upper)` bounds of the parameter's admissible domain,
  or of every element of an array. It is `nothing` when they are not known.
  An estimated value outside them scores `-Inf`.

An array takes one entry of the flat vector per element, in column-major
order.

A parameter estimated under an object-dependent prior (e.g. a hierarchical
population term whose log-density depends on other reconstructed parameters,
not on `value` alone) also carries `prior = nothing` at the row level — the
same as a fixed parameter — and is scored instead through
[`extra_logprior`](@ref). This keeps the row schema to exactly these four
fields for every parameter kind. A type with such rows must give its own
[`estimated_rows`](@ref) method, because the default treats `prior === nothing`
as fixed.

Every fittable object implements this with its own method;
[`estimated_rows`](@ref) and [`to_logdensity`](@ref) are built on it. A bare
`AbstractVector` of already-built rows is its own `parameter_rows`, so a literal
row list can stand in for a fittable object without a wrapping type.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using DistributionsInference, Distributions

rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
        support = (0.0, Inf)),
    (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf))]
parameter_rows(rows) === rows

# output

true
```

# See also
- [`estimated_rows`](@ref): the subset with an attached prior.
- [`reconstruct_rows`](@ref): the companion hook, flat vector -> concrete
  object.



Parameter rows for a standard `Distributions.jl` family, every parameter
estimated under a default prior.

`parameter_rows(d)` for a `Normal`, `LogNormal`, `Gamma`, `Weibull`,
`Exponential`, `Beta`, `NegativeBinomial`, `Poisson` or `Uniform` returns one
row per scalar parameter, named after the family's own fields with Greek
letters spelt in Latin (`Gamma` is `:alpha` and `:theta`, `Normal` is `:mu` and
`:sigma`, `Exponential` is `:theta`). Each row's `support` is the parameter's
own admissible domain and its `prior` is [`default_prior`](@ref), so a
distribution is fittable as it stands. Use [`with_priors`](@ref) to override a
prior, and [`reconstruct_rows`](@ref) to rebuild the family from a flat vector.

A family not listed here, or a distribution built from others, opts in by
implementing `parameter_rows` and `reconstruct_rows` itself.

# Arguments
- `d`: a distribution of one of the families above.

# Examples
```jldoctest
using DistributionsInference, Distributions

rows = parameter_rows(Gamma(2.0, 1.0))
[row.name for row in rows]

# output

2-element Vector{Symbol}:
 :alpha
 :theta
```

# See also
- [`with_priors`](@ref): override the default priors.
- [`reconstruct_rows`](@ref): rebuild the distribution from a flat vector.

## `reconstruct_rows`



Reconstruct a concrete fittable object from an estimated flat parameter
vector.

`reconstruct_rows(obj, x)` returns a new object of the same kind as `obj` with
each estimated parameter (an [`estimated_rows`](@ref)`(obj)` row, in
[`parameter_rows`](@ref) order) taken from `x`, and every fixed parameter held
at its value in `obj`. `x` has one entry for each estimated number and for each
element of an estimated array. It is empty when `obj` estimates nothing, in
which case `reconstruct_rows(obj, x) == obj`.

This is the companion hook every fittable object implements with its own
method, alongside [`parameter_rows`](@ref). An object with no method here is
passed to `ComposedDistributions.reconstruct`, which covers composed trees and
the standard families.
This uses this package's row layout ([`parameter_rows`](@ref) order), which
differs from the layout of `ComposedDistributions.reconstruct`.
The engine's [`logdensity`](@ref) calls it once per evaluation to score the
observations against the object collapsed at `x`.

An estimated field's type must stay generic (e.g. `shape::S`, not
`shape::Float64`): a gradient-based sampler threads a tracer number (a
`ForwardDiff.Dual`, a `ReverseDiff.TrackedReal`, ...) through `x`, and a
concrete field rejects it with an opaque `MethodError` from inside `obj`'s own
constructor. Both call sites (`logdensity` and the `DynamicPPL` extension's
turing model) guard this ahead of time with a named `ArgumentError` instead.
A `Union`-typed field (e.g. `Union{Float64, Missing}`) passes that guard but
cannot hold a tracer either.

# Arguments
- `obj`: the fittable object whose structure is rebuilt.
- `x`: an estimated flat vector with one entry per estimated value.

# Examples
```jldoctest
using DistributionsInference, Distributions

struct DemoLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::DemoLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(d::DemoLeaf, x::AbstractVector)
    return DemoLeaf(x[1], d.scale)
end

rebuilt = DistributionsInference.reconstruct_rows(DemoLeaf(2.0, 1.0), [3.5])
(rebuilt.shape, rebuilt.scale)

# output

(3.5, 1.0)
```

# See also
- [`parameter_rows`](@ref): the row inventory whose order fixes `x`'s layout.
- [`to_logdensity`](@ref): the engine assembler built on
  `reconstruct_rows`.

## `template`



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
using DistributionsInference: to_logdensity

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
prob = to_logdensity(leaf, [1.5, 2.0, 3.2])
DistributionsInference.template(prob) === leaf

# output

true
```

# See also
- [`observations`](@ref), [`flat_priors`](@ref): the other two accessors.
- [`to_logdensity`](@ref): assembles `prob`.

## `to_chain`



Build a dotted-name `FlexiChain` from raw sampler draws.

`to_chain(obj, draws; nchains = 1)` keys `draws` by
[`estimated_rows`](@ref)`(obj)`'s dotted `name`s (in [`parameter_rows`](@ref)
order), so the result reads back onto `obj` with
[`from_inference`](@ref).
`draws` is accepted in either raw shape a `LogDensityProblems`-compatible
sampler hands back: a `dim x niter` matrix, or a `niter`-length vector of
`dim`-length vectors, where `dim` is the number of estimated values. An
object estimating nothing (`dim == 0`) still needs `draws` to carry the draw
count — pass a `(0, niter)` matrix or a `niter`-length vector of empty
vectors.
A problem in place of `obj` takes draws on its own scale; see
[`from_inference`](@ref).

`nchains` splits the pooled `niter` draws into that many equal chains,
chain-major: the first `niter / nchains` columns are chain 1, the next
`niter / nchains` are chain 2, and so on. `niter` must be an exact multiple
of `nchains`, checked here — this is the one place that can catch a chain
count and a draw count silently disagreeing. Default `nchains = 1`
treats every column as one chain.

`public`, not exported: an ordinary caller reaches
[`from_inference`](@ref)
directly on raw draws instead, which build this internally. This function is
for an engine author whose sampler hands back raw draws rather than a chain
of its own (e.g. a `LogDensityProblems`-driven sampler) and needs a
`FlexiChain` keyed by the estimated rows' names.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `draws`: the raw draws, `dim x niter` or a `niter`-vector of `dim`-vectors.

# Keyword Arguments
- `nchains`: the number of chains the pooled columns split into, chain-major
  (default `1`).

# Examples
```jldoctest
using DistributionsInference, Distributions
using FlexiChains: FlexiChains

struct ChainLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::ChainLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = ChainLeaf(2.0, 1.0)
draws = reshape([2.1, 2.4, 2.0, 2.6], 1, 4)
chain = DistributionsInference.to_chain(leaf, draws)
FlexiChains.has_parameter(chain, :shape)

# output

true
```

# See also
- [`from_inference`](@ref): the Monte Carlo posterior predictive
  over a chain (or these raw draws directly).
- [`to_parameters`](@ref): the parameters read off the chain.

## `to_constrained`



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
lives in the `DistributionsInferenceBijectorsExt` extension.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref) or
  [`UnconstrainedLogDensity`](@ref).
- `z`: an unconstrained flat vector, one entry per estimated value.

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors
using DistributionsInference: to_logdensity

struct ConstrainedLeaf
    shape::Float64
    scale::Float64
end

function Distributions.logpdf(d::ConstrainedLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::ConstrainedLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(
        d::ConstrainedLeaf, x::AbstractVector
    )
    return ConstrainedLeaf(x[1], d.scale)
end

leaf = ConstrainedLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]
prob = to_logdensity(leaf, data)
# An unconstrained draw maps to the constrained (positive) shape plus a
# log-Jacobian.
x, logjac = DistributionsInference.to_constrained(prob, [0.0])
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

## `to_logdensity`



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

A conditionally available exact likelihood is a `loglik` the caller writes and
passes in, not a helper this package adds. Choose between the exact and
approximate branch with an explicit predicate or by dispatch.
Catching an exception from the exact path would hide a bug in it.
Where the exact form does not apply, throw an error that names the reason.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records. Build a new problem for new data, because a
  change to `data` afterwards may have no effect.

# Keyword Arguments
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`).
- `unconstrained`: when `true`, return an [`UnconstrainedLogDensity`](@ref)
  whose flat vector lives on the unconstrained scale and whose
  [`logdensity`](@ref) carries the transform's log-Jacobian, ready for an
  optimiser or a sampler that wants an unconstrained target (default `false`).
  This needs `Bijectors` loaded.

An unknown keyword is an `ArgumentError` naming it and the valid set.
An object that estimates nothing is an `ArgumentError` too. Read
[`parameter_rows`](@ref) to see which rows are fixed.

# Examples
```jldoctest
using DistributionsInference, Distributions, LogDensityProblems
using DistributionsInference: to_logdensity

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
prob = to_logdensity(leaf, data)
LogDensityProblems.dimension(prob)

# output

1
```

A conditionally exact likelihood, chosen by predicate and passed straight in
as `loglik`:

```jldoctest
using DistributionsInference, Distributions, LogDensityProblems
using DistributionsInference: to_logdensity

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
            "no exact likelihood for ToyLeaf2: <named structural reason>"))
    end
end

# Decide by an explicit predicate, with an error when it does not apply.
leaf2 = ToyLeaf2(2.0, 1.0)
data2 = [1.5, 2.0, 3.2]
prob2 = to_logdensity(leaf2, data2; loglik = chosen_loglik)
LogDensityProblems.dimension(prob2)

# output

1
```

# See also
- [`logdensity`](@ref): evaluate the assembled spec on a flat vector.
- [`parameter_rows`](@ref), [`reconstruct_rows`](@ref): the fit protocol this
  reads.

## `to_parameter_distribution`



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
- `rng`: used when `draws` is an `Integer` (default `Random.default_rng()`).

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors
using DistributionsInference: to_parameter_distribution
using FlexiChains: FlexiChain, Parameter

struct MeldLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::MeldLeaf)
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

## `to_parameters`



Exact posterior draws, keyed by an object's dotted parameter names.

`to_parameters(obj, chain; draws = nothing)` reads `chain` (pooled
across every chain it carries, exactly as [`from_inference`](@ref)
does) and returns a `NamedTuple` keyed by [`estimated_rows`](@ref)`(obj)`'s
dotted `name`s, one entry per row, each an exact vector of that row's
selected draws.
There is no summary and no [`reconstruct_rows`](@ref): the values are read
straight off `chain`.
[`from_inference`](@ref) needs `reconstruct_rows(obj, x)` to run
before its result is any use, so it does not hand back the parameter draws
themselves.

A `NamedTuple` of equal-length vectors already satisfies the Tables.jl
column-table interface structurally (every column an `AbstractVector`, every
column the same length), so `DataFrame(result)` (or any other Tables.jl
consumer) works with **no Tables.jl dependency** on this package's part.
The interface is the promise, not a wrapper type this package defines.

`chain` also accepts raw draws with no chain of their own, for `obj` or for a
problem in its place; see [`from_inference`](@ref) for the accepted forms and
the `nchains` keyword.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `chain`: the chain (or raw draws) to read from.

# Keyword Arguments
- `draws`: which pooled draws to keep; see
  [`from_inference`](@ref) for the four accepted forms and the
  chain-major pooling caveat.
- `nchains`: raw-draws form only (default `1`).
- `rng`: used when `draws` is an `Integer` (default `Random.default_rng()`).

An object that estimates nothing ([`estimated_rows`](@ref)`(obj)` empty) has
no draws to read, and is an `ArgumentError`.
Two estimated rows sharing a dotted `name` are refused with an `ArgumentError`
naming the duplicate.

# Examples
```jldoctest
using DistributionsInference, Distributions
using DistributionsInference: to_parameters
using FlexiChains: FlexiChain, Parameter

struct ParameterLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::ParameterLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = ParameterLeaf(2.0, 1.0)
draws = [2.1, 2.4, 2.0, 2.6]
chain = FlexiChain{Symbol}(
    4, 1, Dict(Parameter(:shape) => reshape(draws, 4, 1)))
to_parameters(leaf, chain)

# output

(shape = [2.1, 2.4, 2.0, 2.6],)
```

# See also
- [`to_parameter_distribution`](@ref): the joint Gaussian
  approximation fitted to these same draws, on the unconstrained scale.
- [`from_inference`](@ref): the reconstructed-object analogue of
  this function.

## `to_turing`



A DynamicPPL model over a fittable object's estimated parameters.

`to_turing(obj, data)` returns a `DynamicPPL`/`Turing` model whose
free parameters are the estimated parameters of `obj`: one `~` site per
[`estimated_rows`](@ref)`(obj)` row, the same flat parameters
[`to_logdensity`](@ref) exposes.
It returns the model only.
Sample it with `Turing`'s own tools, for example
`sample(to_turing(obj, data), NUTS(), 1000; chain_type =
FlexiChain{VarName})`.
Pass `chain_type = FlexiChain{VarName}` with `DynamicPPL`'s `VarName` for
[`from_inference`](@ref) to read the chain back.

It wraps [`to_logdensity`](@ref): each
estimated row is a named `~` site sampled from its own `prior`, and the data
likelihood plus [`extra_logprior`](@ref) are added with
`DynamicPPL.@addlogprob!` from [`reconstruct_rows`](@ref)`(obj, θ)`
scored by `loglik`.
The model's total log-density equals
[`logdensity`](@ref)`(to_logdensity(obj, data), x)` at the
corresponding constrained `x`.

The `~` sites are named to match [`from_inference`](@ref) exactly:
an estimated row's dotted `name` (e.g. `Symbol("onset.shape")`) becomes the
`VarName` `<prefix>.onset.shape`, so the chain `sample` returns reads back
through [`from_inference`](@ref) and
[`to_parameters`](@ref) unchanged.

An estimated row with no prior of its own (`prior === nothing`, scored through
[`extra_logprior`](@ref)) is a `~` site with a flat density on its `support`.
Drawing such a site from the prior alone gives a start point, not a prior draw.
An object that estimates nothing is an `ArgumentError`.
An unknown keyword is an `ArgumentError` naming it and the valid set.

A gradient-based sampler (e.g. `NUTS`) evaluates [`reconstruct_rows`](@ref) at a
`ForwardDiff.Dual`-valued flat vector, so each estimated field of `obj`'s type
must be generically typed.
A field concretely typed `Float64` errors under `NUTS`.

This method is available only when `DynamicPPL` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.

# Keyword Arguments
- `prefix`: the outer submodel variable name the sites are namespaced under
  (default `:d`), matching the readback prefix.
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`), the same
  default [`to_logdensity`](@ref) uses.

# Examples
```julia
using DistributionsInference, Distributions, DynamicPPL, Turing, Random
using DistributionsInference: from_inference, to_turing
using FlexiChains: FlexiChain

struct TuringGammaLeaf{S <: Real}
    shape::S
    scale::Float64
end

function Distributions.logpdf(d::TuringGammaLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::TuringGammaLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(
        d::TuringGammaLeaf, x::AbstractVector
    )
    return TuringGammaLeaf(x[1], d.scale)
end

leaf = TuringGammaLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]

Random.seed!(1)
chain = sample(to_turing(leaf, data), NUTS(), 200;
    chain_type = FlexiChain{VarName}, progress = false)
fitted = from_inference(leaf, chain, mean)
fitted.scale  # the fixed parameter, untouched
```

# See also
- [`to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`from_inference`](@ref): read a sampled chain back onto `obj`.
- [`parameter_rows`](@ref) / [`reconstruct_rows`](@ref): the fit protocol this
  reads.

## `to_unconstrained`



Map constrained estimated parameters to the unconstrained scale.

`to_unconstrained(prob, x)` is the forward direction of
[`to_constrained`](@ref): the unconstrained vector `z` whose constrained image
is `x`, built per row from [`FitLogDensity`](@ref)'s stored `flat_priors` (each
estimated row's `Bijectors.bijector(prior)`). No log-Jacobian comes back, since
the value of the transform is what a caller wants here — most often a starting
point for an optimiser at the parameter values the template already carries,
rather than an arbitrary zero.

This has no method until `Bijectors` is loaded; the prior-driven transform
lives in the `DistributionsInferenceBijectorsExt` extension.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).
- `x`: a constrained estimated flat vector, one entry per estimated value.

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors
using DistributionsInference: to_logdensity

struct UnconstrainedLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::UnconstrainedLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = UnconstrainedLeaf(2.0, 1.0)
prob = to_logdensity(leaf, [1.5, 2.0, 3.2])
# The positive shape maps onto the whole real line.
round.(DistributionsInference.to_unconstrained(prob, [2.0]); digits = 6)

# output

1-element Vector{Float64}:
 0.693147
```

# See also
- [`to_constrained`](@ref): the inverse, plus its log-Jacobian.
- [`from_inference`](@ref): from an optimiser's answer back to an object.



The unconstrained start point at the template's own parameter values.

`to_unconstrained(prob)` is [`to_unconstrained`](@ref)`(prob, x)` at the
estimated values the template object already carries, in
[`estimated_rows`](@ref) order.
It is the natural start point for an optimiser: no vector to write by hand, and
every value is one the object was built with.
`prob` is a [`FitLogDensity`](@ref) or the [`UnconstrainedLogDensity`](@ref)
from `to_logdensity(obj, data; unconstrained = true)`.

A template value on the boundary of its prior's support (a zero rate, a zero or
one probability) has no unconstrained image, and Bijectors raises its own error
for it.

This has no method until `Bijectors` is loaded.

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors
using DistributionsInference: to_logdensity

struct StartLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::StartLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

prob = to_logdensity(StartLeaf(2.0, 1.0), [1.5, 2.0])
round.(DistributionsInference.to_unconstrained(prob); digits = 6)

# output

1-element Vector{Float64}:
 0.693147
```

## `to_wren`



A `Wren` model over a fittable object's estimated parameters.

`to_wren(obj, data; loglik)` returns a `WrenCore.Model` whose sole
stochastic parameter block `θ` draws one coordinate per
[`estimated_rows`](@ref)`(obj)` row from a `NamedTuple` product prior,
reconstructs `obj`, and adds [`extra_logprior`](@ref) plus `loglik` via
`Wren.@addloglikelihood`.
Its total `logjoint` matches
[`logdensity`](@ref)`(to_logdensity(obj, data), x)` at the
corresponding constrained `x`.
It returns the model only.
Sample it with `Wren`'s own tools, for example
`Wren.nuts(rng, model, niters, nchains; adtype = AutoForwardDiff())`, which
returns a `VNChain`.
`Wren.nuts` defaults to a reverse-mode Enzyme `adtype`, so pass `adtype`
explicitly unless that backend is loaded.

[`from_inference`](@ref), [`to_parameters`](@ref) and
(with `Bijectors`) [`to_parameter_distribution`](@ref) accept the
`VNChain` directly by mapping `θ`'s named fields back onto `obj`'s dotted
names.

An estimated row with no prior of its own (`prior === nothing`, scored through
[`extra_logprior`](@ref)) has a flat density on its `support`.
Drawing it from the prior alone gives a start point, not a prior draw.
An object that estimates nothing is an `ArgumentError`.
An unknown keyword is an `ArgumentError` naming it and the valid set.

Because `Wren.nuts` evaluates `reconstruct_rows` under automatic
differentiation, each estimated field of `obj`'s type must be generically typed
(`<: Real`).

The parameter block is always named `θ`, so unlike
[`to_turing`](@ref) there is no `prefix` keyword.
This method is available only when `Wren` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.

# Keyword Arguments
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`).

# Examples
```jldoctest
using DistributionsInference, Distributions, Wren, ForwardDiff, Random
using DistributionsInference: from_inference, to_wren

struct WrenGammaLeaf{S <: Real}
    shape::S
    scale::Float64
end

function Distributions.logpdf(d::WrenGammaLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::WrenGammaLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct_rows(
        d::WrenGammaLeaf, x::AbstractVector
    )
    return WrenGammaLeaf(x[1], d.scale)
end

leaf = WrenGammaLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]

model = to_wren(leaf, data)
chain = Wren.nuts(Random.Xoshiro(1), model, 50, 1;
    adtype = Wren.AutoForwardDiff(), progress = false)
fitted = from_inference(leaf, chain, mean)
fitted.scale

# output

1.0
```

# See also
- [`to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`to_turing`](@ref): the `DynamicPPL` alternative.
- [`from_inference`](@ref) / [`to_parameters`](@ref):
  read a sampled chain back onto `obj`.

## `with_priors`



A fittable wrapper that overrides some priors of an object.

`with_priors(obj; priors)` returns a `WithPriors`: it carries `obj`'s
[`parameter_rows`](@ref) with the `priors` overrides applied, and its
[`reconstruct_rows`](@ref) is `obj`'s own, so a fitted result is `obj`'s own
kind of object (a `Gamma` stays a `Gamma`). The wrapper is passed to every verb
in place of `obj`: [`to_logdensity`](@ref),
[`to_turing`](@ref), [`to_wren`](@ref),
[`from_inference`](@ref).

An override keys a row's dotted `name` and replaces that row's prior. It can
only act on a row `obj` already estimates, because `obj`'s `reconstruct_rows`
reads exactly the estimated rows: naming a row `obj` holds fixed (for example
the thinning probability `p` of a `thin` layer, whose `prior` is `nothing`) or a
name `obj` does not have is an `ArgumentError`. A fixed row is estimated by
giving `obj` itself a prior for it, for example with `uncertain` on a composed
tree.

A bare row vector is its own object ([`parameter_rows`](@ref)`(rows) ===
rows`), so `with_priors(rows; priors, default)` returns a row vector of the
same shape with every row's `prior` filled instead: an override for that row's
`name`, else the row's own `prior` if set, else `default(row)` (support-derived,
[`default_prior`](@ref) unless another function is given; `default = nothing`
refuses to invent one).

# Arguments
- `obj`: the fittable object, or a bare row vector.

# Keyword Arguments
- `priors`: per-parameter overrides, an `AbstractDict{Symbol}` keyed by a
  row's dotted `name` (default: empty).
- `default`: row vectors only; a function `row -> prior` for rows not
  overridden and not already carrying a `prior` (default:
  [`default_prior`](@ref)).

# Examples
```jldoctest
using DistributionsInference, Distributions

template = with_priors(
    Gamma(2.0, 2.0); priors = Dict(:alpha => LogNormal(log(2.5), 0.3))
)
fitted = DistributionsInference.reconstruct_rows(template, [3.0, 1.5])
(fitted isa Gamma, fitted.α, fitted.θ)

# output

(true, 3.0, 1.5)
```

# See also
- [`default_prior`](@ref): the support-derived per-row default.
- [`parameter_rows`](@ref): the row inventory read and replaced.
