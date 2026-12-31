# Public API — InferenceAdapters.jl

    InferenceAdapters

Fit a delay, a time series or any other EpiAware model with Turing, Wren or an
optimiser, and read the result back as the same kind of model.

A distribution names its own parameters (`parameter_rows`) and rebuilds itself
from a flat vector of them (`reconstruct_rows`). This package turns that
protocol into a `LogDensityProblems` log-density (`to_logdensity`,
with `unconstrained = true` for the unconstrained scale) and reads fitted draws
back onto the distribution (`from_inference`, and
`to_parameters` for the draws themselves). Default priors come from
`default_prior`, and `uncertain` says which parameters are unknown.

Extensions add the rest. `Bijectors` provides the unconstrained transform
(`to_constrained`, `to_unconstrained`) and
`to_parameter_distribution`, the joint posterior as one law that can be
the prior of another fit. `DynamicPPL` (`to_turing`)
and `Wren` (`to_wren`) return models for their samplers, with a
`VarName`-keyed readback. `ModifiedDistributions`, `CensoredDistributions`,
`ConvolvedDistributions` and `LoweredDistributions` make those types fittable
on their own, `ComposedDistributions` makes its trees fittable, and
`FlexiChains` reads a chain back.

Sampling and optimising are left to each package's own tools.

# Examples
```jldoctest
using InferenceAdapters, Distributions

[row.name for row in parameter_rows(Gamma(2.0, 1.0))]

# output

2-element Vector{Symbol}:
 :alpha
 :theta
```

## `@uncertain`



Say which parameters are unknown, each with its prior, and which are known.

`name ~ prior` marks an unknown and `name = value` a known number.
There are two forms, and each writes a call of [`uncertain`](@ref).

- Where an object is built, among the arguments of a call:
  `@uncertain Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)`.
  It works in every call inside the expression, so also in a whole tree.
- For an object that is there already, with a block, which gives a changed copy.
  One line can go without the block, as in
  `@uncertain model.delay.sigma ~ Exponential(0.5)`.

In a call with named arguments only, an argument can bring its own unknowns, as
a formula does with the priors of its coefficients, and then needs no `~`.
[`priors`](@ref) of the result lists every unknown by name.

A name in a block is written as in a formula: `week`, `age` for all its levels
and `age["Old"]` for one, `age["Old"] & sex["M"]`, `log(x)`, and `place.σ`
for a parameter of a group.
What is in the brackets is ordinary code.
`(mu, sigma) ~ law` is a joint prior.
What is known is a number, so `mu = Normal()` is an error for a parameter.

# Arguments
- `x`: the object, or an expression that builds one.
- `block`: a line for each setting.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, priors

delay = @uncertain Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
model = @uncertain (; delay, seed = 10.0) begin
    delay.theta ~ Exponential(1.0)
    seed ~ LogNormal(2.0, 1.0)
end
priors(model)

# output

delay.alpha ~ LogNormal(0.7, 0.2)
delay.theta ~ Exponential(1.0)
seed ~ LogNormal(2.0, 1.0)
```

# See also
- [`uncertain`](@ref): the function.
- [`priors`](@ref): lists the result.

## `Cell`



An interaction of terms, as `age["Old"] & sex["M"]` in a path.

# Fields
- `parts`: its terms, each a `Symbol`, a [`Level`](@ref) or the text of a call.
  Their order does not matter.

## `DefaultPrior`



A prior that nobody chose, which a list of priors marks as a default.

# Fields
- `law`: the prior, which [`prior_law`](@ref) gives.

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

## `Known`



A distribution that a line of [`@uncertain`](@ref) gives with `=`.

`onset = Gamma(2.0, 1.0)` is `(:onset,) => Known(Gamma(2.0, 1.0))` and
`onset ~ Gamma(2.0, 1.0)` is `(:onset,) => Gamma(2.0, 1.0)`.
A type with places for whole distributions needs to tell the two apart in its
method of [`uncertain`](@ref); for a parameter the first is an error.

# Fields
- `value`: the distribution.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, uncertain

struct Pathway end
InferenceAdapters.uncertain(::Pathway, lines::Pair...) = lines
@uncertain Pathway() begin
    onset = Gamma(2.0, 1.0)
    share ~ Beta(3.0, 7.0)
end

# output

((:onset,) => Gamma(2.0, 1.0), (:share,) => Beta(3.0, 7.0))
```

## `Level`



One level of a term, as `age["Old"]` in a path.

# Fields
- `name`: the term.
- `level`: the level, compared with `isequal`.

## `ParameterDistribution`



A joint law over the parameters of a fitted object, on their own scale.

[`to_parameter_distribution`](@ref) makes one.
It is a normal distribution on the unconstrained scale, brought back to the
range of each parameter.
`rand` gives a vector in range and `logpdf` includes the slope of the change of
scale.
It has no `mean`, as there is no simple formula for one; take it from draws.

# Fields
- `normal`: the normal distribution on the unconstrained scale.
- `scale`: a problem over the same parameters with no priors and no data, which
  holds their names, their ranges and the change of scale.
- `ndraws`: the number of draws it was fitted to.

## `Priors`



The unknowns of an object with their priors, and its known values.

[`priors`](@ref) makes one, and it prints a line for each value.
`p.place.σ` and `p.age["Old"]` give one setting, a distribution or a number.

# Fields
- `entries`: the path and setting of each value, and how many values it is.
- `joint`: the joint priors with their names.
- `at`: the path of this within the whole, as `(:place,)` for `p.place`.
- `changes`: what Accessors has set, as pairs for [`uncertain`](@ref).

## `Uncertain`



A distribution some of whose parameters are unknown, each with a prior.

[`uncertain`](@ref) and [`@uncertain`](@ref) make one from a distribution.
A draw from it draws the unknown parameters first.
It has no density, distribution function, quantile or moment, as those need a
value for every parameter; a fit gives them one.
It prints as it is written with [`@uncertain`](@ref).

# Fields
- `template`: the distribution, with every value that is known. The unknown ones
  have the value that a fit starts from. It is a number where that is all there
  is, as in `uncertain(10.0, law)`.
- `specs`: a `NamedTuple` with the prior of each unknown parameter, in the order
  that `template` has them.
- `places`: how a flat vector fills the template. `nothing` matches the unknown
  values to the parameters of a plain family, and `_ByRows()` to the rows of the
  template. Otherwise it has the value of every row, and where each unknown one
  is among them.

## `UnconstrainedLogDensity`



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

## `default_loglik`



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

## `default_prior`



Pick a default prior for one `parameter_rows` row, brms-style.

`default_prior(row)` is what [`uncertain`](@ref) gives a parameter when it is
not told which ones are unknown. `row` is a [`parameter_rows`](@ref)-shaped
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
using InferenceAdapters, Distributions

row = (name = Symbol("onset.shape"), value = 2.0, prior = nothing,
    support = (0.0, Inf))
InferenceAdapters.default_prior(row) ==
    truncated(Normal(2.0, 2.0); lower = 0)

# output

true
```

# See also
- [`uncertain`](@ref): with no names, gives this to every parameter.

## `draw_priors`



An object with one draw of its priors in place of its unknowns.

`draw_priors(rng, obj)` draws every unknown once and returns what a fit gives
for those numbers, as [`reconstruct_rows`](@ref) does.
A joint prior is drawn once for all of its values.
For `n` draws from one set of numbers write `rand(rng, draw_priors(rng, d), n)`,
as `rand(rng, d, n)` of an uncertain distribution draws new ones each time.

Add a method for a type whose own model gives some values their prior, such as
the members of a group.

# Arguments
- `rng`: the random number generator, which can be left out.
- `obj`: the object, with unknowns.

# Examples
```jldoctest
using InferenceAdapters, Distributions, Random
using InferenceAdapters: draw_priors, uncertain

delay = uncertain(LogNormal, :mu => Normal(1.5, 0.5); sigma = 0.4)
draw_priors(Xoshiro(1), delay).σ

# output

0.4
```

## `estimated_rows`



The estimated rows of a fittable object: those with a non-`nothing` `prior`.

`estimated_rows(obj)` filters [`parameter_rows`](@ref)`(obj)` to the rows whose
`prior` field is set, in the same order. These are the free parameters the
engine estimates; a fixed row (`prior === nothing`) is excluded.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using InferenceAdapters, Distributions

rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
        support = (0.0, Inf)),
    (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf))]
length(InferenceAdapters.estimated_rows(rows))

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
using InferenceAdapters, Distributions

struct PooledPair
    a::Float64
    b::Float64
    mu::Float64
end

function InferenceAdapters.parameter_rows(p::PooledPair)
    return [(name = :mu, value = p.mu, prior = Normal(0.0, 1.0),
            support = (-Inf, Inf)),
        (name = :a, value = p.a, prior = nothing, support = (-Inf, Inf)),
        (name = :b, value = p.b, prior = nothing, support = (-Inf, Inf))]
end

function InferenceAdapters.reconstruct_rows(
        p::PooledPair, x::AbstractVector
    )
    return PooledPair(p.a, p.b, x[1])
end

# a and b share the population Normal(mu, 1): an object-dependent prior,
# scored here rather than per row.
function InferenceAdapters.extra_logprior(p::PooledPair, r, x, ::Any)
    return logpdf(Normal(r.mu, 1.0), r.a) + logpdf(Normal(r.mu, 1.0), r.b)
end

round(InferenceAdapters.extra_logprior(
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
using InferenceAdapters

struct ToyLeaf
    shape::Float64
    scale::Float64
end

InferenceAdapters.extra_prior_state(ToyLeaf(2.0, 1.0)) === nothing

# output

true
```

# See also
- [`extra_logprior`](@ref): consumes this state.
- [`to_logdensity`](@ref): computes it once, at construction.

## `flat_priors`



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

delay = InferenceAdapters.@uncertain Gamma(
    alpha ~ LogNormal(0.0, 1.0), theta = 1.0
)
prob = to_logdensity(delay, [1.5, 2.0, 3.2])
flat_priors(prob) == [LogNormal(0.0, 1.0)]

# output

true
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
The chain of a larger model is read for the parameters of `obj` alone, whatever
name they are under.
Where several parts have the same parameters, `prefix` chooses one.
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
- `prefix`: `VarName`-keyed chains only; the name `obj` has in a larger model,
  as `:delay` for `delay.shape` (default: the only one that fits).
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
using InferenceAdapters, Distributions
using InferenceAdapters: from_inference
using FlexiChains: FlexiChain, Parameter

struct ReadbackLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::ReadbackLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(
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
- [`to_parameter_distribution`](@ref): the joint posterior as one
  law, to pass on to another fit.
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

Values at which the log density is `-Inf` or `NaN` are not a fit, so they are an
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

## `is_prior`



Whether something can be the prior of one unknown number.

It is `true` for a univariate distribution.
A package adds a method for a spec of its own, such as a pool that several
parameters share.

# Arguments
- `x`: what is given as a prior.

# Examples
```jldoctest
using InferenceAdapters, Distributions

InferenceAdapters.is_prior(Normal()), InferenceAdapters.is_prior(1.0)

# output

(true, false)
```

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

## `model_priors`



The estimated parameters whose prior is part of the model.

`model_priors(obj)` returns their names, as a vector of `Symbol`s.
The effects of a group and the steps of a random walk are such parameters: their
prior says how they vary, and the likelihood alone cannot place them.
[`to_logdensity`](@ref) refuses to leave the priors out for an object with any.
[`priors`](@ref) does not list them and [`uncertain`](@ref) does not change
them, unless their row has `default = false`, which says that the user chose the
prior.

An object which has not said is taken as having none, so a type with such
parameters needs a method of its own.
The exception is a type with a method of [`extra_logprior`](@ref).
Its answer is the estimated rows with no prior of their own, or all of them if
each has one, because that term may be part of the model.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: model_priors

# Daily changes with a spread that is fitted.
struct Walk
    spread::Float64
    steps::Vector{Float64}
end
InferenceAdapters.parameter_rows(w::Walk) = [
    (name = :spread, value = w.spread, prior = LogNormal(-1.0, 1.0),
        support = (0.0, Inf)),
    (name = :steps, value = w.steps, prior = Normal(), support = (-Inf, Inf)),
]
InferenceAdapters.model_priors(::Walk) = [:steps]

model_priors(Walk(0.1, zeros(7))), model_priors(Gamma(2.0, 1.0))

# output

([:steps], Symbol[])
```

# See also
- [`parameter_rows`](@ref): the rows these names belong to.
- [`extra_logprior`](@ref): a prior that depends on other parameters.

## `named_rows`



The parameters of an object as a user names them, each with its prior or value.

`named_rows(obj)` returns rows as [`parameter_rows`](@ref) does, but a number in
`prior` says that the parameter is known.
For an array, `prior` can be an array too, with a law or a number for each
value.
A row can have a field `default`, `true` where nobody chose its prior, and a
field `together`, `true` where its values have one prior between them, such as
probabilities that add to one.
A field `usual` is the prior that a value gets where [`uncertain`](@ref) is
given no names, instead of its [`default_prior`](@ref).
A field `fixed`, `true`, says that [`uncertain`](@ref) cannot change it.
`missing` in `prior` is something that is not given yet, which a fit refuses.
The default is the [`parameter_rows`](@ref) of `obj`, with what it does not
estimate as fixed.
Add a method where a fit works on other rows than the ones a user names, or
where some numbers are known.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: named_rows, uncertain

delay = uncertain(Gamma, :alpha => LogNormal(0.7, 0.2); theta = 1.0)
[row.name => row.prior for row in named_rows(delay)]

# output

2-element Vector{Pair{Symbol}}:
 :alpha => LogNormal(0.7, 0.2)
 :theta => 1.0
```

# See also
- [`with_named_rows`](@ref): the other way.

## `observations`



The observed data a [`FitLogDensity`](@ref) scores against.

These are the records each [`logdensity`](@ref) call scores.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: observations, to_logdensity, uncertain

data = [1.5, 2.0, 3.2]
prob = to_logdensity(uncertain(Gamma(2.0, 1.0)), data)
observations(prob) === data

# output

true
```

# See also
- [`template`](@ref), [`flat_priors`](@ref): the other two accessors.
- [`to_logdensity`](@ref): assembles `prob`.

## `param_names`


The names of the parameters of a law, in the order of `params`.

They are the first fields of the law, with Greek letters spelt in Latin.
Where the fields do not line up with `params`, the names are `:param_1`,
`:param_2` and so on.
A type of your own can say what its parameters are called:

```julia
InferenceAdapters.param_names(::MyDelay) = (:mean, :sd)
```

A wrapper, such as a truncated law, has the names of what is inside it.

# Arguments
- `d`: the law.

# Examples
```jldoctest
using InferenceAdapters, Distributions

InferenceAdapters.param_names(Gamma(2.0, 1.0))

# output

(:alpha, :theta)
```

# See also
- [`param_supports`](@ref): the ranges of the same parameters.
- [`rebuild_leaf`](@ref): the law with other values for them.

## `param_supports`


The range of each parameter of a law, in the order of `params`.

`param_supports(d)` returns a tuple with a `(lower, upper)` pair for each
parameter, or `nothing` in the place of a pair that is not known.
The common laws of Distributions have theirs here, and a wrapper has those of
what is inside it.
A type of your own can be fitted as it stands once it has them:

```julia
InferenceAdapters.param_supports(::MyDelay) = ((0.0, Inf), (-Inf, Inf))
```

# Arguments
- `d`: the law.

# Examples
```jldoctest
using InferenceAdapters, Distributions

InferenceAdapters.param_supports(LogNormal(1.5, 0.4))

# output

((-Inf, Inf), (0.0, Inf))
```

# See also
- [`param_names`](@ref): the names of the same parameters.
- [`parameter_rows`](@ref): uses both.

## `parameter_names`



The names of the parameters that a joint law is over.

`parameter_names(law)` returns a vector of `Symbol`s, in the order of the values
of `law`, or `nothing` for a law that has not said.
[`uncertain`](@ref) takes any law with names as the prior of those parameters
together.

# Arguments
- `law`: a multivariate distribution.

# Examples

A fixed law for the two parameters of a `LogNormal`, in place of their priors.

```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: parameter_names, priors, uncertain

struct Published <: ContinuousMultivariateDistribution end
Base.length(::Published) = 2
Distributions._logpdf(::Published, x::AbstractVector{<:Real}) =
    logpdf(MvNormal([1.6, 0.5], [0.01 0.0; 0.0 0.01]), x)
InferenceAdapters.parameter_names(::Published) = [:mu, :sigma]

Base.show(io::IO, ::Published) = print(io, "Published()")

priors(uncertain(LogNormal(1.6, 0.5), Published()))

# output

(mu, sigma) ~ Published()
```

# See also
- [`to_parameter_distribution`](@ref): makes such a law from a fitted result.

## `parameter_rows`



The parameter rows of a fittable object.

`parameter_rows(obj)` returns an iterable of rows, one per parameter of `obj`,
each a `NamedTuple` with fields:

- `name`: a `Symbol` identifying the parameter (a dotted path for a nested
  parameter, e.g. `Symbol("onset.shape")`).
- `value`: the parameter's current value, a number or an array of any shape.
- `prior`: the attached prior if the parameter is estimated, or `nothing` if it
  is fixed at `value`. A number takes a univariate distribution. An array takes
  a univariate one too, as the prior of every element, an array of them with one
  for each element, or one distribution over the whole array, of the same size,
  such as an `MvNormal`. One of a type of your own needs a method of
  [`prior_limits`](@ref).
- `support`: the `(lower, upper)` bounds of the parameter's admissible domain,
  or of every element of an array. It is `nothing` when they are not known.
  An estimated value outside them scores `-Inf`.

An array takes one entry of the flat vector per element, in column-major
order.

A row can also have `labels`, an array that says what each element of `value`
is, such as the names of coefficients.
A fitted law keeps them, and [`uncertain`](@ref) refuses to give it to a row
with other labels, or with the same ones in another order.
Give them where the same name can stand for other things in another object.

Where your type picks a prior itself, and the user did not choose it, add
`default = true` to the row.
[`priors`](@ref) then marks it as a default, and otherwise shows it as chosen.

A parameter estimated under an object-dependent prior (e.g. a hierarchical
population term whose log-density depends on other reconstructed parameters,
not on `value` alone) also carries `prior = nothing` at the row level — the
same as a fixed parameter — and is scored instead through
[`extra_logprior`](@ref). A type with such rows must give its own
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
using InferenceAdapters, Distributions

rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
        support = (0.0, Inf)),
    (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf))]
parameter_rows(rows) === rows

# output

true
```

One prior for every element of an array, and a prior for each:

```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: logdensity, to_logdensity

score(prior) = logdensity(
    to_logdensity(
        [(name = :effects, value = zeros(2), prior = prior,
            support = (-Inf, Inf))], nothing; loglik = (law, data) -> 0.0
    ), [0.5, -0.5]
)
each = [Normal(0, 1), Normal(0, 2)]
round.((score(Normal(0, 1)), score(each)); digits = 3)

# output

(-2.088, -2.687)
```

# See also
- [`estimated_rows`](@ref): the subset with an attached prior.
- [`reconstruct_rows`](@ref): the companion hook, flat vector -> concrete
  object.



Parameter rows for a univariate `Distributions.jl` law.

`parameter_rows(d)` returns one row per parameter for any law whose parameter
ranges are known, such as `Normal`, `Gamma`,
`InverseGaussian` or `NegativeBinomial`. The rows are named after the family's
own fields with Greek letters spelt in Latin (`Gamma` is `:alpha` and `:theta`,
`Normal` is `:mu` and `:sigma`, `Exponential` is `:theta`). Each row's `support`
is the parameter's own admissible domain and its `prior` is
[`default_prior`](@ref), which [`uncertain`](@ref)`(d)` gives it; a fit takes a
parameter as known until then. One that has to be an integer, such as the number
of trials of a `Binomial`, is always known.

A parameter whose range is not known has no default prior, so it needs one of
its own or a [`param_supports`](@ref) method for the type.

# Arguments
- `d`: the distribution.

# Examples
```jldoctest
using InferenceAdapters, Distributions

rows = parameter_rows(Gamma(2.0, 1.0))
[row.name for row in rows]

# output

2-element Vector{Symbol}:
 :alpha
 :theta
```

# See also
- [`uncertain`](@ref): says which parameters are unknown.
- [`reconstruct_rows`](@ref): rebuild the distribution from a flat vector.

## `path_hint`



What to add to the error for a path that an object does not have, or that
cannot be set.

`path_hint(obj, path)` returns a sentence, or `""` for none.
Add a method to say why, such as that the other levels of a term are compared
with the one that was asked for.

# Arguments
- `obj`: the fittable object.
- `path`: the path that was not found.

# Examples
```jldoctest
using InferenceAdapters, Distributions

InferenceAdapters.path_hint(Gamma(2.0, 1.0), (:shape,))

# output

""
```

## `prior_law`



The prior itself, without the mark of one that nobody chose.

[`uncertain`](@ref) marks the default priors in [`uncertain_specs`](@ref), and
`prior_law(spec)` takes the mark off.
Any other prior is returned as it is.

# Arguments
- `spec`: one of the priors of `uncertain_specs`.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: prior_law, uncertain, uncertain_specs

specs = uncertain_specs(uncertain(Normal(0.0, 1.0)))
println(prior_law(specs.mu))

# output

Normal(0.0, 1.0)
```

## `prior_limits`



The limits of each value of an array prior.

`prior_limits(law)` returns `(lower, upper)`, each a number for all the values
or an array of the size of `law`, or `nothing` for a law that has not said.
Samplers work on an unconstrained scale, and the packages that change to it go
by the type of a law, so one of your own is an error there.
With a method, [`to_turing`](@ref), [`to_wren`](@ref) and
[`to_logdensity`](@ref) change each value by its own limits: as it is where both
are infinite, and through a log or a logit where one or both are finite.
The values have to be free to vary one by one between their limits.
Turing and Wren also draw from the prior, so there the law needs a method of
`Distributions._rand!`.

# Arguments
- `law`: a multivariate or matrix distribution.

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
InferenceAdapters.prior_limits(::Slopes) = (-Inf, Inf)

InferenceAdapters.prior_limits(Slopes(3))

# output

(-Inf, Inf)
```

# See also
- [`parameter_rows`](@ref): the rows that such a law is the prior of.

## `priors`



List the unknowns of an object with their priors, and its known values.

`priors(obj)` only reads.
It prints a line for each value, `name ~ prior` for an unknown and
`name = value` for a known one, and each line can go into the block of
[`@uncertain`](@ref).
A prior of many different numbers prints as how many values it has instead.
A prior that nobody chose is marked as a default, and something that still has
to be given is marked as well.
Values that a model uses inside, such as the scaled effects of a group, are left
out.

`priors(obj).place.σ` is one setting.
With Accessors, `@set priors(obj).place.σ = law` gives a copy of `obj` with
another, as [`uncertain`](@ref) does.

# Arguments
- `obj`: a fittable object, or a named tuple of the parts of a model.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: priors, uncertain

delay = uncertain(LogNormal, :mu => Normal(1.5, 0.5); sigma = 0.4)
priors((; delay, seed = 10.0))

# output

delay.mu ~ Normal(1.5, 0.5)
delay.sigma = 0.4
seed = 10.0
```

# See also
- [`uncertain`](@ref): changes them.

## `rebuild_leaf`


The law of the same type with other values for its parameters.

`rebuild_leaf(d, values)` takes them in the order of
[`param_names`](@ref).
It calls the constructor of the type, without its checks where it can, so that
a sampler at the edge of a range gets a density and not an error.
A type of your own needs a method if its parameters are not what its
constructor takes:

```julia
InferenceAdapters.rebuild_leaf(::ByMoments{D}, values::Tuple) where {D} =
    ByMoments{D}(values...)
```

# Arguments
- `d`: the law, which is not a wrapper of another.
- `values`: a tuple of the new values.

# Examples
```jldoctest
using InferenceAdapters, Distributions

println(InferenceAdapters.rebuild_leaf(Gamma(2.0, 1.0), (3.0, 1.5)))

# output

Gamma(3.0, 1.5)
```

# See also
- [`param_names`](@ref): the names of the values.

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
rebuilt if it is a univariate law whose parameter ranges are known.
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
using InferenceAdapters, Distributions

struct DemoLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::DemoLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(d::DemoLeaf, x::AbstractVector)
    return DemoLeaf(x[1], d.scale)
end

rebuilt = InferenceAdapters.reconstruct_rows(DemoLeaf(2.0, 1.0), [3.5])
(rebuilt.shape, rebuilt.scale)

# output

(3.5, 1.0)
```

# See also
- [`parameter_rows`](@ref): the row inventory whose order fixes `x`'s layout.
- [`to_logdensity`](@ref): the engine assembler built on
  `reconstruct_rows`.

## `reported_parameters`



The draws of an object's parameters in the form a user knows.

`reported_parameters(obj, draws)` is what [`to_parameters`](@ref) returns.
`draws` has a vector for each estimated parameter, under the name of its row.
It is returned as it is unless `obj` has a method.
An object whose rows are not the parameters that a user asked for, such as
coefficients of turned covariates, adds one that returns a `NamedTuple` of draws
of those instead.
[`from_inference`](@ref) and [`to_parameter_distribution`](@ref) read the rows
themselves.

# Arguments
- `obj`: the fittable object.
- `draws`: a `NamedTuple` with the vector of draws of each estimated row. Each
  draw of a row with an array value is an array.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: to_parameters

# Fitted by its rate, and reported by its mean.
struct ByRate
    rate::Float64
end
InferenceAdapters.parameter_rows(d::ByRate) = [(name = :rate, value = d.rate,
    prior = LogNormal(0.0, 0.5), support = (0.0, Inf))]
InferenceAdapters.reported_parameters(::ByRate, draws) =
    (; mean = 1 ./ draws.rate)

to_parameters(ByRate(1.0), [0.5 0.25])

# output

(mean = [2.0, 4.0],)
```

# See also
- [`to_parameters`](@ref): calls this on what it reads.

## `template`



The template fittable object a [`FitLogDensity`](@ref) was assembled from.

This is the object [`reconstruct_rows`](@ref) rebuilds. An engine should read a
problem through `template`, [`observations`](@ref) and [`flat_priors`](@ref),
as the fields of `FitLogDensity` are internal.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, template, to_logdensity

delay = @uncertain Exponential(theta ~ LogNormal(1.0, 0.5))
template(to_logdensity(delay, [1.5, 2.0, 3.2])) |> println

# output

Exponential(theta ~ LogNormal(1.0, 0.5))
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

This needs `FlexiChains` loaded.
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
using InferenceAdapters, Distributions
using FlexiChains: FlexiChains

struct ChainLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::ChainLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = ChainLeaf(2.0, 1.0)
draws = reshape([2.1, 2.4, 2.0, 2.6], 1, 4)
chain = InferenceAdapters.to_chain(leaf, draws)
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
using InferenceAdapters: @uncertain, logdensity, to_logdensity

data = [1.5, 2.0, 3.2]
delay = @uncertain Exponential(theta ~ LogNormal(1.0, 0.5))
twice = (d, records) -> 2 * sum(logpdf.(d, records))
once = to_logdensity(delay, data)
double = to_logdensity(delay, data; loglik = twice)
extra = logdensity(double, [2.5]) - logdensity(once, [2.5])
extra ≈ sum(logpdf.(Exponential(2.5), data))

# output

true
```

Without the priors, the log density is the likelihood:

```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: logdensity, to_logdensity, uncertain

data = [1.5, 2.0, 3.2]
prob = to_logdensity(uncertain(Exponential(1.0)), data; priors = false)
logdensity(prob, [2.5]) ≈ loglikelihood(Exponential(2.5), data)

# output

true
```

# See also
- [`logdensity`](@ref): evaluate the assembled spec on a flat vector.
- [`parameter_rows`](@ref), [`reconstruct_rows`](@ref): the fit protocol this
  reads.

## `to_parameter_distribution`



A fitted result as one law over its parameters, on their own scale.

`to_parameter_distribution(obj, chain; draws = nothing)` approximates the joint
posterior of the [`estimated_rows`](@ref)`(obj)` from `chain`'s selected draws,
pooled across every chain as [`from_inference`](@ref) does.
It keeps the correlations that a summary of each parameter leaves out.
The result is a [`ParameterDistribution`](@ref), which knows the names of its
parameters.

Give it to [`uncertain`](@ref) to use what one data set says about an object
as the prior for a fit to another.

The approximation is a normal distribution on the unconstrained scale, brought
back to the range of each parameter, so a draw is always in range.
It is poor where the posterior is far from normal there, as with few data.
For a group fitted in the non-centred form it is too narrow, most of all for the
spread of the group. Fit the centred form to pass a result on.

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
law = to_parameter_distribution(leaf, chain)
next = InferenceAdapters.uncertain(leaf, law)
InferenceAdapters.parameter_names(law), logpdf(law, [2.2, -1.0])

# output

([:shape, :scale], -Inf)
```

# See also
- [`to_parameters`](@ref): the exact draws this fits over.
- [`uncertain`](@ref): takes the result as a prior.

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
- `prefix`: the name `obj` has in the chain of a larger model; see
  [`from_inference`](@ref).
- `rng`: used when `draws` is an `Integer` (default `Random.default_rng()`).

An object that estimates nothing ([`estimated_rows`](@ref)`(obj)` empty) has
no draws to read, and is an `ArgumentError`.
Two estimated rows sharing a dotted `name` are refused with an `ArgumentError`
naming the duplicate.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: to_parameters
using FlexiChains: FlexiChain, Parameter

struct ParameterLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::ParameterLeaf)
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
- [`to_parameter_distribution`](@ref): one law fitted to these
  same draws, to pass on to another fit.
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

`to_turing(obj)`, with no data, is a part of a larger model.
With `part = to_turing(obj)` and `law ~ to_submodel(part)` in that model, the
parameters are drawn from their priors as `law.shape`, no likelihood is added,
and `law` is what [`reconstruct_rows`](@ref) returns.
Build the part once, outside the larger model, and pass it in.
Building it in the body repeats that work at every evaluation, and Enzyme
reverse cannot differentiate it.
It takes any `obj` with [`parameter_rows`](@ref) and
[`reconstruct_rows`](@ref), and no keywords.

A model with data also returns the law built from its parameters, so a larger
model can take it in as a submodel and use the law.
Where the parameters give no law the log-density is `-Inf` and the law is the
one at the values in `obj`, so a larger model needs no check of its own.

An estimated row with no prior of its own (`prior === nothing`, scored through
[`extra_logprior`](@ref)) is a `~` site with a flat density on its `support`.
It has no prior to draw from, so a simulated draw of it is a value near the one
in `obj`: that value on the unconstrained scale plus a tenth of a standard
normal.
Pass `initial_params = InitFromPrior()` to start a chain there.
By default `NUTS` starts every parameter between -2 and 2 on the unconstrained
scale, wherever `obj` is.
An object that estimates nothing is an `ArgumentError`.
An unknown keyword is an `ArgumentError` naming it and the valid set.

A gradient-based sampler (e.g. `NUTS`) evaluates [`reconstruct_rows`](@ref) at a
`ForwardDiff.Dual`-valued flat vector, so each estimated field of `obj`'s type
must be generically typed.
A field concretely typed `Float64` errors under `NUTS`.
With Enzyme, turn runtime activity on:
`AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))`.
Without it a model can score in one session and raise an
`EnzymeRuntimeActivityError` in another.

This method is available only when `DynamicPPL` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.
  Leave it out for a part of a larger model.

# Keyword Arguments
- `prefix`: the outer submodel variable name the sites are namespaced under
  (default `:d`).
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: [`default_loglik`](@ref)`(obj)`, which sums
  `logpdf(obj, record)` unless `obj` has a likelihood of its own).

# Examples
```julia
using InferenceAdapters, Distributions, DynamicPPL, Turing, Random
using InferenceAdapters: from_inference, to_turing
using FlexiChains: FlexiChain

struct TuringGammaLeaf{S <: Real}
    shape::S
    scale::Float64
end

function Distributions.logpdf(d::TuringGammaLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function InferenceAdapters.parameter_rows(d::TuringGammaLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(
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

## `to_wren`



A `Wren` model over a fittable object's estimated parameters.

`to_wren(obj, data; loglik)` returns a `WrenCore.Model` with one variable per
[`estimated_rows`](@ref)`(obj)` row, drawn from its own `prior`.
The variables are named after the rows under `θ`, as `θ.shape`.
The model rebuilds `obj` from them, and adds [`extra_logprior`](@ref) and
`loglik` to the log-density.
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
`VNChain` directly.

The model returns the law built from its parameters.
Where they give no law the log-density is `-Inf` and the law is the one at the
values in `obj`, as for [`to_turing`](@ref).

`to_wren(obj)`, with no data, is a part of a larger model.
With `part = to_wren(obj)` and `law = delay ~ part` in that model, the
parameters are drawn from their priors as `delay.shape`, no likelihood is
added, and `law` is what [`reconstruct_rows`](@ref) returns.
Build the part once, outside the larger model, and pass it in.
Building it in the body repeats that work at every evaluation, and Enzyme
reverse cannot differentiate it.
It takes any `obj` with [`parameter_rows`](@ref) and
[`reconstruct_rows`](@ref), and no keywords.

An estimated row with no prior of its own (`prior === nothing`, scored through
[`extra_logprior`](@ref)) has a flat density on its `support`.
It has no prior to draw from, so a simulated draw of it is a value near the one
in `obj`: that value on the unconstrained scale plus a tenth of a standard
normal.
`Wren.nuts` starts each chain from such a draw by default.
An object that estimates nothing is an `ArgumentError`.
An unknown keyword is an `ArgumentError` naming it and the valid set.

Because `Wren.nuts` evaluates `reconstruct_rows` under automatic
differentiation, each estimated field of `obj`'s type must be generically typed
(`<: Real`).

The parameters of a model with data are always under `θ`, so unlike
[`to_turing`](@ref) there is no `prefix` keyword.
This method is available only when `Wren` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.
  Leave it out for a part of a larger model.

# Keyword Arguments
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: [`default_loglik`](@ref)`(obj)`, which sums
  `logpdf(obj, record)` unless `obj` has a likelihood of its own).

# Examples
```jldoctest
using InferenceAdapters, Distributions, Wren, ForwardDiff, Random
using InferenceAdapters: from_inference, to_wren

struct WrenGammaLeaf{S <: Real}
    shape::S
    scale::Float64
end

function Distributions.logpdf(d::WrenGammaLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

function InferenceAdapters.parameter_rows(d::WrenGammaLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(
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

## `uncertain`



An object with some of its parameters unknown, each with a prior, or known.

`uncertain(obj, name => setting, ...)` returns a copy of `obj` with the settings
given: a distribution is the prior of an unknown, and a number is a known value.
Everything else stays as it is.
[`@uncertain`](@ref) writes the same call with `~` and `=`, and
[`priors`](@ref) lists the result.

- `obj` can be a distribution, a tree, a formula, a named tuple of parts, or a
  type of your own with [`parameter_rows`](@ref).
  The numbers of a plain distribution are known until they are given a prior.
- It can be a family too, as in `uncertain(Gamma, :alpha => law; theta = 1.0)`,
  which needs a setting for each parameter, by name or in order.
- With nothing named, every number gets the default prior for its range.
- A joint prior is given to several names, `[:mu, :sigma] => law`.
  A law from [`to_parameter_distribution`](@ref) knows its names and is given as
  it is, or with the part that they are in, `:onset => law`.
  Over every unknown it is the whole prior, and takes the place of
  [`extra_logprior`](@ref) too.

A name is a `Symbol`, or a tuple for a path: `(:place, :σ)`, and
`(:age, "Old")` for one level of a term, or
[`Level`](@ref)`(:age, :old)` for a level that is a `Symbol`.
The name of a term reaches all its levels, and the more specific name wins,
whatever the order.
Two names that set one value, neither more specific, are an error.

# Arguments
- `obj`: the object, or a family of distributions.
- `given`: pairs of a name and its setting, joint priors, or for a family also
  numbers and priors in order.

# Keyword Arguments
- `name = value`: a known number, for a plain name.
  A named tuple is a group, as in `place = (; σ = 0.3)`.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: priors, uncertain

delay = uncertain(LogNormal, :mu => Normal(1.5, 0.5); sigma = 0.6)
priors(uncertain(delay; sigma = 0.4))

# output

mu ~ Normal(1.5, 0.5)
sigma = 0.4
```

# See also
- [`@uncertain`](@ref): the same with `~` and `=`.
- [`priors`](@ref): lists the unknowns and the known values.
- [`named_rows`](@ref), [`with_named_rows`](@ref), [`value_paths`](@ref): what a
  package can add for its own type.



A model that is a function, or a distribution that a function builds.

With named arguments only, `uncertain(f, name => prior, ...; name = value)` is a
model: a fit calls `f` at each step, with a value for each unknown.
Where `f` only builds a distribution with those parameters, it is that
distribution with unknown parameters.
`f` can also be a type of your own, whose fields are the arguments, in their
order or by name.
Give an array field a type parameter, as in `values::V`, because ReverseDiff
does not use a `Vector`.
An argument can be a number or an array, a distribution or another object with
unknown parameters, a named tuple of those, or another such model.
The function gives a distribution, one for each data point, or a named tuple of
these for data of the same names.
`@set model.name = value` changes an argument, and [`priors`](@ref) lists what
is unknown.
[`to_logdensity`](@ref), [`to_turing`](@ref) and [`to_wren`](@ref) call the
function once first, so that an error names the argument.
[`from_inference`](@ref) gives the model back with numbers in it, and `model()`
is then what the function gives.

With an argument that has no name, `uncertain(f, args...)` calls `f` now, such
as a modifier of a delay, with a value of the prior for each argument
`name => prior`, and then gives that parameter of the result its prior.
The result has to have the value that `f` is called with, which is checked.
A named argument goes where it is written, or by keyword where `f` has no method
that takes it there.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, to_logdensity

counts(; cases, share) = [Poisson(share * n) for n in cases]
model = @uncertain counts(cases = [120.0, 90.0], share ~ Beta(2, 2))
to_logdensity(model, [55, 48]);
model

# output

counts(cases, share) with
share ~ Beta(2.0, 2.0)
```

## `uncertain_specs`



The priors of the unknown parameters of a distribution, by name.

`uncertain_specs(d)` is a `NamedTuple` for a distribution that
[`uncertain`](@ref) made, also inside a wrapper such as a truncation, and
`nothing` for any other.

# Arguments
- `d`: the distribution.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, uncertain_specs

uncertain_specs(@uncertain Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0))

# output

(alpha = LogNormal(0.7, 0.2),)
```

## `value_paths`



The path of each value of a row, as a user writes it.

`value_paths(obj, row)` returns a vector with an entry for each value of `row`,
one of the [`named_rows`](@ref) of `obj`.
An entry is a tuple of names, [`Level`](@ref)s and [`Cell`](@ref)s, or a vector
of such tuples for a value that has several, with the one to print first.
The default splits the name of the row at its dots, and takes a level from its
`labels` for each value of an array, unless they are `together`.
Add a method where one row holds several terms.

# Arguments
- `obj`: the fittable object.
- `row`: one of its rows.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: value_paths

row = (name = Symbol("place.effect"), value = zeros(2), prior = Normal(),
    support = (-Inf, Inf), labels = ["North", "South"])
value_paths(nothing, row)

# output

2-element Vector{Tuple{Symbol, InferenceAdapters.Level}}:
 (:place, effect["North"])
 (:place, effect["South"])
```

## `with_named_rows`



An object with other priors and known values.

`with_named_rows(obj, rows)` takes the [`named_rows`](@ref) of `obj` with their
new `prior`s, and returns an object that has them.
Without a method `obj` is wrapped, and its [`reconstruct_rows`](@ref) then gets
every value, the known ones as well.
Add a method where the object has to be built again.

# Arguments
- `obj`: the fittable object.
- `rows`: its named rows, with a law or a number in each `prior`.

# Examples
```jldoctest
using InferenceAdapters, Distributions, ComposedDistributions
using InferenceAdapters: named_rows, priors, with_named_rows

tree = compose((admission = Gamma(2.0, 1.0),))
rows = named_rows(tree)
rows[1] = merge(rows[1], (; prior = LogNormal(0.7, 0.2)))
priors(with_named_rows(tree, rows))

# output

admission.alpha ~ LogNormal(0.7, 0.2)
admission.theta = 1.0
```

# See also
- [`named_rows`](@ref): the rows.
