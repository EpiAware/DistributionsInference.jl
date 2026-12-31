# Public API — DistributionsInference.jl

    DistributionsInference

The inference layer for the EpiAware composable-modelling stack: a
PPL-neutral fit protocol (parameter rows, flat dimension, reconstruct
hook), a `LogDensityProblems`-based log-density engine, and a `FlexiChains`
readback, with no probabilistic programming language in the core package.

The protocol (`parameter_rows`, `reconstruct`), default-prior assembly over it
(`default_prior`, `with_priors`), the engine (`distribution_to_logdensity`,
`logdensity`, `FitLogDensity`, and with `unconstrained = true` the
`UnconstrainedLogDensity` wrapper) and the dotted-name `FlexiChains` readback
(`inference_to_distribution`, its `inference_to_dist` alias, and
`inference_to_parameters` for the exact draws themselves) are implemented
here; `FlexiChains` is a hard dependency.
The `dist_to_*` names are short aliases of the `distribution_to_*` verbs.
Everything else arrives through an extension:
`Wren` (`distribution_to_wren`, which returns the model for `Wren.nuts`, plus
`VarName`-keyed chain readback), `DynamicPPL` (`distribution_to_turing`, which
returns the model for `sample`, plus the `VarName`-keyed readback),
`Bijectors` (`to_constrained`, `to_unconstrained`, the
`logdensity_to_objective` / `objective_to_distribution` pair built on them,
and `inference_to_parameter_distribution`, the joint posterior fitted as an
`MvNormal` on the unconstrained scale),
`ComposedDistributions` (the fit protocol over a composed tree's own codec),
`ModifiedDistributions` and `CensoredDistributions` (the fit protocol for a
standalone modifier or censored distribution, not only as a leaf inside a
composed tree).
Sampling and optimising are left to each package's own tools.

# Examples
```jldoctest
julia> using DistributionsInference
```

## `FitLogDensity`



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
- `obj`: the template fittable object (the structure [`reconstruct`](@ref)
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
  mixing several prior families makes this vector abstractly typed, costing one
  dynamic dispatch per row in [`logdensity`](@ref).
- `extra_state`: [`extra_prior_state`](@ref)`(obj)`, collected once at
  construction and threaded into every [`extra_logprior`](@ref) call.
- `concrete_fields`: `_concrete_field_candidates(obj)`, the concrete-field-
  under-AD guard's structural state, collected once at construction and empty
  for a properly generic object.

# See also
- [`distribution_to_logdensity`](@ref): the assembler.
- [`logdensity`](@ref): evaluate on a flat vector.

## `NegBin`



A negative binomial with mean `R` and dispersion `k`.

`NegBin(R, k)` has mean `R` and variance `R + R^2 / k`, so a small `k` is a
heavy-tailed, over-dispersed law and `k -> Inf` approaches a `Poisson(R)`. It is
the same law as `NegativeBinomial(k, k / (k + R))`, to which `pdf`, `logpdf`,
`cdf`, `logcdf` and `rand` delegate.

It is fittable as it stands: [`parameter_rows`](@ref) gives the rows `:R` and
`:k`, both positive, each with a weakly informative default prior
([`default_prior`](@ref)), and [`reconstruct`](@ref) rebuilds a `NegBin`. A
fitted result read back with [`inference_to_distribution`](@ref) is a `NegBin`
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
- [`parameter_rows`](@ref), [`reconstruct`](@ref): the fit protocol it carries.

## `UnconstrainedLogDensity`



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

## `WithPriors`



The fittable object [`with_priors`](@ref)`(obj; priors)` returns.

`parameter_rows(w)` is `obj`'s rows with the prior overrides applied;
`reconstruct(w, x)` is `reconstruct(obj, x)`. The object-dependent hooks
([`extra_logprior`](@ref), [`extra_prior_state`](@ref), the data preparation and
the concrete-field guard) forward to `obj`.

## `default_prior`



Pick a default prior for one `parameter_rows` row, brms-style.

`default_prior(row)` is [`with_priors`](@ref)'s per-row default for
rows the caller does not override. `row` is a [`parameter_rows`](@ref)-shaped
`NamedTuple` `(; name, value, prior, support)`; the prior family follows the
parameter's own name (the last dotted segment of `name`, e.g. `:shape` from
`Symbol("onset.shape")`), not the row's `support`:

- a `[0, 1]`-support row (a simplex/probability parameter) -> `Uniform(0, 1)`.
- a scale/shape/rate-type name (`:sigma`, `:scale`, `:shape`, `:rate`, ...) ->
  `truncated(Normal(value, scale); lower = 0)`, positive by construction.
- a location name (`:mu`, `:location`, a bound) -> `Normal(value, scale)`,
  unconstrained even under a positive-support row.
- otherwise, falls back to `support`: non-negative ->
  `truncated(Normal(value, scale); lower = 0)`, else `Normal(value, scale)`.

The spread `scale` is `max(abs(value), 1)`, a weakly-informative width that
scales with the parameter's magnitude.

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

## `dist_to_logdensity`



Alias for [`distribution_to_logdensity`](@ref).

`dist_to_logdensity` is the same function under a shorter name: the binding is
identical, so every method, keyword and result is the same.

# Arguments
- `args...`: the arguments of [`distribution_to_logdensity`](@ref), unchanged.

# Keyword Arguments
- `kwargs...`: the keywords of [`distribution_to_logdensity`](@ref), unchanged.

# Examples
```jldoctest
using DistributionsInference

dist_to_logdensity === distribution_to_logdensity

# output

true
```

## `dist_to_turing`



Alias for [`distribution_to_turing`](@ref).

`dist_to_turing` is the same function under a shorter name: the binding is
identical, so every method, keyword and result is the same.

# Arguments
- `args...`: the arguments of [`distribution_to_turing`](@ref), unchanged.

# Keyword Arguments
- `kwargs...`: the keywords of [`distribution_to_turing`](@ref), unchanged.

# Examples
```jldoctest
using DistributionsInference

dist_to_turing === distribution_to_turing

# output

true
```

## `dist_to_wren`



Alias for [`distribution_to_wren`](@ref).

`dist_to_wren` is the same function under a shorter name: the binding is
identical, so every method, keyword and result is the same.

# Arguments
- `args...`: the arguments of [`distribution_to_wren`](@ref), unchanged.

# Keyword Arguments
- `kwargs...`: the keywords of [`distribution_to_wren`](@ref), unchanged.

# Examples
```jldoctest
using DistributionsInference

dist_to_wren === distribution_to_wren

# output

true
```

## `distribution_to_logdensity`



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

`dist_to_logdensity` is an alias for this function.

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

function DistributionsInference.reconstruct(d::ToyLeaf, x::AbstractVector)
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

function DistributionsInference.reconstruct(d::ToyLeaf2, x::AbstractVector)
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
- [`parameter_rows`](@ref), [`reconstruct`](@ref): the fit protocol this reads.

## `distribution_to_turing`



A DynamicPPL model over a fittable object's estimated parameters.

`distribution_to_turing(obj, data)` returns a `DynamicPPL`/`Turing` model whose
free parameters are the estimated parameters of `obj`: one `~` site per
[`estimated_rows`](@ref)`(obj)` row, the same flat parameters
[`distribution_to_logdensity`](@ref) exposes.
It returns the model only.
Sample it with `Turing`'s own tools, for example
`sample(distribution_to_turing(obj, data), NUTS(), 1000; chain_type =
FlexiChain{VarName})`.
Pass `chain_type = FlexiChain{VarName}` with `DynamicPPL`'s `VarName` for
[`inference_to_distribution`](@ref) to read the chain back.
`FlexiChains.VNChain` is the chain `Wren.nuts` returns, which `Turing`
cannot build, and `Turing`'s default chain type is not read back.

It is a light wrapper on the [`distribution_to_logdensity`](@ref) codec: each
estimated row is a named `~` site sampled from its own `prior`, and the data
likelihood plus [`extra_logprior`](@ref) are added with
`DynamicPPL.@addlogprob!` from the codec's [`reconstruct`](@ref)`(obj, θ)`
scored by `loglik`.
The model's total log-density equals
[`logdensity`](@ref)`(distribution_to_logdensity(obj, data), x)` at the
corresponding constrained `x` by construction.

The `~` sites are named to match [`inference_to_distribution`](@ref) exactly:
an estimated row's dotted `name` (e.g. `Symbol("onset.shape")`) becomes the
`VarName` `<prefix>.onset.shape`, so the chain `sample` returns reads back
through [`inference_to_distribution`](@ref) and
[`inference_to_parameters`](@ref) unchanged.
That `VarName`-keyed dispatch lives in the
`DistributionsInferenceDynamicPPLReadbackExt` extension;
`distribution_to_turing` itself needs only `DynamicPPL`.

An object that estimates nothing is an `ArgumentError`, as is an estimated row
with no fixed `prior` (`prior === nothing`, scored instead through
[`extra_logprior`](@ref), e.g. a hierarchical population term; see
[`parameter_rows`](@ref)), which has no `~` site to sample it from.
Sample such an object with [`distribution_to_logdensity`](@ref) +
`LogDensityProblemsAD` instead.
An unknown keyword is an `ArgumentError` naming it and the valid set.

A gradient-based sampler (e.g. `NUTS`) evaluates [`reconstruct`](@ref) at a
`ForwardDiff.Dual`-valued flat vector, so each estimated field of `obj`'s type
must be generically typed.
A field concretely typed `Float64` errors under `NUTS`.

`dist_to_turing` is an alias for this function.
This method is available only when `DynamicPPL` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.

# Keyword Arguments
- `prefix`: the outer submodel variable name the sites are namespaced under
  (default `:d`), matching the readback prefix.
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`), the same
  default [`distribution_to_logdensity`](@ref) uses.

# Examples
```julia
using DistributionsInference, Distributions, DynamicPPL, Turing, Random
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

function DistributionsInference.reconstruct(
        d::TuringGammaLeaf, x::AbstractVector
    )
    return TuringGammaLeaf(x[1], d.scale)
end

leaf = TuringGammaLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]

Random.seed!(1)
chain = sample(dist_to_turing(leaf, data), NUTS(), 200;
    chain_type = FlexiChain{VarName}, progress = false)
fitted = inference_to_distribution(leaf, chain, mean)
fitted.scale  # the fixed parameter, untouched
```

# See also
- [`distribution_to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`inference_to_distribution`](@ref): read a sampled chain back onto `obj`.
- [`parameter_rows`](@ref) / [`reconstruct`](@ref): the fit protocol this reads.

## `distribution_to_wren`



A `Wren` model over a fittable object's estimated parameters.

`distribution_to_wren(obj, data; loglik)` returns a `WrenCore.Model` whose sole
stochastic parameter block `θ` draws one coordinate per
[`estimated_rows`](@ref)`(obj)` row from a `NamedTuple` product prior,
reconstructs `obj`, and adds [`extra_logprior`](@ref) plus `loglik` via
`Wren.@addloglikelihood`.
Its total `logjoint` matches
[`logdensity`](@ref)`(distribution_to_logdensity(obj, data), x)` at the
corresponding constrained `x`.
It returns the model only.
Sample it with `Wren`'s own tools, for example
`Wren.nuts(rng, model, niters, nchains; adtype = AutoForwardDiff())`, which
returns a `VNChain`.
`Wren.nuts` defaults to a reverse-mode Enzyme `adtype`, so pass `adtype`
explicitly unless that backend is loaded.

[`inference_to_distribution`](@ref), [`inference_to_parameters`](@ref) and
(with `Bijectors`) [`inference_to_parameter_distribution`](@ref) accept the
`VNChain` directly by mapping `θ`'s named fields back onto `obj`'s dotted
names.

An object that estimates nothing is an `ArgumentError`, as is an estimated row
with no fixed `prior` (`prior === nothing`, scored through
[`extra_logprior`](@ref)), which cannot be sampled through per-row `~` priors.
Sample such an object with [`distribution_to_logdensity`](@ref) +
`LogDensityProblemsAD` instead.
An unknown keyword is an `ArgumentError` naming it and the valid set.

Because `Wren.nuts` evaluates `reconstruct` under automatic differentiation,
each estimated field of `obj`'s type must be generically typed (`<: Real`).

The parameter block is always named `θ`, so unlike
[`distribution_to_turing`](@ref) there is no `prefix` keyword.
`dist_to_wren` is an alias for this function.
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

function DistributionsInference.reconstruct(d::WrenGammaLeaf, x::AbstractVector)
    return WrenGammaLeaf(x[1], d.scale)
end

leaf = WrenGammaLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]

model = dist_to_wren(leaf, data)
chain = Wren.nuts(Random.Xoshiro(1), model, 50, 1;
    adtype = Wren.AutoForwardDiff(), progress = false)
fitted = inference_to_distribution(leaf, chain, mean)
fitted.scale

# output

1.0
```

# See also
- [`distribution_to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`distribution_to_turing`](@ref): the `DynamicPPL` alternative.
- [`inference_to_distribution`](@ref) / [`inference_to_parameters`](@ref):
  read a sampled chain back onto `obj`.

## `draws_to_chain`



Build a dotted-name `FlexiChain` from raw sampler draws.

`draws_to_chain(obj, draws; nchains = 1)` keys `draws` by
[`estimated_rows`](@ref)`(obj)`'s dotted `name`s (in [`parameter_rows`](@ref)
order), so the result reads back onto `obj` with
[`inference_to_distribution`](@ref).
`draws` is accepted in either raw shape a `LogDensityProblems`-compatible
sampler hands back: a `dim x niter` matrix, or a `niter`-length vector of
`dim`-length vectors, where `dim` is [`flat_dimension`](@ref)`(obj)`. An
object estimating nothing (`dim == 0`) still needs `draws` to carry the draw
count — pass a `(0, niter)` matrix or a `niter`-length vector of empty
vectors.

`nchains` splits the pooled `niter` draws into that many equal chains,
chain-major: the first `niter / nchains` columns are chain 1, the next
`niter / nchains` are chain 2, and so on. `niter` must be an exact multiple
of `nchains`, checked here — this is the one place that can catch a chain
count and a draw count silently disagreeing. Default `nchains = 1`
treats every column as one chain.

`public`, not exported: an ordinary caller reaches
[`inference_to_distribution`](@ref)
directly on raw draws instead, which build this internally. This function is
for an engine author whose sampler hands back raw draws rather than a chain
of its own (e.g. a `LogDensityProblems`-driven sampler) and needs to satisfy
[`distribution_to_chain`](@ref)'s `FlexiChain`-returning contract.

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
chain = DistributionsInference.draws_to_chain(leaf, draws)
FlexiChains.has_parameter(chain, :shape)

# output

true
```

# See also
- [`inference_to_distribution`](@ref): the Monte Carlo posterior predictive
  over a chain (or these raw draws directly).
- [`distribution_to_chain`](@ref): the engine contract this satisfies.

## `estimated_rows`



The estimated rows of a fittable object: those with a non-`nothing` `prior`.

`estimated_rows(obj)` filters [`parameter_rows`](@ref)`(obj)` to the rows whose
`prior` field is set, in the same order. These are the free parameters the
engine estimates; a fixed row (`prior === nothing`) is excluded. An object with
no estimated rows has [`flat_dimension`](@ref) zero.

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
- [`flat_dimension`](@ref): the estimated count.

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
- `reconstructed`: `obj` rebuilt at `x` (i.e. [`reconstruct`](@ref)`(obj,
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

function DistributionsInference.reconstruct(p::PooledPair, x::AbstractVector)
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

`extra_prior_state(obj)` runs once, when [`distribution_to_logdensity`](@ref)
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
- [`distribution_to_logdensity`](@ref): computes it once, at construction.

## `flat_dimension`



The estimated parameter dimension of a fittable object.

`flat_dimension(obj)` is the number of scalar estimated parameters: the count
of [`parameter_rows`](@ref)`(obj)` rows whose `prior` is not `nothing`. An
object with no estimated rows has flat dimension 0. It is the length of the
flat vector [`reconstruct`](@ref) consumes and the engine's
[`logdensity`](@ref) evaluates on.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using DistributionsInference, Distributions

rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
        support = (0.0, Inf)),
    (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf))]
DistributionsInference.flat_dimension(rows)

# output

1
```

# See also
- [`estimated_rows`](@ref): the rows this counts.

## `flat_priors`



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

## `inference_to_dist`



Alias for [`inference_to_distribution`](@ref).

`inference_to_dist` is the same function under a shorter name: the binding is
identical, so every method, keyword and result is the same.
Use whichever reads better at the call site; the full name is the canonical one.

# Arguments
- `args...`: the arguments of [`inference_to_distribution`](@ref), unchanged.

# Keyword Arguments
- `kwargs...`: the keywords of [`inference_to_distribution`](@ref), unchanged.

# Examples
```jldoctest
using DistributionsInference

inference_to_dist === inference_to_distribution

# output

true
```

## `inference_to_distribution`



Read a fitted chain back onto the template object.

`inference_to_distribution(obj, result, reduction = nothing; draws, rng, each)`
reconstructs `obj` at the posterior draws held in `result`.
Three results share this one verb, picked by the keyword and the optional
`reduction`:

- `inference_to_distribution(obj, result)`: the equal-weight `MixtureModel`
  over the selected draws, one [`reconstruct`](@ref)`(obj, x)` per draw.
  This is the Monte Carlo posterior predictive distribution and needs
  `reconstruct` to return a `Distribution`, since mixing other objects has no
  meaning.
- `inference_to_distribution(obj, result, reduction)`: the plug-in point
  estimate.
  Each estimated row's selected draws are reduced by `reduction` (for example
  `mean` or `median`) and `obj` is reconstructed once at the reduced values.
  This works for any fittable object.
- `inference_to_distribution(obj, result; each = true)`: the `Vector` of every
  selected draw reconstructed, with no mixing.
  The reconstructed element need not be a `Distribution`.
  `each = true` takes no `reduction`, and passing one is an `ArgumentError`.

`result` is a dotted-name `FlexiChain`, a `VarName`-keyed chain (once
`DynamicPPL` is loaded, or `Wren` for the `VNChain` `Wren.nuts` returns), or raw
draws with no chain of their own: a `dim x ndraws` matrix or an
`ndraws`-length vector of `dim`-length vectors, built into a chain through
[`draws_to_chain`](@ref).
An object that estimates nothing has no draws to read, and is an
`ArgumentError`.

`inference_to_dist` is an alias for this function.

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

function DistributionsInference.reconstruct(d::ReadbackLeaf, x::AbstractVector)
    return Gamma(x[1], d.scale)
end

leaf = ReadbackLeaf(2.0, 1.0)
draws = [2.1, 2.4, 2.0, 2.6]
chain = FlexiChain{Symbol}(
    4, 1, Dict(Parameter(:shape) => reshape(draws, 4, 1)))

mixture = inference_to_distribution(leaf, chain)
plugin = inference_to_distribution(leaf, chain, median)
each_draw = inference_to_distribution(leaf, chain; each = true)
(length(components(mixture)), shape(plugin), length(each_draw))

# output

(4, 2.25, 4)
```

# See also
- [`inference_to_parameters`](@ref): the exact parameter draws, with no
  `reconstruct`.
- [`inference_to_parameter_distribution`](@ref): the joint Gaussian
  approximation to the posterior.
- [`draws_to_chain`](@ref): the raw-draws-to-chain step.

## `inference_to_parameter_distribution`



The joint posterior approximated as a `MvNormal`, on the unconstrained scale.

`inference_to_parameter_distribution(obj, chain; draws = nothing)` fits a
`Distributions.MvNormal` to `chain`'s selected draws (pooled across every
chain it carries, exactly as [`inference_to_distribution`](@ref) does) — the
Gaussian approximation to the *joint* posterior, capturing the correlations
between [`estimated_rows`](@ref)`(obj)`'s parameters that a set of marginal
summaries (a `mean` taken one row at a time) discards.

**The returned `MvNormal` lives on the unconstrained scale**, in
[`estimated_rows`](@ref)`(obj)` row order: every draw is mapped through
[`to_unconstrained`](@ref) before its mean and covariance are computed. A row
with positive support (a shape, a scale, ...) has a posterior skewed toward a
boundary the constrained scale cannot cross, and a Gaussian fitted there
directly would put mass on impossible values (e.g. a negative shape); the
unconstrained scale (a `log` link for a positive-support prior, a `logit`
link for a `[0, 1]`-supported one, and so on, exactly as
[`to_unconstrained`](@ref)/[`to_constrained`](@ref) build it from `obj`'s own
[`parameter_rows`](@ref) priors) is where the Gaussian approximation is
honest. Map a draw from this `MvNormal` back to the constrained scale with
[`to_constrained`](@ref).

The intended use is Markov melding: a fitted posterior from an upstream model
becomes a joint prior for a downstream one. Because this `MvNormal` carries
correlation, a downstream model must score it as a joint term through
[`extra_logprior`](@ref) — which receives the reconstructed object's full
flat parameter vector (see [`parameter_rows`](@ref)) — **not** through
per-row priors, which are independent by construction and would silently
drop the correlation this function exists to keep.

This has no method until `Bijectors` is loaded (the unconstrained transform
is a `Bijectors` extension concern, exactly as for [`to_unconstrained`](@ref)
itself); the implementation lives in the `DistributionsInferenceBijectorsExt`
extension.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `chain`: the chain (or raw draws) to read from.

# Keyword Arguments
- `draws`: which pooled draws to fit over; see
  [`inference_to_distribution`](@ref) for the four accepted forms and the
  chain-major pooling caveat. Needs more selected draws than
  `obj` has estimated parameters, so the fitted covariance is non-singular.
- `nchains`: raw-draws form only (default `1`).
- `rng`: used when `draws` is an `Integer` (default `Random.default_rng()`).

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors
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
mvn = inference_to_parameter_distribution(leaf, chain)
mvn isa MvNormal

# output

true
```

# See also
- [`inference_to_parameters`](@ref): the exact draws this fits over.
- [`to_unconstrained`](@ref), [`to_constrained`](@ref): the transform this
  scale lives on.
- [`extra_logprior`](@ref): where a downstream model scores this as a joint
  prior.

## `inference_to_parameters`



Exact posterior draws, keyed by an object's dotted parameter names.

`inference_to_parameters(obj, chain; draws = nothing)` reads `chain` (pooled
across every chain it carries, exactly as [`inference_to_distribution`](@ref)
does) and returns a `NamedTuple` keyed by [`estimated_rows`](@ref)`(obj)`'s
dotted `name`s, one entry per row, each an exact vector of that row's
selected draws.
There is no summary and no [`reconstruct`](@ref): the values are read
straight off `chain`.
[`inference_to_distribution`](@ref) needs `reconstruct(obj, x)` to run before
its result is any use, so it does not hand back the parameter draws
themselves.

A `NamedTuple` of equal-length vectors already satisfies the Tables.jl
column-table interface structurally (every column an `AbstractVector`, every
column the same length), so `DataFrame(result)` (or any other Tables.jl
consumer) works with **no Tables.jl dependency** on this package's part.
The interface is the promise, not a wrapper type this package defines.

`chain` also accepts raw draws with no chain of their own; see
[`inference_to_distribution`](@ref) for the accepted forms and the
`nchains` keyword.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `chain`: the chain (or raw draws) to read from.

# Keyword Arguments
- `draws`: which pooled draws to keep; see
  [`inference_to_distribution`](@ref) for the four accepted forms and the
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
inference_to_parameters(leaf, chain)

# output

(shape = [2.1, 2.4, 2.0, 2.6],)
```

# See also
- [`inference_to_parameter_distribution`](@ref): the joint Gaussian
  approximation fitted to these same draws, on the unconstrained scale.
- [`inference_to_distribution`](@ref): the reconstructed-object analogue of
  this function.

## `logdensity`



Evaluate a [`FitLogDensity`](@ref) on its estimated flat parameter vector.

`logdensity(prob, x)` is the (unnormalised) log-posterior at the estimated
flat vector `x` (in [`parameter_rows`](@ref)`(prob.obj)` row order restricted
to the estimated rows), on the constrained scale: each prior in `x` is scored
directly, with no Jacobian correction (an unconstrained-scale transform is a
`Bijectors` extension concern). The value is the sum of the priors'
log-densities at `x`, plus [`extra_logprior`](@ref) (an object-dependent
prior term; `0.0` unless `prob.obj` overrides it), plus the data
log-likelihood of the object reconstructed there via [`reconstruct`](@ref).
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

function DistributionsInference.reconstruct(d::FitLeaf, x::AbstractVector)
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
- [`reconstruct`](@ref): the flat vector -> concrete object hook this calls.

## `logdensity_to_objective`



The negative unconstrained log-posterior, as a plain callable for an
external optimiser.

`logdensity_to_objective(prob)` returns `f(z) -> Real`: the negative of
[`to_constrained`](@ref)'s unconstrained-scale log-target
`logdensity(prob, x) + logjac` at `(x, logjac) = to_constrained(prob, z)`.
Because [`distribution_to_logdensity`](@ref)'s objective is already a plain
(unnormalised) log-density, minimising `f` with any standard optimisation
package finds a maximum a posteriori point directly. `logdensity` always
scores an estimated row's own prior (that is what makes a row estimated; see
[`parameter_rows`](@ref)), so a genuine maximum likelihood point needs a prior
whose curvature is negligible next to the data likelihood rather than a
`loglik` swap alone. The optimiser stays external (`Optim.jl`,
`Optimization.jl`, or any package that accepts a plain callable and an initial
vector); DistributionsInference ships no estimator method itself.

The optimiser's minimiser `z_hat` becomes a fitted object through
[`objective_to_distribution`](@ref)`(prob, z_hat)`, and
[`to_unconstrained`](@ref)`(prob)` gives the start point.
The optimiser call is yours to write.
An [`UnconstrainedLogDensity`](@ref) is accepted too, with the same objective.

This has no method until `Bijectors` is loaded; the implementation lives in
the `DistributionsInferenceBijectorsExt` extension.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors

struct OptimLeaf
    shape::Float64
    scale::Float64
end

Distributions.logpdf(d::OptimLeaf, y::Real) = logpdf(Gamma(d.shape, d.scale), y)

function DistributionsInference.parameter_rows(d::OptimLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct(d::OptimLeaf, x::AbstractVector)
    return OptimLeaf(x[1], d.scale)
end

leaf = OptimLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2, 2.8, 1.9]
prob = distribution_to_logdensity(leaf, data)
f = logdensity_to_objective(prob)
# `f` is a plain callable, ready for any external optimiser.
isfinite(f([0.0]))

# output

true
```

# See also
- [`to_constrained`](@ref): the unconstrained transform this composes.
- [`distribution_to_logdensity`](@ref), [`logdensity`](@ref): the underlying
  objective.
- [`objective_to_distribution`](@ref): the minimiser back to a fitted object.

## `objective_to_distribution`



Rebuild a fitted distribution from an optimiser's minimiser.

`objective_to_distribution(prob, z)` closes the round trip
[`logdensity_to_objective`](@ref) opens: it maps the unconstrained point `z` an
optimiser returned back to the constrained scale with [`to_constrained`](@ref)
and rebuilds a concrete object there via [`reconstruct`](@ref). What comes back
is the same kind of object `prob` was assembled from, not a parameter vector.

This has no method until `Bijectors` is loaded; the implementation lives in
the `DistributionsInferenceBijectorsExt` extension.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).
- `z`: an unconstrained flat vector of length
  [`flat_dimension`](@ref)`(prob.obj)`, e.g. an optimiser's minimiser.

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors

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

function DistributionsInference.reconstruct(d::MinimiserLeaf, x::AbstractVector)
    return MinimiserLeaf(x[1], d.scale)
end

leaf = MinimiserLeaf(2.0, 1.0)
prob = distribution_to_logdensity(leaf, [1.5, 2.0, 3.2])
round(objective_to_distribution(prob, [0.5]).shape; digits = 6)

# output

1.648721
```

# See also
- [`logdensity_to_objective`](@ref): the objective whose minimiser this reads.
- [`to_constrained`](@ref), [`reconstruct`](@ref): the two steps it composes.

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

## `parameter_rows`



The scalar parameter rows of a fittable object.

`parameter_rows(obj)` returns an iterable of rows, one per scalar parameter of
`obj`, each a `NamedTuple` with fields:

- `name`: a `Symbol` identifying the parameter (a dotted path for a nested
  parameter, e.g. `Symbol("onset.shape")`).
- `value`: the parameter's current value.
- `prior`: the attached prior (a `UnivariateDistribution`) if the parameter is
  estimated, or `nothing` if it is fixed at `value`.
- `support`: the `(lower, upper)` bounds of the parameter's admissible domain.

A parameter estimated under an object-dependent prior (e.g. a hierarchical
population term whose log-density depends on other reconstructed parameters,
not on `value` alone) also carries `prior = nothing` at the row level — the
same as a fixed parameter — and is scored instead through
[`extra_logprior`](@ref). This keeps the row schema to exactly these four
fields for every parameter kind. A type with such rows must give its own
[`estimated_rows`](@ref)/[`flat_dimension`](@ref) methods (the generic
defaults below treat `prior === nothing` as fixed and would otherwise drop it
from the flat vector).

Every fittable object implements this with its own method;
[`estimated_rows`](@ref), [`flat_dimension`](@ref) and the engine's
[`distribution_to_logdensity`](@ref) are built on it. A bare `AbstractVector` of
already-built rows is its own `parameter_rows`, so a literal row list can
stand in for a fittable object without a wrapping type.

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
- [`reconstruct`](@ref): the companion hook, flat vector -> concrete object.



Parameter rows for a standard `Distributions.jl` family, every parameter
estimated under a default prior.

`parameter_rows(d)` for a `Normal`, `LogNormal`, `Gamma`, `Weibull`,
`Exponential`, `Beta`, `NegativeBinomial`, `Poisson` or `Uniform` returns one
row per scalar parameter, named after the family's own fields with Greek
letters spelt in Latin (`Gamma` is `:alpha` and `:theta`, `Normal` is `:mu` and
`:sigma`, `Exponential` is `:theta`). Each row's `support` is the parameter's
own admissible domain and its `prior` is [`default_prior`](@ref), so a
distribution is fittable as it stands. Use [`with_priors`](@ref) to override a
prior, and [`reconstruct`](@ref) to rebuild the family from a flat vector.

A family not listed here, or a distribution built from others, opts in by
implementing `parameter_rows` and `reconstruct` itself.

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
- [`reconstruct`](@ref): rebuild the distribution from a flat vector.

## `reconstruct`



Reconstruct a concrete fittable object from an estimated flat parameter
vector.

`reconstruct(obj, x)` returns a new object of the same kind as `obj` with each
estimated parameter (an [`estimated_rows`](@ref)`(obj)` row, in
[`parameter_rows`](@ref) order) taken from `x`, and every fixed parameter held
at its value in `obj`. `x` is [`flat_dimension`](@ref)`(obj)` long — empty
when `obj` estimates nothing, in which case `reconstruct(obj, x) == obj`.

This is the companion hook every fittable object implements with its own
method, alongside [`parameter_rows`](@ref). The engine's
[`logdensity`](@ref) calls it once per evaluation to score the observations
against the object collapsed at `x`.

An estimated field's type must stay generic (e.g. `shape::S`, not
`shape::Float64`): a gradient-based sampler threads a tracer number (a
`ForwardDiff.Dual`, a `ReverseDiff.TrackedReal`, ...) through `x`, and a
concrete field rejects it with an opaque `MethodError` from inside `obj`'s own
constructor. Both call sites (`logdensity` and the `DynamicPPL` extension's
turing model) guard this ahead of time with a named `ArgumentError` instead.
A `Union`-typed field (e.g. `Union{Float64, Missing}`) is a false negative of
that guard: `isconcretetype` is `false` for a `Union`, so it reads as already
generic even though it cannot hold a tracer either.

# Arguments
- `obj`: the fittable object whose structure is rebuilt.
- `x`: an estimated flat vector of length [`flat_dimension`](@ref)`(obj)`.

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

function DistributionsInference.reconstruct(d::DemoLeaf, x::AbstractVector)
    return DemoLeaf(x[1], d.scale)
end

rebuilt = DistributionsInference.reconstruct(DemoLeaf(2.0, 1.0), [3.5])
(rebuilt.shape, rebuilt.scale)

# output

(3.5, 1.0)
```

# See also
- [`parameter_rows`](@ref): the row inventory whose order fixes `x`'s layout.
- [`distribution_to_logdensity`](@ref): the engine assembler built on
  `reconstruct`.

## `template`



The template fittable object a [`FitLogDensity`](@ref) was assembled from.

`template(prob)` is the accessor onto `prob`'s `obj` field: the structure
[`reconstruct`](@ref) rebuilds. An engine author reaches it through this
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

An estimated row with no per-row prior (`prior === nothing`, scored instead
through [`extra_logprior`](@ref) — an object-dependent prior, e.g. a
hierarchical population term; see [`parameter_rows`](@ref)) has no
distribution to build a bijector from, so it is rejected with a clear
`ArgumentError`, mirroring [`distribution_to_turing`](@ref)'s rejection of the
same row kind. A type needing an unconstrained transform for such a row
supplies its own [`to_constrained`](@ref) method.

This has no method until `Bijectors` is loaded; the prior-driven transform
lives in the `DistributionsInferenceBijectorsExt` extension.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).
- `z`: an unconstrained flat vector of length
  [`flat_dimension`](@ref)`(prob.obj)`.

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors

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

function DistributionsInference.reconstruct(
        d::ConstrainedLeaf, x::AbstractVector
    )
    return ConstrainedLeaf(x[1], d.scale)
end

leaf = ConstrainedLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]
prob = distribution_to_logdensity(leaf, data)
# An unconstrained draw maps to the constrained (positive) shape plus a
# log-Jacobian.
x, logjac = DistributionsInference.to_constrained(prob, [0.0])
x

# output

1-element Vector{Float64}:
 1.0
```

# See also
- [`distribution_to_logdensity`](@ref): assemble `prob`.
- [`logdensity`](@ref): the constrained-scale density this transform feeds.
- [`parameter_rows`](@ref), [`reconstruct`](@ref): the fit protocol this reads.

## `to_unconstrained`



Map constrained estimated parameters to the unconstrained scale.

`to_unconstrained(prob, x)` is the forward direction of
[`to_constrained`](@ref): the unconstrained vector `z` whose constrained image
is `x`, built per row from [`FitLogDensity`](@ref)'s stored `flat_priors` (each
estimated row's `Bijectors.bijector(prior)`). No log-Jacobian comes back, since
the value of the transform is what a caller wants here — most often a starting
point for an optimiser at the parameter values the template already carries,
rather than an arbitrary zero.

An estimated row with no per-row prior (`prior === nothing`, scored instead
through [`extra_logprior`](@ref)) has no distribution to build a bijector from
and is rejected with an `ArgumentError`, exactly as in [`to_constrained`](@ref).

This has no method until `Bijectors` is loaded; the prior-driven transform
lives in the `DistributionsInferenceBijectorsExt` extension.

# Arguments
- `prob`: the assembled [`FitLogDensity`](@ref).
- `x`: a constrained estimated flat vector of length
  [`flat_dimension`](@ref)`(prob.obj)`.

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors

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
prob = distribution_to_logdensity(leaf, [1.5, 2.0, 3.2])
# The positive shape maps onto the whole real line.
round.(DistributionsInference.to_unconstrained(prob, [2.0]); digits = 6)

# output

1-element Vector{Float64}:
 0.693147
```

# See also
- [`to_constrained`](@ref): the inverse, plus its log-Jacobian.
- [`logdensity_to_objective`](@ref): the objective this point starts.



The unconstrained start point at the template's own parameter values.

`to_unconstrained(prob)` is [`to_unconstrained`](@ref)`(prob, x)` at the
estimated values the template object already carries, in
[`estimated_rows`](@ref) order.
It is the natural start point for an optimiser: no vector to write by hand, and
every value is one the object was built with.
`prob` is a [`FitLogDensity`](@ref) or the [`UnconstrainedLogDensity`](@ref)
from `distribution_to_logdensity(obj, data; unconstrained = true)`.

A template value on the boundary of its prior's support (a zero rate, a zero or
one probability) has no unconstrained image, and Bijectors raises its own error
for it.

This has no method until `Bijectors` is loaded.

# Examples
```jldoctest
using DistributionsInference, Distributions, Bijectors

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

prob = distribution_to_logdensity(StartLeaf(2.0, 1.0), [1.5, 2.0])
round.(DistributionsInference.to_unconstrained(prob); digits = 6)

# output

1-element Vector{Float64}:
 0.693147
```

## `with_priors`



A fittable wrapper that overrides some priors of an object.

`with_priors(obj; priors)` returns a `WithPriors`: it carries `obj`'s
[`parameter_rows`](@ref) with the `priors` overrides applied, and its
[`reconstruct`](@ref) is `obj`'s own, so a fitted result is `obj`'s own kind of
object (a `Gamma` stays a `Gamma`). The wrapper is passed to every verb in
place of `obj`: [`distribution_to_logdensity`](@ref),
[`distribution_to_turing`](@ref), [`distribution_to_wren`](@ref),
[`inference_to_distribution`](@ref).

An override keys a row's dotted `name` and replaces that row's prior. It can
only act on a row `obj` already estimates, because `obj`'s `reconstruct` reads
exactly the estimated rows: naming a row `obj` holds fixed (for example the
thinning probability `p` of a `thin` layer, whose `prior` is `nothing`) or a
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
fitted = DistributionsInference.reconstruct(template, [3.0, 1.5])
(fitted isa Gamma, fitted.α, fitted.θ)

# output

(true, 3.0, 1.5)
```

# See also
- [`default_prior`](@ref): the support-derived per-row default.
- [`parameter_rows`](@ref): the row inventory read and replaced.
