# Fitting a custom distribution

A distribution written by hand becomes fittable by answering two questions: what are its scalar parameters, and how does it rebuild itself from a flat vector. Nothing else changes.

This tutorial writes those two methods for a Weibull-backed delay, samples the posterior with a plain Metropolis sampler and reads the draws back onto the distribution. It then swaps the likelihood for a survival one and finds a maximum-a-posteriori point with an external optimiser.

```julia
using DistributionsInference, Distributions, Random
```

## Declaring the parameters

[`parameter_rows`](/lib/public#DistributionsInference.parameter_rows) returns one row per scalar parameter, carrying its name, current value, prior and support. A row with a prior is estimated; a row with `prior = nothing` is held fixed. [`reconstruct_rows`](/lib/public#DistributionsInference.reconstruct_rows) is the one place the type says how to rebuild itself from the flat vector the engine works over.

```julia
struct ToyDelay{T <: Real}
    shape::T
    scale::T
end

function Distributions.logpdf(d::ToyDelay, y::Real)
    return logpdf(Weibull(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::ToyDelay)
    return [
        (
            name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf),
        ),
        (
            name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf),
        ),
    ]
end

function DistributionsInference.reconstruct_rows(d::ToyDelay, x::AbstractVector)
    return ToyDelay(x[1], oftype(x[1], d.scale))
end

delay = ToyDelay(2.0, 2.5)
data = [1.5, 2.0, 3.2, 1.8, 2.6]

parameter_rows(delay)
```

```ansi
2-element Vector{NamedTuple{(:name, :value, :prior, :support)}}:
 (name = :shape, value = 2.0, prior = LogNormal(0.6931471805599453, 0.2), support = (0.0, Inf))
 (name = :scale, value = 2.5, prior = nothing, support = (0.0, Inf))
```

The fields are typed `T <: Real` and the fixed `scale` is rebuilt through `oftype`, so `reconstruct_rows` returns whatever number type it is handed. A gradient-based sampler differentiates through this call and passes a dual number rather than a `Float64`; a concretely typed field would reject it.

```julia
DistributionsInference.reconstruct_rows(delay, [1 // 2])
```

```ansi
Main.var"Main".ToyDelay{Rational{Int64}}(1//2, 5//2)
```

## Scoring a parameter vector

[`distribution_to_logdensity`](/lib/public#DistributionsInference.distribution_to_logdensity) packages the distribution and the data into a log-density over the estimated rows alone, and [`flat_dimension`](/lib/public#DistributionsInference.flat_dimension) counts them.

```julia
prob = distribution_to_logdensity(delay, data)
DistributionsInference.flat_dimension(delay)
```

```ansi
1
```

[`logdensity`](/lib/public#DistributionsInference.logdensity) adds the prior's log-density at that value to the data likelihood of the distribution rebuilt there.

```julia
DistributionsInference.logdensity(prob, [2.0])
```

```ansi
-6.133158008868996
```

## Sampling the log-density directly

`prob` implements the `LogDensityProblems` interface, so any consumer of that interface can drive it. `distribution_to_logdensity(...; unconstrained = true)` gives the same problem on the unconstrained scale, with the transform's log-Jacobian included, so a random-walk proposal can never land outside `shape`'s positive support in the first place, with no hand-written `-Inf` guard. It needs `Bijectors`. The sampler is yours: a short random-walk Metropolis loop is enough here.

```julia
using Bijectors, LogDensityProblems

uprob = distribution_to_logdensity(delay, data; unconstrained = true)

function random_walk(rng, prob, z, niters; stepsize = 0.2)
    lp = LogDensityProblems.logdensity(prob, z)
    draws = Vector{Vector{Float64}}(undef, niters)
    for i in 1:niters
        proposal = z .+ stepsize .* randn(rng, length(z))
        lp_new = LogDensityProblems.logdensity(prob, proposal)
        if log(rand(rng)) < lp_new - lp
            z, lp = proposal, lp_new
        end
        draws[i] = copy(z)
    end
    return draws
end

z_draws = random_walk(
    Random.Xoshiro(1), uprob, DistributionsInference.to_unconstrained(uprob), 3000
)
```

```ansi
3000-element Vector{Vector{Float64}}:
 [0.6790305527691657]
 [0.6790305527691657]
 [0.9120053674746696]
 [0.9120053674746696]
 [0.7034548838964503]
 [0.6070045008146272]
 [0.7031427837236232]
 [0.9900652940664065]
 [1.038835028771177]
 [0.9681432167339667]
 ⋮
 [0.6607134353078289]
 [0.7026935820577349]
 [0.8736793537078246]
 [0.8332507863702754]
 [0.8332507863702754]
 [0.8332507863702754]
 [0.8694570956824709]
 [0.8990492910651466]
 [0.9310372090839248]
```

The draws are on the unconstrained scale. `to_constrained` maps them back, and `draws_to_chain` keys them by the estimated rows' dotted names, the naming contract every readback verb here uses.

```julia
constrained_draws = [first(DistributionsInference.to_constrained(uprob, z)) for z in z_draws[1001:end]]
chain = DistributionsInference.draws_to_chain(delay, constrained_draws)
```

```ansi
[90m╭─[39m[0m[1mFlexiChain (2000 iterations, 1 chain)[22m[90m ───────────────────────────────────────[39m[90m╮[39m
[90m│[39m [38;5;209m↓ iter  = 1:2000[39m                                                             [90m│[39m
[90m│[39m [38;5;32m→ chain = 1:1[39m                                                                [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (1)[22m[90m ── Symbol[39m                                                     [90m│[39m
[90m│[39m  [32mFloat64[39m  shape                                                              [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (0)[22m                                                                   [90m│[39m
[90m│[39m [90m (none)[39m                                                                      [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

A gradient-based sampler such as `Wren.nuts` or `Turing` samples the model from [`distribution_to_wren`](/lib/public#DistributionsInference.distribution_to_wren) or [`distribution_to_turing`](/lib/public#DistributionsInference.distribution_to_turing) instead, as the next two tutorials show.

## Reading the fit back onto the distribution

[`inference_to_distribution`](/lib/public#DistributionsInference.inference_to_distribution) reduces the chain straight back to a `ToyDelay`, the reduction (here the posterior mean) positional.

```julia
fitted = inference_to_distribution(delay, chain, mean)
fitted.shape
```

```ansi
2.2667300871074847
```

The fixed row came back at its template value.

```julia
fitted.scale
```

```ansi
2.5
```

`each = true` keeps every draw instead of reducing them, for a per-draw posterior-predictive summary.

```julia
all_fitted = inference_to_distribution(delay, chain; each = true)
quantile([mean(Weibull(d.shape, d.scale)) for d in all_fitted], [0.025, 0.975])
```

```ansi
2-element Vector{Float64}:
 2.214017293167714
 2.2500504833601456
```

## Swapping the likelihood

`loglik` is any reducer `(obj, data) -> Real`. Right-censored records, known only to exceed a bound, score through `logccdf` rather than `logpdf`.

```julia
function survival_loglik(obj, records)
    return sum(y -> logccdf(Weibull(obj.shape, obj.scale), y), records)
end
bounds = [1.0, 1.5, 2.0]
survival_prob = distribution_to_logdensity(
    delay, bounds;
    loglik = survival_loglik
)
DistributionsInference.logdensity(survival_prob, [2.0])
```

```ansi
-1.162647801330518
```

The parameter inventory, the priors and the readback never see the reducer, so everything above works unchanged.

```julia
survival_uprob = distribution_to_logdensity(
    delay, bounds; loglik = survival_loglik, unconstrained = true
)
survival_draws = random_walk(
    Random.Xoshiro(1), survival_uprob,
    DistributionsInference.to_unconstrained(survival_uprob), 3000
)
survival_chain = DistributionsInference.draws_to_chain(
    delay,
    [first(DistributionsInference.to_constrained(survival_uprob, z)) for z in survival_draws[1001:end]]
)
inference_to_distribution(delay, survival_chain, mean).shape
```

```ansi
2.0828390973465427
```

`logccdf` for a `Weibull` differentiates, so [Sampling with Wren](/tutorials/wren#wren-sampling) hands this same reducer to `Wren.nuts`. A reducer that draws random replicates internally to marginalise a latent variable is noisy as well as usually non-differentiable, so keep it on a gradient-free sampler and raise its replicate count until the posterior summary stops moving.

## A point estimate instead of a posterior

The unconstrained log-density is an unnormalised target, so an optimiser can find its mode directly. [`to_unconstrained`](/lib/public#DistributionsInference.to_unconstrained)`(prob)` gives the start point from the template's own parameter values, the optimiser minimises the negative log-density, and [`objective_to_distribution`](/lib/public#DistributionsInference.objective_to_distribution) maps the minimiser back onto a `ToyDelay`. The optimiser is the caller's choice; `Optim` is used here.

```julia
using Optim

z0 = DistributionsInference.to_unconstrained(uprob)
result = Optim.optimize(
    z -> -LogDensityProblems.logdensity(uprob, z), z0, LBFGS()
)
map_fit = objective_to_distribution(uprob, Optim.minimizer(result))
map_fit.shape
```

```ansi
2.2712643851493333
```

[`logdensity_to_objective`](/lib/public#DistributionsInference.logdensity_to_objective) wraps the same negation as a callable when that reads better.

```julia
f = logdensity_to_objective(uprob)
f(z0) == -LogDensityProblems.logdensity(uprob, z0)
```

```ansi
true
```

That is the maximum-a-posteriori point, because `logdensity` always adds an estimated row's own prior. Maximum likelihood needs a prior flat enough to leave the likelihood alone.

```julia
struct ToyDelayML{T <: Real}
    shape::T
    scale::T
end

function Distributions.logpdf(d::ToyDelayML, y::Real)
    return logpdf(Weibull(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::ToyDelayML)
    return [
        (
            name = :shape, value = d.shape,
            prior = LogNormal(0.0, 100.0), support = (0.0, Inf),
        ),
        (name = :scale, value = d.scale, prior = nothing, support = (0.0, Inf)),
    ]
end

function DistributionsInference.reconstruct_rows(d::ToyDelayML, x::AbstractVector)
    return ToyDelayML(x[1], oftype(x[1], d.scale))
end

ml_prob = distribution_to_logdensity(
    ToyDelayML(2.0, 1.0), data; unconstrained = true
)
ml_result = Optim.optimize(
    z -> -LogDensityProblems.logdensity(ml_prob, z),
    DistributionsInference.to_unconstrained(ml_prob), LBFGS()
)
objective_to_distribution(ml_prob, Optim.minimizer(ml_result)).shape
```

```ansi
0.9665449258429817
```

The data pull the shape above the prior mean of 2 either way, and the diffuse prior pulls it back less.

## Next
- [Sampling with Wren](/tutorials/wren#wren-sampling) fits this same distribution with `Wren.nuts` and reads the chain back with the same calls.

- [Sampling with Turing](/tutorials/turing#turing-sampling) shows the corresponding `DynamicPPL` model interface (`distribution_to_turing`).

- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) runs both routes against a tree built by `ComposedDistributions`. Its extension writes the protocol methods.

- [Public API](/lib/public#public-api) lists the rest of the protocol ([`with_priors`](/lib/public#DistributionsInference.with_priors), [`estimated_rows`](/lib/public#DistributionsInference.estimated_rows), [`extra_logprior`](/lib/public#DistributionsInference.extra_logprior)).
