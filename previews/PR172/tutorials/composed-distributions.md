# Fitting a composed distribution

A tree built with [ComposedDistributions](https://composeddistributions.epiaware.org/dev/) is fittable as it stands. Loading both packages activates an extension that maps the tree's own `composed_to_table` onto this package's row schema, so every verb from [Fitting a custom distribution](/tutorials/custom-distribution#custom-distribution) works on the tree.

This tutorial fits a two-event pathway through both routes, then fits a partially pooled tree.

```julia
using DistributionsInference, Distributions, Random
using ComposedDistributions
using ComposedDistributions: compose, uncertain, pool, event

tree = compose(
    (
        onset_admit = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)),
        admit_death = LogNormal(0.5, 0.4),
    )
)
```

```ansi
Parallel (2 branches)
├─ onset_admit: uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.6931471805599453, 0.2))
└─ admit_death: LogNormal(0.5, 0.4)

```

## What the tree declares

[`parameter_rows`](/lib/public#DistributionsInference.parameter_rows) reports every parameter in the tree, keyed by `edge.parameter`. The `onset_admit` shape carries the prior attached by `uncertain`, so it is estimated; everything else has no prior and stays at its value.

```julia
parameter_rows(tree)
```

```ansi
4-element Vector{NamedTuple{(:name, :value, :prior, :support)}}:
 (name = Symbol("onset_admit.alpha"), value = 2.0, prior = LogNormal(0.6931471805599453, 0.2), support = (0.0, Inf))
 (name = Symbol("onset_admit.theta"), value = 1.0, prior = nothing, support = (0.0, Inf))
 (name = Symbol("admit_death.mu"), value = 0.5, prior = nothing, support = (0.0, Inf))
 (name = Symbol("admit_death.sigma"), value = 0.4, prior = nothing, support = (0.0, Inf))
```

One row of the four carries a prior, so the fit has one parameter.

```julia
DistributionsInference.flat_dimension(tree)
```

```ansi
1
```

## Fitting it

A tree simulates the records it scores, so the data here are 200 draws from the tree itself, each a named delay per event. A fit should land near the shape those draws were generated at, 2.

```julia
rng = Xoshiro(1)
tree_data = [rand(rng, tree) for _ in 1:200]
tree_data[1]
```

```ansi
(onset_admit = 2.417469545474557, admit_death = 4.405247894848771)
```

From here the calls are the ones the hand-written distribution used, pointed at `tree`. [`distribution_to_advancedmh`](/lib/public#DistributionsInference.distribution_to_advancedmh) samples on the unconstrained scale, so a tree's own dotted row names come back on the chain with no manual construction and no hand-written support guard.

```julia
using AdvancedMH, Bijectors
using LinearAlgebra: I

dim = DistributionsInference.flat_dimension(tree)
sampler = RWMH(MvNormal(zeros(dim), 0.05^2 * I))

Random.seed!(1)
chain = distribution_to_advancedmh(tree, tree_data, sampler, 2000; burnin = 1000)
fitted = inference_to_distribution(tree, chain, mean)
```

```ansi
Parallel (2 branches)
├─ onset_admit: Gamma(2.126007203289852, 1.0)
└─ admit_death: LogNormal(0.5, 0.4)

```

The fit comes back as a tree, so its nodes are reachable by name.

```julia
event(fitted, :onset_admit)
```

```ansi
Gamma distribution
Parameters:
  α = 2.126007203289852
  θ = 1.0
```

[`distribution_to_wren`](/lib/public#DistributionsInference.distribution_to_wren) samples the same model over a tree, one stochastic parameter block across every estimated row.

```julia
using Wren, ForwardDiff

wren_chain = distribution_to_wren(
    tree, tree_data, 300;
    rng = Random.Xoshiro(1)
)
event(inference_to_distribution(tree, wren_chain, mean), :onset_admit)
```

```ansi
Gamma distribution
Parameters:
  α = 2.134465032463369
  θ = 1.0
```

## Partial pooling

`pool` ties a parameter across branches through a shared population distribution, so three districts share what they know about their delay without being forced to agree.

```julia
population = uncertain(
    LogNormal(log(2.0), 0.3);
    mu = Normal(log(2.0), 0.2),
    sigma = truncated(Normal(0.0, 0.3); lower = 0.0)
)
pooled = compose(
    (
        north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district, population)),
        east = uncertain(Gamma(2.0, 1.0); alpha = pool(:district, population)),
        south = uncertain(Gamma(2.0, 1.0); alpha = pool(:district, population)),
    )
)

[row.name for row in DistributionsInference.estimated_rows(pooled)]
```

```ansi
5-element Vector{Symbol}:
 Symbol("district.mu")
 Symbol("district.sigma")
 Symbol("north.alpha.z")
 Symbol("east.alpha.z")
 Symbol("south.alpha.z")
```

A location-scale population is reparameterised non-centred, so what is estimated is the population's two hyperparameters and one standard normal offset per district. The estimation boundary moved and the fitting code is unchanged.

```julia
pooled_data = [rand(rng, pooled) for _ in 1:200]
pooled_chain = distribution_to_wren(
    pooled, pooled_data, 300;
    rng = Random.Xoshiro(1),
    init = Wren.FromUnconstrainedInterval(-0.1, 0.1),
    initial_stepsize = 0.01
)
```

```ansi
[90m╭─[39m[0m[1mFlexiChain (300 iterations, 1 chain)[22m[90m ────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [38;5;209m↓ iter  = 1:300[39m                                                              [90m│[39m
[90m│[39m [38;5;32m→ chain = 1:1[39m                                                                [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (1)[22m[90m ── VarNames.VarName[39m                                           [90m│[39m
[90m│[39m  [32m@NamedTuple{var"district.mu"::Float64, …[39m  θ                                 [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (10)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64                                 [39m  step_size, acceptance_rate        [90m│[39m
[90m│[39m                                            log_density, logprior             [90m│[39m
[90m│[39m                                            loglikelihood, logjoint           [90m│[39m
[90m│[39m  [32mInt64                                   [39m  tree_depth                        [90m│[39m
[90m│[39m  [32mBool                                    [39m  is_divergent, is_max_depth        [90m│[39m
[90m│[39m  [32mComposedDistributions.Parallel{(:north,…[39m  return_value                      [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

The readback puts the offsets back through the population, so a district's shape comes out rather than its offset.

```julia
event(inference_to_distribution(pooled, pooled_chain, mean), :north)
```

```ansi
Gamma distribution
Parameters:
  α = 1.9678748446219383
  θ = 1.0
```

## The one tree PPL samplers refuse

A centred pool scores its members against the reconstructed population rather than against a fixed prior of their own, and neither `Wren` nor `DynamicPPL` has a sampling path for that yet. `distribution_to_wren` (like `distribution_to_turing`) says so instead of mis-scoring the model.

```julia
centred_pool() = pool(:region, LogNormal(log(2.0), 0.3); noncentred = false)
centred = compose(
    (
        north = uncertain(Gamma(2.0, 1.0); alpha = centred_pool()),
        south = uncertain(Gamma(2.0, 1.0); alpha = centred_pool()),
    )
)

centred_data = [rand(rng, centred) for _ in 1:200]

try
    distribution_to_wren(centred, centred_data)
catch err
    println(sprint(showerror, err))
end
```

```ansi
ArgumentError: distribution_to_wren does not support estimated parameter(s) [Symbol("north.alpha"), Symbol("south.alpha")] with no fixed `~` prior (scored instead through `extra_logprior`, an object-dependent prior term whose sampling path does not exist here). Sample with `distribution_to_logdensity(obj, data)` + LogDensityProblemsAD instead.
```

The log-density route has no such gap. A centred row's `extra_logprior` term has no per-row prior of its own, so [`distribution_to_advancedmh`](/lib/public#DistributionsInference.distribution_to_advancedmh) cannot build its unconstrained transform from it either — the same limitation `distribution_to_turing` has, for the same reason. [`distribution_to_logdensity`](/lib/public#DistributionsInference.distribution_to_logdensity) plus a gradient-free sampler driven by hand, on the _constrained_ scale directly, has no such gap; the trade is the hand-written `-Inf` guard a random-walk proposal needs there, since nothing stops it stepping `shape` negative.

```julia
centred_prob = distribution_to_logdensity(centred, centred_data)
centred_model = AdvancedMH.DensityModel() do x
    any(<=(0), x) ? -Inf : DistributionsInference.logdensity(centred_prob, x)
end
centred_sampler = RWMH(MvNormal(zeros(2), 0.05^2 * I))
centred_transitions = sample(
    Xoshiro(1), centred_model, centred_sampler, 2000;
    param_names = ["north.alpha", "south.alpha"], progress = false
)
centred_draws = [t.params for t in centred_transitions][1001:end]
centred_chain = DistributionsInference.draws_to_chain(centred, centred_draws)
event(inference_to_distribution(centred, centred_chain, mean), :north)
```

```ansi
Gamma distribution
Parameters:
  α = 1.907757181953803
  θ = 1.0
```

## Next
- ComposedDistributions' [verb map](https://composeddistributions.epiaware.org/dev/explanation/concepts) covers `compose`, `uncertain`, `pool` and `update`, the verbs that built the trees here.

- [Public API](/lib/public#public-api) lists the protocol this extension implements on a tree's behalf.
