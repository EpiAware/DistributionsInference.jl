# Sampling with Wren

The log-density is PPL-neutral, so `Wren` is a layer on top of it. Loading `Wren` activates [`distribution_to_wren`](/lib/public#DistributionsInference.distribution_to_wren) (alias [`dist_to_wren`](/lib/public#DistributionsInference.dist_to_wren)), which wraps the same problem as a `WrenCore.Model` whose stochastic block `θ` draws from a named product prior over the estimated rows, reconstructs the distribution, and adds [`extra_logprior`](/lib/public#DistributionsInference.extra_logprior) plus the data likelihood.

This tutorial fits the delay distribution from [Fitting a custom distribution](/tutorials/custom-distribution#custom-distribution) with NUTS, reads the chain back with the same readback verbs, and swaps in a custom likelihood.

```julia
using DistributionsInference, Distributions, Random
using Wren, ForwardDiff
using FlexiChains: FlexiChains

struct WrenToyDelay{T <: Real}
    shape::T
    scale::T
end

function Distributions.logpdf(d::WrenToyDelay, y::Real)
    return logpdf(Weibull(d.shape, d.scale), y)
end

function DistributionsInference.parameter_rows(d::WrenToyDelay)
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

function DistributionsInference.reconstruct(d::WrenToyDelay, x::AbstractVector)
    return WrenToyDelay(x[1], oftype(x[1], d.scale))
end

delay = WrenToyDelay(2.0, 2.5)
data = [1.5, 2.0, 3.2, 1.8, 2.6]
```

```ansi
5-element Vector{Float64}:
 1.5
 2.0
 3.2
 1.8
 2.6
```

## The model and NUTS sampler

`distribution_to_wren(delay, data)` returns the `WrenCore.Model` and nothing else: sampling is `Wren`'s own call. `Wren.nuts(rng, model, niters, nchains; adtype, progress)` runs the sampler. Because NUTS differentiates through `reconstruct`, `WrenToyDelay` keeps its estimated field generically typed (`T <: Real`). `Wren.nuts` defaults to a reverse-mode Enzyme backend, so this passes `AutoForwardDiff()` explicitly, with `ForwardDiff` loaded.

```julia
model = dist_to_wren(delay, data)
chain = Wren.nuts(
    Random.Xoshiro(1), model, 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
```

```ansi
[90m╭─[39m[0m[1mFlexiChain (500 iterations, 1 chain)[22m[90m ────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [38;5;209m↓ iter  = 1:500[39m                                                              [90m│[39m
[90m│[39m [38;5;32m→ chain = 1:1[39m                                                                [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (1)[22m[90m ── VarNames.VarName[39m                                           [90m│[39m
[90m│[39m  [32m@NamedTuple{shape::Float64}[39m  θ                                              [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (10)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64                                 [39m  step_size, acceptance_rate        [90m│[39m
[90m│[39m                                            log_density, logprior             [90m│[39m
[90m│[39m                                            loglikelihood, logjoint           [90m│[39m
[90m│[39m  [32mInt64                                   [39m  tree_depth                        [90m│[39m
[90m│[39m  [32mBool                                    [39m  is_divergent, is_max_depth        [90m│[39m
[90m│[39m  [32mMain.WrenToyDe…[39m  return_value                      [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

`chain` is `Wren.nuts`'s native `VNChain`, preserving HMC diagnostics and log-density components in `FlexiChains.extras(chain)`.

```julia
FlexiChains.extras(chain)
```

```ansi
10-element Vector{FlexiChains.Extra}:
 Extra(:step_size)
 Extra(:tree_depth)
 Extra(:is_divergent)
 Extra(:is_max_depth)
 Extra(:acceptance_rate)
 Extra(:log_density)
 Extra(:return_value)
 Extra(:logprior)
 Extra(:loglikelihood)
 Extra(:logjoint)
```

## Reading the chain back

[`inference_to_distribution`](/lib/public#DistributionsInference.inference_to_distribution) and [`inference_to_parameters`](/lib/public#DistributionsInference.inference_to_parameters) accept the returned `Wren` chain directly by mapping `θ`'s named fields back onto `delay`'s dotted names.

```julia
inference_to_distribution(delay, chain, mean).shape
```

```ansi
2.30237360100608
```

Keeping every draw with `each = true` gives a posterior-predictive summary.

```julia
fits = inference_to_distribution(delay, chain; each = true)
quantile([mean(Weibull(d.shape, d.scale)) for d in fits], [0.025, 0.5, 0.975])
```

```ansi
3-element Vector{Float64}:
 2.2140206484503753
 2.2169963999764852
 2.2411892634637733
```

## A different likelihood

`distribution_to_wren` accepts the same `loglik` reducer as [`distribution_to_logdensity`](/lib/public#DistributionsInference.distribution_to_logdensity).

```julia
weighted_loglik(obj, records) = sum(w * logpdf(obj, y) for (y, w) in records)
counts = [(1.5, 12.0), (2.0, 30.0), (3.2, 8.0), (1.8, 21.0), (2.6, 15.0)]
weighted_model = distribution_to_wren(delay, counts; loglik = weighted_loglik)
weighted_chain = Wren.nuts(
    Random.Xoshiro(1), weighted_model, 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
inference_to_distribution(delay, weighted_chain, mean).shape
```

```ansi
3.928794870222974
```

## Next
- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) runs `distribution_to_wren` over a `ComposedDistributions` tree.

- [Public API](/lib/public#public-api) lists the rest of the protocol.
