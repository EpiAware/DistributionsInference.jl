# Sampling with Turing

The log-density is PPL-neutral, so `DynamicPPL` is a layer on top of it. Loading `DynamicPPL` activates [`distribution_to_turing`](/lib/public#DistributionsInference.distribution_to_turing) (alias [`dist_to_turing`](/lib/public#DistributionsInference.dist_to_turing)), which wraps the same problem as a `DynamicPPL` model: each estimated row becomes a named site drawn from its own prior, and the data likelihood is added from the distribution rebuilt at the draw.

This tutorial builds the `DynamicPPL` model for the delay distribution from [Fitting a custom distribution](/tutorials/custom-distribution#custom-distribution), inspects its sites and conditioned log-joint density, and reads a `VarName`-keyed `FlexiChain` back with the same readback verbs.

```julia
using DistributionsInference, Distributions, Random
using DynamicPPL
using DynamicPPL: VarName, @varname
using FlexiChains: FlexiChains, FlexiChain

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

function DistributionsInference.reconstruct(d::ToyDelay, x::AbstractVector)
    return ToyDelay(x[1], oftype(x[1], d.scale))
end

delay = ToyDelay(2.0, 2.5)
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

## The model

`distribution_to_turing` takes the distribution and its data, exactly as `distribution_to_logdensity` does. Its sites are the estimated rows, named as the protocol named them under the model's prefix (`d` by default, set with the `prefix` keyword). The fixed `scale` row has no prior, so it is not a site.

```julia
model = distribution_to_turing(delay, data)
keys(VarInfo(model))
```

```ansi
1-element Vector{AbstractPPL.VarName}:
 d.shape
```

Conditioning at a draw evaluates the exact same log-posterior as [`distribution_to_logdensity`](/lib/public#DistributionsInference.distribution_to_logdensity).

```julia
conditioned = DynamicPPL.condition(model, @varname(d.shape) => 2.2)
DynamicPPL.logjoint(conditioned, VarInfo(conditioned))
```

```ansi
-6.016323025496437
```

The model is all `distribution_to_turing` builds. With `Turing` installed, sample it with `Turing`'s own `sample`:

```julia
using Turing
using FlexiChains: FlexiChain
chain = sample(dist_to_turing(delay, data), NUTS(), 500;
    chain_type = FlexiChain{VarName}, progress = false)
```

For live NUTS sampling in this environment, use [Sampling with Wren](/tutorials/wren#wren-sampling).

## Reading a VarName chain back

The sites are keyed by the same dotted names the protocol declared, under the model's prefix, so [`inference_to_distribution`](/lib/public#DistributionsInference.inference_to_distribution) reads a `VarName`-keyed chain exactly as it reads a hand-rolled chain.

```julia
draws = rand(Random.Xoshiro(1), LogNormal(log(2.0), 0.2), 200)
chain = FlexiChain{VarName}(
    200, 1,
    Dict{FlexiChains.ParameterOrExtra{<:VarName}, Matrix}(
        FlexiChains.Parameter(@varname(d.shape)) => reshape(draws, 200, 1)
    )
)

inference_to_distribution(delay, chain, mean).shape
```

```ansi
2.037883607219157
```

Keeping every draw with `each = true` gives a posterior-predictive summary.

```julia
fits = inference_to_distribution(delay, chain; each = true)
quantile([mean(Weibull(d.shape, d.scale)) for d in fits], [0.025, 0.5, 0.975])
```

```ansi
3-element Vector{Float64}:
 2.214017696073049
 2.219329017205318
 2.32200613746288
```

## A different likelihood

`distribution_to_turing` takes the same `loglik` reducer as [`distribution_to_logdensity`](/lib/public#DistributionsInference.distribution_to_logdensity).

```julia
weighted_loglik(obj, records) = sum(w * logpdf(obj, y) for (y, w) in records)
counts = [(1.5, 12.0), (2.0, 30.0), (3.2, 8.0), (1.8, 21.0), (2.6, 15.0)]
weighted_model = distribution_to_turing(delay, counts; loglik = weighted_loglik)
keys(VarInfo(weighted_model))
```

```ansi
1-element Vector{AbstractPPL.VarName}:
 d.shape
```

## Next
- [Sampling with Wren](/tutorials/wren#wren-sampling) runs `Wren.nuts` end-to-end on the same distribution and likelihood reducer.

- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) runs inference over a `ComposedDistributions` tree.

- [Public API](/lib/public#public-api) lists the rest of the protocol.
