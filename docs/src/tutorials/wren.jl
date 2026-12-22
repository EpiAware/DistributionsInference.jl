# # [Sampling with Wren](@id wren-sampling)
#
# The log-density is PPL-neutral, so `Wren` is a layer on top of it.
# Loading `Wren` activates [`to_wren`](@ref DistributionsInference.to_wren), which wraps
# the same problem as a `WrenCore.Model` whose stochastic block `θ` draws from
# a named product prior over the estimated rows, reconstructs the distribution,
# and adds [`extra_logprior`](@ref DistributionsInference.extra_logprior) plus the data likelihood.
#
# This tutorial fits the delay distribution from
# [Fitting a custom distribution](@ref custom-distribution) with NUTS, reads
# the chain back with the same readback verbs, and swaps in a custom
# likelihood.

using DistributionsInference, Distributions, Random
using DistributionsInference: from_inference, to_wren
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

function DistributionsInference.reconstruct_rows(d::WrenToyDelay, x::AbstractVector)
    return WrenToyDelay(x[1], oftype(x[1], d.scale))
end

delay = WrenToyDelay(2.0, 2.5)
data = [1.5, 2.0, 3.2, 1.8, 2.6]

# ## The model and NUTS sampler
#
# `to_wren(delay, data)` returns the `WrenCore.Model` and nothing
# else: sampling is `Wren`'s own call.
# `Wren.nuts(rng, model, niters, nchains; adtype, progress)` runs the sampler.
# Because NUTS differentiates through `reconstruct_rows`, `WrenToyDelay` keeps its
# estimated field generically typed (`T <: Real`).
# `Wren.nuts` defaults to a reverse-mode Enzyme backend, so this passes
# `AutoForwardDiff()` explicitly, with `ForwardDiff` loaded.

model = to_wren(delay, data)
chain = Wren.nuts(
    Random.Xoshiro(1), model, 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)

# `chain` is `Wren.nuts`'s native `VNChain`, preserving HMC diagnostics and
# log-density components in `FlexiChains.extras(chain)`.

FlexiChains.extras(chain)

# ## Reading the chain back
#
# [`from_inference`](@ref DistributionsInference.from_inference) and [`to_parameters`](@ref DistributionsInference.to_parameters)
# accept the returned `Wren` chain directly by mapping `θ`'s named fields back onto `delay`'s dotted names.

from_inference(delay, chain, mean).shape

# Keeping every draw with `each = true` gives a posterior-predictive summary.

fits = from_inference(delay, chain; each = true)
quantile([mean(Weibull(d.shape, d.scale)) for d in fits], [0.025, 0.5, 0.975])

# ## A different likelihood
#
# `to_wren` accepts the same `loglik` reducer as
# [`to_logdensity`](@ref DistributionsInference.to_logdensity).

weighted_loglik(obj, records) = sum(w * logpdf(obj, y) for (y, w) in records)
counts = [(1.5, 12.0), (2.0, 30.0), (3.2, 8.0), (1.8, 21.0), (2.6, 15.0)]
weighted_model = to_wren(delay, counts; loglik = weighted_loglik)
weighted_chain = Wren.nuts(
    Random.Xoshiro(1), weighted_model, 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
from_inference(delay, weighted_chain, mean).shape

# ## Next
#
# - [Fitting a composed distribution](@ref composed-distributions) runs
#   `to_wren` over a `ComposedDistributions` tree.
# - [Public API](@ref public-api) lists the rest of the protocol.
