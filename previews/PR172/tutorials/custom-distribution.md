# Fitting a custom distribution

A distribution of your own can be fitted once two methods are written for it: one that lists its parameters, and one that rebuilds it from their values.

```julia
using InferenceAdapters, Distributions, Random
using InferenceAdapters: from_inference, to_logdensity, to_wren
using Wren, ForwardDiff
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Write the distribution

This delay has an unknown shape and scale after a fixed minimum time.

```julia
struct ShiftedDelay{T <: Real} <: ContinuousUnivariateDistribution
    shape::T
    scale::T
    minimum::Float64
end

function Distributions.logpdf(d::ShiftedDelay, y::Real)
    return logpdf(Weibull(d.shape, d.scale), y - d.minimum)
end
```

[`parameter_rows`](/lib/public#InferenceAdapters.parameter_rows) returns one row for each parameter. A parameter with a prior is estimated, and one with `prior = nothing` is fixed.

```julia
function InferenceAdapters.parameter_rows(d::ShiftedDelay)
    positive = (0.0, Inf)
    return [
        (
            name = :shape, value = d.shape,
            prior = LogNormal(0.5, 0.5), support = positive,
        ),
        (
            name = :scale, value = d.scale,
            prior = LogNormal(1.0, 0.5), support = positive,
        ),
        (
            name = :minimum, value = d.minimum,
            prior = nothing, support = positive,
        ),
    ]
end
```

[`reconstruct_rows`](/lib/public#InferenceAdapters.reconstruct_rows) builds the distribution from the values of the estimated parameters. A sampler that uses gradients passes its own number type, so the fields that are estimated must accept any `Real`.

```julia
function InferenceAdapters.reconstruct_rows(
        d::ShiftedDelay, x::AbstractVector
    )
    return ShiftedDelay(x[1], x[2], d.minimum)
end
```

## Fit it

It is now fitted like any other distribution. The data are 100 delays with a shape of 2, a scale of 3 and a minimum of 1.

```julia
delays = 1.0 .+ rand(Xoshiro(1), Weibull(2.0, 3.0), 100)

template = ShiftedDelay(1.5, 2.5, 1.0)
function sample_fit(template, data; kwargs...)
    return Wren.nuts(
        Xoshiro(1), to_wren(template, data; kwargs...), 500, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
end
fits = from_inference(template, sample_fit(template, delays); each = true)

function interval(f, xs)
    at = [f(fit, x) for x in xs, fit in fits]
    return (
        x = xs, lower = [quantile(row, 0.05) for row in eachrow(at)],
        upper = [quantile(row, 0.95) for row in eachrow(at)],
    )
end
draw(
    data((; delays)) * mapping(:delays) *
        histogram(; bins = 0:1:10, normalization = :pdf) *
        visual(color = (:grey, 0.4)) +
        data(interval((d, t) -> exp(logpdf(d, t)), collect(0.0:0.05:10.0))) *
        mapping(:x, :lower, :upper) *
        visual(Band, color = (:steelblue, 0.5));
    axis = (xlabel = "Delay (days)", ylabel = "Density")
)
```

![](rfqqosk.png){width=600px height=450px}

The band holds 90% of the fitted densities.

## Use your own likelihood

`loglik` takes a function of the distribution and the data. Here some patients are still waiting, so their delay is only known to be longer than the time they were followed for.

```julia
records = [(time = min(y, 4.0), waiting = y > 4.0) for y in delays]
function followed_loglik(d, records)
    delay = Weibull(d.shape, d.scale)
    return sum(records) do r
        t = r.time - d.minimum
        r.waiting ? logccdf(delay, t) : logpdf(delay, t)
    end
end

from_inference(
    template, sample_fit(template, records; loglik = followed_loglik), mean
)
```

```ansi
ShiftedDelay distribution
Parameters:
  shape   = 1.7843553465702808
  scale   = 3.401782391950899
  minimum = 1.0
```

A type that always scores its data this way can say so once, with a [`default_loglik`](/lib/public#InferenceAdapters.default_loglik) method, and then no `loglik` is needed.

## Find the most likely values

For a point estimate, [`to_logdensity`](/lib/public#InferenceAdapters.to_logdensity) gives a function for an optimiser. With `unconstrained = true` it takes values on the whole real line, and [`from_inference`](/lib/public#InferenceAdapters.from_inference) converts them back.

```julia
using Bijectors
using Optim: Optim, LBFGS
using InferenceAdapters: logdensity, to_unconstrained

function most_likely(template, data; kwargs...)
    problem = to_logdensity(template, data; unconstrained = true, kwargs...)
    result = Optim.optimize(
        z -> -logdensity(problem, z), to_unconstrained(problem), LBFGS()
    )
    return from_inference(problem, Optim.minimizer(result))
end

most_likely(template, delays)
```

```ansi
ShiftedDelay distribution
Parameters:
  shape   = 1.9814007412814725
  scale   = 3.1953379871034184
  minimum = 1.0
```

## A parameter that is an array

A row can hold an array, with one prior for the whole of it. Here the log mean of a weekly count follows a random walk, built from a step size `sigma` and standard normal steps `z`.

```julia
using LinearAlgebra

struct RandomWalkCounts{S <: Real, V <: AbstractVector}
    sigma::S
    z::V
end
log_mean(d::RandomWalkCounts) = cumsum(d.sigma .* d.z)

function InferenceAdapters.parameter_rows(d::RandomWalkCounts)
    n = length(d.z)
    return [
        (
            name = :sigma, value = d.sigma,
            prior = LogNormal(log(0.5), 0.5), support = (0.0, Inf),
        ),
        (
            name = :z, value = d.z,
            prior = MvNormal(zeros(n), I), support = (-Inf, Inf),
        ),
    ]
end
```

The elements of `z` come after `sigma` in the vector of values.

```julia
function InferenceAdapters.reconstruct_rows(
        d::RandomWalkCounts, x::AbstractVector
    )
    return RandomWalkCounts(x[1], x[2:end])
end

counts = [1, 2, 4, 5, 9, 14, 12, 8]
function count_loglik(d, counts)
    return sum(logpdf.(Poisson.(exp.(log_mean(d))), counts))
end

walk = RandomWalkCounts(0.5, zeros(length(counts)))
walks = from_inference(
    walk, sample_fit(walk, counts; loglik = count_loglik); each = true
)

means = reduce(hcat, [exp.(log_mean(w)) for w in walks])
weekly = (
    week = eachindex(counts), counts = counts,
    lower = [quantile(row, 0.05) for row in eachrow(means)],
    upper = [quantile(row, 0.95) for row in eachrow(means)],
)
draw(
    data(weekly) * (
        mapping(:week, :lower, :upper) * visual(Band, color = (:steelblue, 0.5)) +
            mapping(:week, :counts) * visual(Scatter, color = :black)
    );
    axis = (xlabel = "Week", ylabel = "Count")
)
```

![](zdiwkks.png){width=600px height=450px}

The band is the 90% interval for the mean, and the points are the counts.

A prior such as `Normal(0, 1)` for an array is the prior of every element, and fits faster than an array of them. To give each element its own prior, pass `product_distribution` an array of priors with the same shape as the parameter.

## Next
- [Sampling with Wren](/tutorials/wren#wren-sampling) gives priors to a distribution that already exists.

- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) fits a pathway of several delays.
