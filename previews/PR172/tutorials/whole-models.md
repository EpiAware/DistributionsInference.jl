# Fitting a whole model

A model is often more than one distribution. Here it is a plain Julia function that takes named arguments and returns the distribution of each data point. [`@uncertain`](/lib/public#InferenceAdapters.@uncertain) says which of the arguments are unknown, and the fit gives the same function back with numbers in it.

```julia
using InferenceAdapters, Distributions, Random
using InferenceAdapters: @uncertain, from_inference, logdensity, priors,
    to_logdensity, to_unconstrained, to_wren
using Accessors: @set
using CensoredDistributions: interval_censored
using Wren, ForwardDiff
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Write the model

Cases of an outbreak are reported some days after they fall ill, so the latest days look too low. One function gives the expected cases by day of onset, and another the expected reports for each day of onset and wait.

```julia
growing(; start, growth, days) =
    [start * exp(growth * (day - 1)) for day in 1:days]

function reports(; cases, delay, table)
    whole_days = interval_censored(delay, 1.0)
    return [
        Poisson(cases[row.onset] * pdf(whole_days, row.wait)) for row in table
    ]
end
```

```ansi
reports (generic function with 1 method)
```

`interval_censored` from [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/dev/) gives the chance of each whole number of days. Prefer it to `cdf(delay, wait + 1) - cdf(delay, wait)`, as the gradient of `cdf(LogNormal(mu, sigma), 0.0)` is `NaN`.

On day 20 only the reports made by then have been seen.

```julia
table = [
    (; onset, wait) for onset in 1:20 for wait in 0:9 if onset + wait <= 20
]
```

```ansi
155-element Vector{@NamedTuple{onset::Int64, wait::Int64}}:
 (onset = 1, wait = 0)
 (onset = 1, wait = 1)
 (onset = 1, wait = 2)
 (onset = 1, wait = 3)
 (onset = 1, wait = 4)
 (onset = 1, wait = 5)
 (onset = 1, wait = 6)
 (onset = 1, wait = 7)
 (onset = 1, wait = 8)
 (onset = 1, wait = 9)
 ⋮
 (onset = 17, wait = 1)
 (onset = 17, wait = 2)
 (onset = 17, wait = 3)
 (onset = 18, wait = 0)
 (onset = 18, wait = 1)
 (onset = 18, wait = 2)
 (onset = 19, wait = 0)
 (onset = 19, wait = 1)
 (onset = 20, wait = 0)
```

In the call that makes the model `~` gives a prior and `=` a known value. An argument can be a distribution with unknown parameters, or another function with unknowns of its own.

```julia
model = @uncertain reports(
    cases = growing(
        start ~ LogNormal(2.0, 1.0), growth ~ Normal(0.0, 0.2), days = 20
    ),
    delay = LogNormal(mu ~ Normal(1.0, 0.5), sigma ~ LogNormal(-0.5, 0.5)),
    table = table
)
```

```ansi
reports(cases, delay, table) with
cases.start ~ LogNormal(2.0, 1.0)
cases.growth ~ Normal(0.0, 0.2)
cases.days = 20
delay.mu ~ Normal(1.0, 0.5)
delay.sigma ~ LogNormal(-0.5, 0.5)
```

It prints each unknown with its prior, and each known number, under its full name. The names are those of the lines in [`priors`](/lib/public#InferenceAdapters.priors). Go by these names, and not by the place of a value in the vector that a sampler sees, as the same model written another way can have another order.

## Change the model

`@set` changes a known value or a whole part, or makes an unknown known.

```julia
fixed_spread = @set model.delay.sigma = 0.6
priors(fixed_spread)
```

```ansi
cases.start ~ LogNormal(2.0, 1.0)
cases.growth ~ Normal(0.0, 0.2)
cases.days = 20
delay.mu ~ Normal(1.0, 0.5)
delay.sigma = 0.6
```

A prior is changed with `~`.

```julia
@uncertain model.delay.sigma ~ Exponential(0.5)
```

```ansi
reports(cases, delay, table) with
cases.start ~ LogNormal(2.0, 1.0)
cases.growth ~ Normal(0.0, 0.2)
cases.days = 20
delay.mu ~ Normal(1.0, 0.5)
delay.sigma ~ Exponential(0.5)
```

## Fit it

The data are drawn from the function called with known values.

```julia
truth = (;
    cases = growing(start = 5.0, growth = 0.15, days = 20),
    delay = LogNormal(1.2, 0.5),
)
seen = rand.(Xoshiro(1), reports(; truth..., table))

chain = Wren.nuts(
    Xoshiro(1), to_wren(model, seen), 500, 1;
    adtype = Wren.AutoForwardDiff(), init = Xoshiro(1), progress = false
);
```

[`from_inference`](/lib/public#InferenceAdapters.from_inference) gives the model with numbers in it. Its parts are read by name, and calling it with no arguments gives what the function returns.

```julia
fit = from_inference(model, chain, mean)
fit.delay
```

```ansi
LogNormal distribution
Parameters:
  μ = 1.1941903618400158
  σ = 0.5235575503167265
```

```julia
first(fit(), 3)
```

```ansi
3-element Vector{Distributions.Poisson{Float64}}:
 Poisson(0.04296327448156811)
 Poisson(0.6019936987201783)
 Poisson(0.9840574256956685)
```

With `each = true` there is one for each draw. `fit.cases()` is then the expected cases by day of onset, including those not yet reported.

```julia
fits = from_inference(model, chain; each = true)
cases = [fit.cases()[day] for day in 1:20, fit in fits]
band = (
    day = 1:20, lower = [quantile(row, 0.05) for row in eachrow(cases)],
    upper = [quantile(row, 0.95) for row in eachrow(cases)],
)
reported = (
    day = 1:20, cases = [
        sum(n for (n, row) in zip(seen, table) if row.onset == day)
            for day in 1:20
    ],
)
draw(
    data(reported) * mapping(:day, :cases) *
        visual(BarPlot, color = (:grey, 0.4)) +
        data(band) * mapping(:day, :lower, :upper) *
        visual(Band, color = (:steelblue, 0.5)) +
        data((; day = 1:20, truth.cases)) * mapping(:day, :cases) *
        visual(Lines, linestyle = :dash);
    axis = (xlabel = "Day of onset", ylabel = "Cases")
)
```

![](xmtgdnq.png){width=600px height=450px}

The bars are the cases reported by day 20, the band holds 90% of the fitted cases and the dashed line is what the data were drawn from.

## Two kinds of data

A function that returns a named tuple describes several sets of data at once. What they share is one argument, so it is estimated once from all of them.

```julia
function with_people(; counts, delay, people)
    return (;
        counts = reports(; delay, counts...), people = fill(delay, people),
    )
end

both = @uncertain with_people(
    counts = (; cases = model.cases, table),
    delay = LogNormal(mu ~ Normal(1.0, 0.5), sigma ~ LogNormal(-0.5, 0.5)),
    people = 3
)
```

```ansi
with_people(counts, delay, people) with
counts.cases.start ~ LogNormal(2.0, 1.0)
counts.cases.growth ~ Normal(0.0, 0.2)
counts.cases.days = 20
delay.mu ~ Normal(1.0, 0.5)
delay.sigma ~ LogNormal(-0.5, 0.5)
people = 3
```

The data are given under the same names.

```julia
problem = to_logdensity(both, (; counts = seen, people = [2.5, 3.1, 4.8]));
```

## When the density is `-Inf`

With a very narrow delay, a wait that was seen can have a chance so small that it rounds to 0, and the log density is then `-Inf`.

```julia
narrow = [2.0, 0.0, -3.0, 0.05]
logdensity(to_logdensity(model, seen), narrow)
```

```ansi
-Inf
```

Priors that allow a narrow delay allow this too. A sampler that starts at random in such a place stops at once. With `init = Xoshiro(1)`, as above, Wren draws a start again until the log density is finite. For any other sampler, start from the model's own values, which [`to_unconstrained`](/lib/public#InferenceAdapters.to_unconstrained) gives:

```julia
using Bijectors

unconstrained = to_logdensity(model, seen; unconstrained = true)
to_unconstrained(unconstrained)
```

```ansi
4-element Vector{Float64}:
  2.5
  0.0
  1.0
 -0.37499999999999994
```

## Keep the gradient fast

Give each value inside the function a name of its own, as in `fast` and not as in `slow`. Julia can't tell the type of a variable that is assigned twice and then used in a comprehension, and here the gradient takes five times as long.

```julia
function fast(; cases, delay, table)
    p = pdf.(interval_censored(delay, 1.0), 0:9)
    chances = p ./ sum(p)
    return [Poisson(cases[row.onset] * chances[row.wait + 1]) for row in table]
end

function slow(; cases, delay, table)
    p = pdf.(interval_censored(delay, 1.0), 0:9)
    p = p ./ sum(p)
    return [Poisson(cases[row.onset] * p[row.wait + 1]) for row in table]
end
```

```ansi
slow (generic function with 1 method)
```

## Next
- [Sampling with Wren](/tutorials/wren#wren-sampling) says more on reading a chain and using a likelihood of your own.

- [Fitting without a sampler](/tutorials/without-a-sampler#without-a-sampler) gets an approximate answer to the same model faster.
