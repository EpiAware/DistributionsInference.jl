# # [Fitting a whole model](@id whole-models)
#
# A model is often more than one distribution.
# Here it is a plain Julia function that takes named arguments and returns the distribution of each data point.
# [`@uncertain`](@ref InferenceAdapters.@uncertain) says which of the arguments are unknown, and the fit gives the same function back with numbers in it.

using InferenceAdapters, Distributions, Random
using InferenceAdapters: @uncertain, from_inference, logdensity, priors,
    to_logdensity, to_unconstrained, to_wren
using Accessors: @set
using CensoredDistributions: interval_censored
using Wren, ForwardDiff
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
# ## Write the model
#
# Cases of an outbreak are reported some days after they fall ill, so the latest days look too low.
# One function gives the expected cases by day of onset, and another the expected reports for each day of onset and wait.

growing(; start, growth, days) =
    [start * exp(growth * (day - 1)) for day in 1:days]

function reports(; cases, delay, table)
    whole_days = interval_censored(delay, 1.0)
    return [
        Poisson(cases[row.onset] * pdf(whole_days, row.wait)) for row in table
    ]
end

# `interval_censored` from [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/dev/) gives the chance of each whole number of days.
# Prefer it to `cdf(delay, wait + 1) - cdf(delay, wait)`, as the gradient of `cdf(LogNormal(mu, sigma), 0.0)` is `NaN`.

# On day 20 only the reports made by then have been seen.

table = [(; onset, wait) for onset in 1:20 for wait in 0:9 if onset + wait <= 20]

# In the call that makes the model `~` gives a prior and `=` a known value.
# An argument can be a distribution with unknown parameters, or another function with unknowns of its own.

model = @uncertain reports(
    cases = growing(
        start ~ LogNormal(2.0, 1.0), growth ~ Normal(0.0, 0.2), days = 20
    ),
    delay = LogNormal(mu ~ Normal(1.0, 0.5), sigma ~ LogNormal(-0.5, 0.5)),
    table = table
)

# It prints each unknown with its prior, and each known number, under its full name.
# The names are those of the lines in [`priors`](@ref InferenceAdapters.priors).
# Go by these names, and not by the place of a value in the vector that a sampler sees, as the same model written another way can have another order.

# ## Change the model
#
# `@set` changes a known value or a whole part, or makes an unknown known.

fixed_spread = @set model.delay.sigma = 0.6
priors(fixed_spread)

# A prior is changed with `~`.

@uncertain model.delay.sigma ~ Exponential(0.5)

# ## Fit it
#
# The data are drawn from the function called with known values.

truth = (;
    cases = growing(start = 5.0, growth = 0.15, days = 20),
    delay = LogNormal(1.2, 0.5),
)
seen = rand.(Xoshiro(1), reports(; truth..., table))

chain = Wren.nuts(
    Xoshiro(1), to_wren(model, seen), 500, 1;
    adtype = Wren.AutoForwardDiff(), init = Xoshiro(1), progress = false
);

# [`from_inference`](@ref InferenceAdapters.from_inference) gives the model with numbers in it.
# Its parts are read by name, and calling it with no arguments gives what the function returns.

fit = from_inference(model, chain, mean)
fit.delay

#

first(fit(), 3)

# With `each = true` there is one for each draw.
# `fit.cases()` is then the expected cases by day of onset, including those not yet reported.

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

# The bars are the cases reported by day 20, the band holds 90% of the fitted cases and the dashed line is what the data were drawn from.

# ## Two kinds of data
#
# A function that returns a named tuple describes several sets of data at once.
# What they share is one argument, so it is estimated once from all of them.

function with_people(; counts, delay, people)
    return (; counts = reports(; delay, counts...), people = fill(delay, people))
end

both = @uncertain with_people(
    counts = (; cases = model.cases, table),
    delay = LogNormal(mu ~ Normal(1.0, 0.5), sigma ~ LogNormal(-0.5, 0.5)),
    people = 3
)

# The data are given under the same names.

problem = to_logdensity(both, (; counts = seen, people = [2.5, 3.1, 4.8]));

# ## When the density is `-Inf`
#
# With a very narrow delay, a wait that was seen can have no chance at all under the model.
# The data are then impossible, and the log density is `-Inf`.

narrow = [2.0, 0.0, -3.0, 0.05]
logdensity(to_logdensity(model, seen), narrow)

# That is the right answer for those values, and priors that allow a narrow delay allow it too.
# A sampler that starts at random in such a place stops at once.
# With `init = Xoshiro(1)`, as above, Wren draws a start again until the data are possible.
# For any other sampler, start from the model's own values, which [`to_unconstrained`](@ref InferenceAdapters.to_unconstrained) gives:

using Bijectors

unconstrained = to_logdensity(model, seen; unconstrained = true)
to_unconstrained(unconstrained)

# ## Keep the gradient fast
#
# Give each value inside the function a name of its own.
# Julia can't tell the type of a variable that is assigned twice and then used in a comprehension, and here the gradient takes five times as long.

function slow(; cases, delay, table)
    p = pdf.(interval_censored(delay, 1.0), 0:9)
    p = p ./ sum(p)
    return [Poisson(cases[row.onset] * p[row.wait + 1]) for row in table]
end

function fast(; cases, delay, table)
    p = pdf.(interval_censored(delay, 1.0), 0:9)
    chances = p ./ sum(p)
    return [Poisson(cases[row.onset] * chances[row.wait + 1]) for row in table]
end

# ## Next
#
# - [Sampling with Wren](@ref wren-sampling) says more on reading a chain and using a likelihood of your own.
# - [Fitting without a sampler](@ref without-a-sampler) gets an approximate answer to the same model faster.
