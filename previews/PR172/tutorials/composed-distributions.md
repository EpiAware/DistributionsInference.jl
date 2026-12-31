# Fitting a composed distribution

A tree of delays built with [ComposedDistributions](https://composeddistributions.epiaware.org/dev/) is fitted in the same way as a single one. This tutorial fits a hospital pathway, then shares information between districts.

```julia
using InferenceAdapters, Distributions, Random
using InferenceAdapters: @uncertain, from_inference, priors, to_wren
using ComposedDistributions
using ComposedDistributions: event, pool
using Wren, ForwardDiff
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Say what is unknown

[`@uncertain`](/lib/public#InferenceAdapters.@uncertain) gives a parameter a prior, by its place in the tree. Here the shape of each delay is unknown and the scale is known.

```julia
tree = @uncertain compose(
    (onset_admit = Gamma(2.0, 1.0), onset_report = Gamma(2.0, 2.0))
) begin
    onset_admit.alpha ~ LogNormal(1.0, 0.5)
    onset_report.alpha ~ LogNormal(1.0, 0.5)
end
```

```ansi
Parallel (2 branches)
├─ onset_admit: Gamma(alpha ~ LogNormal(1.0, 0.5), theta = 1.0)
└─ onset_report: Gamma(alpha ~ LogNormal(1.0, 0.5), theta = 2.0)

```

[`priors`](/lib/public#InferenceAdapters.priors) lists both.

```julia
priors(tree)
```

```ansi
onset_admit.alpha ~ LogNormal(1.0, 0.5)
onset_admit.theta = 1.0
onset_report.alpha ~ LogNormal(1.0, 0.5)
onset_report.theta = 2.0
```

## Fit it

The data are 100 patients simulated with shapes of 4 and 1.5.

```julia
truth = compose((onset_admit = Gamma(4.0, 1.0), onset_report = Gamma(1.5, 2.0)))
patients = [rand(Xoshiro(i), truth) for i in 1:100]

function sample_fit(tree, records)
    return Wren.nuts(
        Xoshiro(1), to_wren(tree, records), 500, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
end
chain = sample_fit(tree, patients);
```

The fit comes back as trees, and `event` finds a delay by its name.

```julia
fits = from_inference(tree, chain; each = true)

ts = collect(0.0:0.1:12.0)
function densities(name)
    at = [pdf(event(fit, name), t) for t in ts, fit in fits]
    return (
        t = ts, lower = [quantile(row, 0.05) for row in eachrow(at)],
        upper = [quantile(row, 0.95) for row in eachrow(at)],
        truth = pdf.(event(truth, name), ts),
        delay = fill(string(name), length(ts)),
    )
end
draw(
    (data(densities(:onset_admit)) + data(densities(:onset_report))) * (
        mapping(:t, :lower, :upper, color = :delay => "") *
            visual(Band, alpha = 0.4) +
            mapping(:t, :truth, color = :delay => "") *
            visual(Lines, linestyle = :dash)
    );
    axis = (xlabel = "Delay (days)", ylabel = "Density")
)
```

![](isrmnnm.png){width=600px height=450px}

Each band holds 90% of the fitted densities, and the dashed lines are the delays the data came from.

## Share information between districts

Three districts have similar delays, but the south has only three patients. `pool` draws the shape in each district from one distribution, which is estimated too.

```julia
population = uncertain(
    LogNormal(1.0, 0.3);
    mu = Normal(1.0, 0.5), sigma = truncated(Normal(0.0, 0.3); lower = 0.0)
)
together() = uncertain(Gamma(2.0, 1.0); alpha = pool(:district, population))
alone() = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(1.0, 1.0))

districts = (:north, :east, :south)
tree_of(leaf) = compose(NamedTuple{districts}(ntuple(_ -> leaf(), 3)))
pooled, separate = tree_of(together), tree_of(alone)

district_truth = compose(
    (north = Gamma(3.0, 1.0), east = Gamma(3.6, 1.0), south = Gamma(3.3, 1.0))
)
function district_record(i)
    r = rand(Xoshiro(i), district_truth)
    return i <= 3 ? r : merge(r, (south = missing,))
end
records = [district_record(i) for i in 1:60];
```

The pooled estimate for the south borrows from the other two districts, so it is less uncertain than one made on its own.

```julia
function shapes(tree, label)
    fits = from_inference(tree, sample_fit(tree, records); each = true)
    draws = [[shape(event(fit, d)) for fit in fits] for d in districts]
    return (
        district = collect(string.(districts)), estimate = median.(draws),
        lower = quantile.(draws, 0.05), upper = quantile.(draws, 0.95),
        fit = fill(label, 3),
    )
end
draw(
    (data(shapes(separate, "separate")) + data(shapes(pooled, "pooled"))) * (
        mapping(:district, :lower, :upper, color = :fit => "", dodge_x = :fit) *
            visual(Rangebars, linewidth = 3) +
            mapping(:district, :estimate, color = :fit => "", dodge_x = :fit) *
            visual(Scatter, markersize = 12)
    ),
    scales(DodgeX = (; width = 0.4));
    axis = (xlabel = "", ylabel = "Shape of the delay")
)
```

![](vfmgphu.png){width=600px height=450px}

With many patients in every district, `pool(...; noncentred = false)` often samples better.

## Next
- [ComposedDistributions' concepts](https://composeddistributions.epiaware.org/dev/explanation/concepts) covers the functions that build trees.

- [Sampling with Turing](/tutorials/turing#turing-sampling) builds a Turing model from the same tree.
