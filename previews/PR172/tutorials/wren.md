# Sampling with Wren

This tutorial fits a delay to data by sampling, and gets a distribution back. [`to_wren`](/lib/public#DistributionsInference.to_wren) builds the model from the distribution, so there is no model to write.

```julia
using DistributionsInference, Distributions, Random
using DistributionsInference: from_inference, to_wren
using Wren, ForwardDiff
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Choose what to estimate

A parameter with a prior is estimated.

```julia
template = with_priors(
    Weibull(1.5, 5.0);
    priors = Dict(
        :alpha => LogNormal(0.5, 0.5), :theta => LogNormal(1.5, 0.5)
    )
);
```

## Sample

The data are 100 delays with a shape of 2 and a scale of 4.

```julia
delays = rand(Xoshiro(1), Weibull(2.0, 4.0), 100)

model = to_wren(template, delays)
chain = Wren.nuts(
    Xoshiro(1), model, 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
);
```

## Get distributions back

[`from_inference`](/lib/public#DistributionsInference.from_inference) turns the chain into a distribution. With `each = true` it gives one for each draw, so the uncertainty can be plotted.

```julia
fits = from_inference(template, chain; each = true)

ts = collect(0.0:0.1:12.0)
at = [pdf.(fit, t) for t in ts, fit in fits]
band = (
    t = ts, lower = [quantile(row, 0.05) for row in eachrow(at)],
    upper = [quantile(row, 0.95) for row in eachrow(at)],
)
truth = (t = ts, density = pdf.(Weibull(2.0, 4.0), ts))
draw(
    data((; delays)) * mapping(:delays) *
        histogram(; bins = 0:1:12, normalization = :pdf) *
        visual(color = (:grey, 0.4)) +
        data(band) * mapping(:t, :lower, :upper) *
        visual(Band, color = (:steelblue, 0.5)) +
        data(truth) * mapping(:t, :density) *
        visual(Lines, linestyle = :dash);
    axis = (xlabel = "Delay (days)", ylabel = "Density")
)
```

![](zdiwkks.png){width=600px height=450px}

The band holds 90% of the fitted densities, and the dashed line is the distribution the data came from.

A single summary of the draws gives a single distribution.

```julia
from_inference(template, chain, mean)
```

```ansi
Weibull distribution
Parameters:
  α = 1.9682244017759845
  θ = 4.274681531411407
```

## Use your own likelihood

`loglik` takes a function of the distribution and the data. Here each delay comes with the number of people who had it.

```julia
counts = [(1.5, 12.0), (2.0, 30.0), (3.2, 8.0), (1.8, 21.0), (2.6, 15.0)]
counted(d, records) = sum(n * logpdf(d, y) for (y, n) in records)

counted_chain = Wren.nuts(
    Xoshiro(1), to_wren(template, counts; loglik = counted), 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
from_inference(template, counted_chain, mean)
```

```ansi
Weibull distribution
Parameters:
  α = 4.247164281829909
  θ = 2.2957085377110564
```

## Next
- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) fits a pathway of several delays.

- [Fitting a custom distribution](/tutorials/custom-distribution#custom-distribution) shows how to fit a type of your own.
