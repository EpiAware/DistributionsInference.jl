# Fitting without a sampler

An approximate fit of a few parameters takes well under a millisecond once it is compiled. That is enough to screen many data sets, or to check a model before you sample it. Both ways below give draws, which are read back as a sampler's are.

```julia
using InferenceAdapters, Distributions, Random
using InferenceAdapters: from_inference, logdensity, to_logdensity,
    to_unconstrained, to_wren, uncertain
using Bijectors, ForwardDiff
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Set up the fit

The data are 50 delays with a shape of 2 and a scale of 1.5. With no names, `uncertain` gives every parameter a default prior. `unconstrained = true` puts the parameters on the whole real line, which both ways need.

```julia
template = uncertain(Gamma(1.0, 1.0))
delays = rand(Xoshiro(1), Gamma(2.0, 1.5), 50)

problem = to_logdensity(template, delays; unconstrained = true);
```

## Pathfinder

[Pathfinder](https://mlcolab.github.io/Pathfinder.jl/stable/) follows an optimiser towards the most likely values, and draws from the best normal distribution it finds on the way.

```julia
using Pathfinder: pathfinder

function quick_draws(problem)
    result = pathfinder(
        z -> logdensity(problem, z);
        init = to_unconstrained(problem), ndraws = 1000, rng = Xoshiro(1)
    )
    return result.draws
end

from_inference(problem, quick_draws(problem), mean)
```

```ansi
Gamma distribution
Parameters:
  α = 2.060199229174626
  θ = 1.465816932175531
```

## The mode and the curvature

The same idea by hand is a normal distribution at the most likely values, as wide as the curvature there says.

```julia
using LinearAlgebra: Symmetric
using Optim: Optim, LBFGS

function mode_draws(problem)
    objective(z) = -logdensity(problem, z)
    result = Optim.optimize(objective, to_unconstrained(problem), LBFGS())
    mode = Optim.minimizer(result)
    spread = inv(Symmetric(ForwardDiff.hessian(objective, mode)))
    return rand(Xoshiro(1), MvNormal(mode, spread), 1000)
end

from_inference(problem, mode_draws(problem), mean)
```

```ansi
Gamma distribution
Parameters:
  α = 2.086975059649645
  θ = 1.4506326081334695
```

## Check it against a sampler

Both describe the parameters by one normal distribution, so they are poor where that is a bad description:
- there are few data

- a parameter is close to the end of its range

- there is more than one likely set of values

Here are the 90% intervals for the shape from all 50 delays and from the first five.

```julia
using Wren

function sampler_draws(data)
    chain = Wren.nuts(
        Xoshiro(1), to_wren(template, data), 2000, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    return from_inference(template, chain; each = true)
end

function shape_interval(way, n, fits)
    shapes = shape.(fits)
    return (
        way = way, data = "$n delays", middle = median(shapes),
        lower = quantile(shapes, 0.05), upper = quantile(shapes, 0.95),
    )
end

intervals = mapreduce(vcat, (5, 50)) do n
    first_n = delays[1:n]
    problem = to_logdensity(template, first_n; unconstrained = true)
    read_back(draws) = from_inference(problem, draws; each = true)
    return [
        shape_interval("Pathfinder", n, read_back(quick_draws(problem))),
        shape_interval("Mode and curvature", n, read_back(mode_draws(problem))),
        shape_interval("Sampler", n, sampler_draws(first_n)),
    ]
end
draw(
    data(intervals) * mapping(col = :data) * (
        mapping(:way, :lower, :upper) * visual(Rangebars, linewidth = 3) +
            mapping(:way, :middle) * visual(Scatter, markersize = 12)
    );
    axis = (xlabel = "", ylabel = "Shape", xticklabelrotation = 0.5)
)
```

![](sgowkht.png){width=600px height=450px}

With 50 delays the three nearly agree. With five, both approximations reach too high.

## Maximum likelihood

`priors = false` leaves out the priors, so the most likely values are those of the data alone.

```julia
likelihood = to_logdensity(
    template, delays; unconstrained = true, priors = false
)
result = Optim.optimize(
    z -> -logdensity(likelihood, z), to_unconstrained(likelihood), LBFGS()
)
from_inference(likelihood, Optim.minimizer(result))
```

```ansi
Gamma distribution
Parameters:
  α = 2.150163455348839
  θ = 1.357753202501073
```

Without priors the data alone have to settle every parameter, so check that they do. `Optim.converged` is `false` where the search never settled, as when a single median is all there is for two parameters.

```julia
Optim.converged(result)
```

```ansi
true
```

It can be `true` where many sets of values are equally likely, as for two unknown delays seen only as their sum. The curvature is then zero in some direction, so its smallest eigenvalue is close to zero or below.

```julia
using LinearAlgebra: eigvals

eigvals(
    Symmetric(
        ForwardDiff.hessian(
            z -> -logdensity(likelihood, z), Optim.minimizer(result)
        )
    )
)
```

```ansi
2-element Vector{Float64}:
  13.408858103992543
 230.33592399124154
```

The curvature gives an approximate 90% confidence interval, here for the shape.

```julia
fits = from_inference(likelihood, mode_draws(likelihood); each = true)
quantile(shape.(fits), [0.05, 0.95])
```

```ansi
2-element Vector{Float64}:
 1.5933910672519114
 2.968405275379647
```

Each parameter covers the whole of its range, whatever its prior. A model of groups or of steps in time needs the priors of its effects, so it stops with an error. A type of your own names such parameters with a [`model_priors`](/lib/public#InferenceAdapters.model_priors) method.

## Next
- [Sampling with Wren](/tutorials/wren#wren-sampling) gives the full answer.

- [Fitting a custom distribution](/tutorials/custom-distribution#custom-distribution) fits a type of your own, which works here in the same way.
