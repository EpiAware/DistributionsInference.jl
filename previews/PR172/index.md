# DistributionsInference

Fit distributions to data, with priors on the parameters that you want to estimate.

## Why DistributionsInference?
- Fit a standard distribution, or a model built from several delays, in the same way.

- Choose which parameters to estimate by giving them priors, and keep the rest fixed.

- Get back the same kind of distribution that you started with, so a fitted `Gamma` is a `Gamma` that the next model can use.

- Use the optimiser or sampler that you prefer.

## Getting started

See the [documentation](https://distributionsinference.epiaware.org/dev/) for worked examples.

Start with a plain `Distributions.jl` `Gamma`. The standard families (`Normal`, `LogNormal`, `Gamma`, `Weibull`, `Exponential`, `Beta`, `NegativeBinomial`, `Poisson` and `Uniform`) are fittable as they stand. Each parameter is named after the family's own field, so a `Gamma` has `:alpha` and `:theta`.

```julia
using DistributionsInference, Distributions, Random

parameter_rows(Gamma(2.0, 1.0))
```

```ansi
((name = :alpha, value = 2.0, prior = truncated(Normal(2.0, 2.0), 0.0, nothing), support = (0.0, Inf)), (name = :theta, value = 1.0, prior = truncated(Normal(1.0, 1.0), 0.0, nothing), support = (0.0, Inf)))
```

`parameter_rows` sets the estimation boundary. A row carrying a prior is estimated; a row with `prior = nothing` stays at its value. The built-in rows carry a weakly informative default prior, which `with_priors` overrides per parameter, with `nothing` to hold one at its value.

`to_logdensity` packages a template distribution and the data into a log-density over the estimated rows. With `unconstrained = true` it is on the unconstrained scale, so an optimiser needs no support guard. `from_inference` rebuilds the fitted distribution from the optimiser's answer.

```julia
using Bijectors, Optim, LogDensityProblems
using DistributionsInference: from_inference, to_logdensity

template = Gamma(2.0, 1.0)
data = rand(Xoshiro(1), Gamma(3.0, 1.5), 200)

prob = to_logdensity(template, data; unconstrained = true)
result = Optim.optimize(
    z -> -LogDensityProblems.logdensity(prob, z),
    DistributionsInference.to_unconstrained(prob), LBFGS())
fitted = from_inference(prob, Optim.minimizer(result))
```

```ansi
Gamma distribution
Parameters:
  α = 2.605057570820268
  θ = 1.7429517704055542
```

The fitted `Gamma` follows the simulated data (`docs/readme_figure.jl` draws the figure).

![A Gamma fitted to 200 simulated observations, against the data and the true density](assets/readme-fit.svg)

A type outside the standard families opts in by writing `parameter_rows` and `reconstruct_rows` once; the [custom distribution tutorial](https://distributionsinference.epiaware.org/dev/tutorials/) shows how. Nothing else about the distribution changes. A parameter is fitted only when it carries a prior, so the thinning probability `p` of a `thin` layer, for example, stays fixed at its value unless you give it one. An object that estimates nothing is refused by every verb, with a message naming `parameter_rows`.

The [tutorials guide](https://distributionsinference.epiaware.org/dev/tutorials/) goes further, with a distribution type of your own and sampling the posterior.

## Related packages
- [ComposedDistributions.jl](https://composeddistributions.epiaware.org/dev/): when you want to join the delays between events, such as symptom onset, admission and death, into one model.

- [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/stable/): when you want the total of several delays, or the difference between two, without the steps in between.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/stable/): when event times are only known to the day or to a range.

- [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/dev/): when you want to rescale, shift or weight a delay, or change its hazard.

- [ReparameterisedDistributions.jl](https://reparameteriseddistributions.epiaware.org/stable/): when you want to describe a distribution by its mean and standard deviation, or by other parameters than its own.

- [LoweredDistributions.jl](https://lowereddistributions.epiaware.org/stable/): when you want to turn a delay into compartments for an ODE model.

## Where to learn more
- To start running code, see the [tutorials guide](https://distributionsinference.epiaware.org/dev/tutorials/).

- To understand the API, see the [API reference](https://distributionsinference.epiaware.org/dev/lib/public).

- To see the code, check out our [GitHub repository](https://github.com/EpiAware/DistributionsInference.jl).

## Part of the EpiAware ecosystem

DistributionsInference is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling. See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/DistributionsInference.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use DistributionsInference in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/DistributionsInference.jl).

## Code of conduct

Please note that the DistributionsInference project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.
