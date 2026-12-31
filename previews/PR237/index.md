# DistributionsInference

The inference layer for the EpiAware composable-modelling stack. A distribution names its own parameters and becomes fittable through a plain log-density.

## Why DistributionsInference?
- A fit needs the parameters, their priors and their bounds together, so that a prior is a property of the parameter.

- A fitted distribution should be the same kind of object as the one that went in, so a fitted `Gamma` is a `Gamma` and the next model can use it directly.

- Models built from composed or modified distributions should be fittable as they stand, without reimplementing their parameters for inference.

- The fit is a plain log-density, so any optimiser or sampler that takes one can use it.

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

`parameter_rows` sets the estimation boundary. A row carrying a prior is estimated; a row with `prior = nothing` stays at its value. The built-in rows carry a weakly informative default prior, which `with_priors` overrides per parameter.

`distribution_to_logdensity` packages a template distribution and the data into a log-density over the estimated rows. With `unconstrained = true` it is on the unconstrained scale, so an optimiser needs no support guard. `objective_to_distribution` rebuilds the fitted distribution from the optimiser's answer.

```julia
using Bijectors, Optim, LogDensityProblems

template = Gamma(2.0, 1.0)
data = rand(Xoshiro(1), Gamma(3.0, 1.5), 200)

prob = distribution_to_logdensity(template, data; unconstrained = true)
result = Optim.optimize(
    z -> -LogDensityProblems.logdensity(prob, z),
    DistributionsInference.to_unconstrained(prob), LBFGS())
fitted = objective_to_distribution(prob, Optim.minimizer(result))
```

```ansi
Gamma distribution
Parameters:
  α = 2.605057570537344
  θ = 1.7429517706042716
```

The fitted `Gamma` follows the simulated data (`docs/readme_figure.jl` draws the figure).

![A Gamma fitted to 200 simulated observations, against the data and the true density](assets/readme-fit.svg)

A type outside the standard families opts in by writing `parameter_rows` and `reconstruct_rows` once; the [custom distribution tutorial](https://distributionsinference.epiaware.org/dev/tutorials/) shows how. Nothing else about the distribution changes. A parameter is fitted only when it carries a prior, so the thinning probability `p` of a `thin` layer, for example, stays fixed at its value unless you give it one. An object that estimates nothing is refused by every verb, with a message naming `parameter_rows`.

The [tutorials guide](https://distributionsinference.epiaware.org/dev/tutorials/) goes further, with a distribution type of your own and sampling the posterior.

## Related packages
- [Distributions.jl](https://github.com/JuliaStats/Distributions.jl) defines the distributions this fits; a type that has a `logpdf` and can name its scalar parameters is a candidate.

- [ComposedDistributions.jl](https://composeddistributions.epiaware.org/dev/) builds a distribution by composing others into chains, branches and outcomes; this package reads a composed tree's generated codec directly, so its estimated leaves, pooled and shared parameters included, are fittable as they stand.

- [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/dev/) wraps a distribution to change one behaviour, such as rescaling, likelihood weighting or a hazard shift. A package extension here makes standalone modifiers fittable alongside composed leaves.

- [ReparameterisedDistributions.jl](https://reparameteriseddistributions.epiaware.org/dev/) switches a family between parameter conventions, so a distribution can be fitted in the coordinates its priors were elicited in rather than the family's native ones.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/dev/) applies primary event censoring, interval censoring and right truncation to a delay, and returns a `Distributions.jl` distribution.

- [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/) builds the distribution of a sum, difference or product of independent delays, again as a `Distributions.jl` distribution.

- [LoweredDistributions.jl](https://lowereddistributions.epiaware.org/dev/) lowers a delay to a phase-type or Markov chain representation. A package extension here makes the rates of an `ErlangChain`, `Coxian`, `CTMC` or `PhaseType` fittable.

The standard `Distributions.jl` families are covered by the package itself, and ModifiedDistributions by an extension. For the rest, the two protocol methods are yours to write.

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
