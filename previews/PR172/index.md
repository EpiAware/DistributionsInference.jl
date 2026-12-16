# DistributionsInference

The inference layer for the EpiAware composable-modelling stack. A distribution names its own parameters and becomes fittable through a plain log-density that any sampler can read.

## Why DistributionsInference?
- Fitting a distribution to data usually means rewriting it inside one probabilistic programming language's macros, so the same model has to be written again for each sampler.

- Optimisers, random-walk samplers and Hamiltonian samplers all consume a plain log-density, so one description of a distribution's parameters should serve every one of them.

- A fit needs the parameters, their priors and their bounds in one place, so that a prior is a property of the parameter and not of the sampler.

- A fitted distribution should be the same kind of object as the one that went in, so a fitted `Gamma` is a `Gamma` and the next model can use it directly.

- Models built from composed or modified distributions should be fittable as they stand, without reimplementing their parameters for inference.

## Getting started

See [documentation](https://distributionsinference.epiaware.org/dev/) for a full walkthrough.

Start with a plain `Distributions.jl` `Gamma`. The standard families (`Normal`, `LogNormal`, `Gamma`, `Weibull`, `Exponential`, `Beta`, `NegativeBinomial`, `Poisson` and `Uniform`) are fittable as they stand. Each parameter is named after the family's own field, so a `Gamma` has `:alpha` and `:theta`.

```julia
using DistributionsInference, Distributions, Random

parameter_rows(Gamma(2.0, 1.0))
```

```ansi
((name = :alpha, value = 2.0, prior = truncated(Normal(2.0, 2.0), 0.0, nothing), support = (0.0, Inf)), (name = :theta, value = 1.0, prior = truncated(Normal(1.0, 1.0), 0.0, nothing), support = (0.0, Inf)))
```

A type outside this list opts in by writing `parameter_rows` and `reconstruct` once; the [custom distribution tutorial](https://distributionsinference.epiaware.org/dev/tutorials/) shows how. Nothing else about the distribution changes.

`parameter_rows` sets the estimation boundary. A row carrying a prior is estimated; a row with `prior = nothing` stays at its value. The built-in rows carry a weakly informative default prior, which `with_priors` overrides per parameter. `distribution_to_logdensity` packages a template distribution and the data into a log-density over the estimated rows.

```julia
template = Gamma(2.0, 1.0)
data = rand(Xoshiro(1), Gamma(2.0, 1.0), 200)
prob = distribution_to_logdensity(template, data)
DistributionsInference.flat_dimension(template)
```

```ansi
2
```

Because `prob` is a `LogDensityProblems` problem, any sampler that consumes that interface can drive it. Each package then samples or optimises with its own tools, and this package supplies the model or the log-density. `distribution_to_turing` returns a `DynamicPPL` model, and `Turing`'s own `sample` draws from it.

Sample it with `sample(dist_to_turing(template, data), NUTS(), 1000; chain_type = FlexiChain{VarName})`, using `DynamicPPL`'s `VarName`, which is the chain `Turing` can build. `Turing`'s default chain type is not read back. The [Turing tutorial](https://distributionsinference.epiaware.org/dev/tutorials/) runs a full fit. `Wren.nuts` returns its own `VNChain`, and `inference_to_distribution` reads either.

`distribution_to_wren` returns a `Wren` model for `Wren.nuts`. `Wren.nuts` defaults to a reverse-mode Enzyme backend, so pass `adtype` unless that is loaded.

```julia
using Wren, ForwardDiff

chain = Wren.nuts(
    Xoshiro(1), dist_to_wren(template, data), 1000, 1;
    adtype = Wren.AutoForwardDiff(), progress = false)
```

```ansi
[90m╭─[39m[0m[1mFlexiChain (1000 iterations, 1 chain)[22m[90m ───────────────────────────────────────[39m[90m╮[39m
[90m│[39m [38;5;209m↓ iter  = 1:1000[39m                                                             [90m│[39m
[90m│[39m [38;5;32m→ chain = 1:1[39m                                                                [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (1)[22m[90m ── VarNames.VarName[39m                                           [90m│[39m
[90m│[39m  [32m@NamedTuple{alpha::Float64, theta::Floa…[39m  θ                                 [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (10)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64                     [39m  step_size, acceptance_rate, log_density       [90m│[39m
[90m│[39m                                logprior, loglikelihood, logjoint             [90m│[39m
[90m│[39m  [32mInt64                       [39m  tree_depth                                    [90m│[39m
[90m│[39m  [32mBool                        [39m  is_divergent, is_max_depth                    [90m│[39m
[90m│[39m  [32mDistributions.Gamma{Float64}[39m  return_value                                  [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

For a point estimate, `unconstrained = true` gives the log-density on the unconstrained scale, with the transform's Jacobian included, so an optimiser needs no support guard. `to_unconstrained` gives a start point from the template's own values, and `objective_to_distribution` rebuilds the fitted distribution.

```julia
using Bijectors, Optim, LogDensityProblems

uprob = distribution_to_logdensity(template, data; unconstrained = true)
result = Optim.optimize(
    z -> -LogDensityProblems.logdensity(uprob, z),
    DistributionsInference.to_unconstrained(uprob), LBFGS())
objective_to_distribution(uprob, Optim.minimizer(result))
```

```ansi
Gamma distribution
Parameters:
  α = 1.8090879997228542
  θ = 1.10960611737628
```

`inference_to_distribution` reads a chain back onto the distribution. Naming a reduction (here `mean`) returns the plug-in point estimate, a `Gamma`. Leaving it off returns the Monte Carlo posterior predictive, an equal-weight mixture over every draw, and `each = true` returns every reconstructed draw as a vector.

```julia
inference_to_distribution(template, chain, mean)
```

```ansi
Gamma distribution
Parameters:
  α = 1.8143987551306495
  θ = 1.1201372174192097
```

A parameter is fitted only when it carries a prior. The thinning probability `p` of a `thin` layer, for example, stays fixed at its value unless you give it one. An object that estimates nothing is refused by every verb, with a message naming `parameter_rows`.

The [tutorials guide](https://distributionsinference.epiaware.org/dev/tutorials/) goes further, with a distribution type of your own and sampling through `Wren` or `DynamicPPL`/`Turing`.

## Related packages
- [Distributions.jl](https://github.com/JuliaStats/Distributions.jl) defines the distributions this fits; a type that has a `logpdf` and can name its scalar parameters is a candidate.

- [ComposedDistributions.jl](https://composeddistributions.epiaware.org/dev/) builds a distribution by composing others into chains, branches and outcomes; a package extension here reads a composed tree's generated codec directly, so its estimated leaves, pooled and shared parameters included, are fittable as they stand.

- [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/dev/) wraps a distribution to change one behaviour, such as rescaling, likelihood weighting or a hazard shift. A package extension here makes standalone modifiers fittable alongside composed leaves.

- [ReparameterisedDistributions.jl](https://reparameteriseddistributions.epiaware.org/dev/) switches a family between parameter conventions, so a distribution can be fitted in the coordinates its priors were elicited in rather than the family's native ones.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/dev/) applies primary event censoring, interval censoring and right truncation to a delay, and returns a `Distributions.jl` distribution.

- [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/) builds the distribution of a sum, difference or product of independent delays, again as a `Distributions.jl` distribution.

- [LoweredDistributions.jl](https://lowereddistributions.epiaware.org/dev/) lowers a delay to a phase-type or Markov chain representation. A package extension here makes the rates of an `ErlangChain`, `Coxian`, `CTMC` or `PhaseType` fittable.

The standard `Distributions.jl` families are covered by the package itself, and ComposedDistributions and ModifiedDistributions by extensions. For the rest, the two protocol methods are yours to write.

## Where to learn more
- Want to get started running code? See the [tutorials guide](https://distributionsinference.epiaware.org/dev/tutorials/).

- Want to understand the API? See the [API reference](https://distributionsinference.epiaware.org/dev/lib/public).

- Want to see the code? Check out our [GitHub repository](https://github.com/EpiAware/DistributionsInference.jl).

## Part of the EpiAware ecosystem

DistributionsInference is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling. See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/DistributionsInference.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use DistributionsInference in your work, please cite it. Citation metadata lives in [`CITATION.cff`](https://github.com/EpiAware/DistributionsInference.jl/blob/main/CITATION.cff), which GitHub renders as a "Cite this repository" button on the repository page.

## Code of conduct

Please note that the DistributionsInference project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.
