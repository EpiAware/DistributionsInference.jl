# DistributionsInference

The inference layer for the EpiAware composable-modelling stack. A distribution names its own parameters and becomes fittable through a plain log-density that any sampler can read.

## Why DistributionsInference?
- A distribution declares its own scalar parameters once instead of being rewritten inside a single probabilistic programming language's macros.

- `distribution_to_logdensity` turns a distribution and its data into a `LogDensityProblems` problem that any sampler consuming that interface can drive.

- `parameter_rows` exposes each scalar parameter as a plain `NamedTuple` row of name, value, prior and support, forming a Tables.jl-compatible row table without a Tables.jl dependency.

- `optimise_distribution` fits a distribution to data with an optimiser of your choosing in one call, while keeping its building blocks available for custom fits.

- `inference_to_distribution` reads sampler output back onto a fitted distribution as a posterior predictive mixture or plug-in point estimate, and supporting a new chain type takes one method.

- The distribution that comes back is the same kind of object that went in, so a fitted `Gamma` is a `Gamma`.

## Getting started

See [documentation](https://distributionsinference.epiaware.org/dev/) for a full walkthrough.

Start with a plain `Distributions.jl` `Gamma`. The package ships no `parameter_rows`/`reconstruct` methods for `Distributions.jl` types, so write those two once per family. Nothing else about the distribution changes.

```julia
using DistributionsInference, Distributions, Random

function DistributionsInference.parameter_rows(d::Gamma)
    return [(name = :shape, value = shape(d),
            prior = LogNormal(log(2.0), 0.5), support = (0.0, Inf)),
        (name = :scale, value = scale(d),
            prior = LogNormal(0.0, 0.5), support = (0.0, Inf))]
end

function DistributionsInference.reconstruct(::Gamma, x::AbstractVector)
    return Gamma(x[1], x[2])
end
```

`parameter_rows` sets the estimation boundary. A row carrying a prior is estimated; a row with `prior = nothing` stays at its value. `distribution_to_logdensity` packages a template distribution and the data into a log-density over the estimated rows.

```julia
template = Gamma(2.0, 1.0)
data = rand(Xoshiro(1), Gamma(2.0, 1.0), 200)
prob = distribution_to_logdensity(template, data)
DistributionsInference.flat_dimension(template)
```

```ansi
2
```

Because `prob` is a `LogDensityProblems` problem, any sampler that consumes that interface can drive it. For random-walk Metropolis, `distribution_to_advancedmh` samples on the unconstrained scale so proposals stay inside the prior support without hand-written guards. It hands back a `FlexiChains.FlexiChain` keyed by the names `parameter_rows` declared.

```julia
using AdvancedMH, Bijectors
using LinearAlgebra: I

dim = DistributionsInference.flat_dimension(template)
chain = distribution_to_advancedmh(
    template, data, RWMH(MvNormal(zeros(dim), 0.05^2 * I)), 4000; burnin = 2000)
```

```ansi
[90m╭─[39m[0m[1mFlexiChain (2000 iterations, 1 chain)[22m[90m ───────────────────────────────────────[39m[90m╮[39m
[90m│[39m [38;5;209m↓ iter  = 1:2000[39m                                                             [90m│[39m
[90m│[39m [38;5;32m→ chain = 1:1[39m                                                                [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (2)[22m[90m ── Symbol[39m                                                     [90m│[39m
[90m│[39m  [32mFloat64[39m  scale, shape                                                       [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (0)[22m                                                                   [90m│[39m
[90m│[39m [90m (none)[39m                                                                      [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

`inference_to_distribution` reads the chain back onto the distribution. Naming a reduction (here `mean`) returns the plug-in point estimate, a `Gamma`; leaving it off returns the Monte Carlo posterior predictive instead, an equal-weight mixture over every draw. The chain readback is a package extension, so add and load `FlexiChains` for this last step.

```julia
using FlexiChains

inference_to_distribution(template, chain, mean)
```

```ansi
Gamma distribution
Parameters:
  α = 1.7951550132375438
  θ = 1.1278199641992765
```

The [tutorials guide](https://distributionsinference.epiaware.org/dev/tutorials/) goes further, with a distribution type of your own and sampling through `Wren` or `DynamicPPL`/`Turing`.

## Related packages
- [Distributions.jl](https://github.com/JuliaStats/Distributions.jl) defines the distributions this fits; a type that has a `logpdf` and can name its scalar parameters is a candidate.

- [ComposedDistributions.jl](https://composeddistributions.epiaware.org/dev/) builds a distribution by composing others into chains, branches and outcomes; a package extension here reads a composed tree's generated codec directly, so its estimated leaves, pooled and shared parameters included, are fittable as they stand.

- [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/dev/) wraps a distribution to change one behaviour, such as rescaling, likelihood weighting or a hazard shift. A package extension here makes standalone modifiers fittable alongside composed leaves.

- [ReparameterisedDistributions.jl](https://reparameteriseddistributions.epiaware.org/dev/) switches a family between parameter conventions, so a distribution can be fitted in the coordinates its priors were elicited in rather than the family's native ones.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/dev/) applies primary event censoring, interval censoring and right truncation to a delay, and returns a `Distributions.jl` distribution.

- [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/) builds the distribution of a sum, difference or product of independent delays, again as a `Distributions.jl` distribution.

ComposedDistributions is the only one of these covered by an extension today. For the rest, as for a plain `Distributions.jl` distribution, the two protocol methods are yours to write.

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
