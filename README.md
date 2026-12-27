# DistributionsInference <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg"><img src="docs/src/assets/logo.svg" width="150" alt="DistributionsInference logo" align="right"></picture>

<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://distributionsinference.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://distributionsinference.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/DistributionsInference.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/DistributionsInference.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/DistributionsInference.jl) [![AD](https://github.com/EpiAware/DistributionsInference.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/DistributionsInference.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FDistributionsInference&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/DistributionsInference) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FDistributionsInference&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/DistributionsInference) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

Fit distributions to data, with priors on the parameters that you want to estimate.

## Why DistributionsInference?

- Fit a standard distribution, or a model built from several delays, in the same way.
- Choose which parameters to estimate by giving them priors, and keep the rest fixed.
- Get back the same kind of distribution that you started with, so a fitted `Gamma` is a `Gamma` that the next model can use.
- Use the optimiser or sampler that you prefer.

## Getting started

See the [documentation](https://distributionsinference.epiaware.org/dev/) for worked examples.

Start with a plain `Distributions.jl` `Gamma`.
A univariate distribution whose parameter ranges are known, such as a `Gamma`, `InverseGaussian` or `NegativeBinomial`, is fittable as it stands.
Each parameter is named after the family's own field, so a `Gamma` has `:alpha` and `:theta`.

```julia
using DistributionsInference, Distributions, Random

parameter_rows(Gamma(2.0, 1.0))
```

`parameter_rows` sets the estimation boundary.
A row carrying a prior is estimated; a row with `prior = nothing` stays at its value.
The built-in rows carry a default prior centred on the value you give and as wide as it, or 1 if that is wider, so the starting `Gamma(2.0, 1.0)` also sets the priors.
The prior of a probability is uniform.
`with_priors` overrides them per parameter, with `nothing` to hold one at its value.

`to_logdensity` packages a template distribution and the data into a log-density over the estimated rows.
With `unconstrained = true` it is on the unconstrained scale, so an optimiser needs no support guard.
`from_inference` rebuilds the fitted distribution from the optimiser's answer.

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

The fitted `Gamma` follows the simulated data (`docs/readme_figure.jl` draws the figure).

![A Gamma fitted to 200 simulated observations, against the data and the true density](docs/src/assets/readme-fit.svg)

Any other type opts in by writing `parameter_rows` and `reconstruct_rows` once; the [custom distribution tutorial](https://distributionsinference.epiaware.org/dev/tutorials/) shows how.
Nothing else about the distribution changes.
A parameter is fitted only when it carries a prior, so the thinning probability `p` of a `thin` layer, for example, stays fixed at its value unless you give it one.
An object that estimates nothing is refused by every verb, with a message naming `parameter_rows`.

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

## Getting help

For usage questions, ask on the [Julia Discourse](https://discourse.julialang.org)
(the SciML or usage categories) or the [epinowcast community forum](https://community.epinowcast.org),
our home for epidemiological modelling questions.
Please use [GitHub issues](https://github.com/EpiAware/DistributionsInference.jl/issues)
for bug reports and feature requests only.

<!-- standard-sections:start -->
<!-- MANAGED by EpiAwarePackageTools.scaffold — do not edit between the
     markers. These standard sections are re-rendered on every update;
     edit the package-owned sections outside them, or CITATION.cff. -->

## Part of the EpiAware ecosystem

DistributionsInference is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling.
See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors!
Please open an issue or pull request on [GitHub](https://github.com/EpiAware/DistributionsInference.jl).
This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use DistributionsInference in your work, please cite it.
Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/DistributionsInference.jl).

## Code of conduct

Please note that the DistributionsInference project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md).
By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->
