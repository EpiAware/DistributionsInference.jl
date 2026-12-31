# InferenceAdapters <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg"><img src="docs/src/assets/logo.svg" width="150" alt="InferenceAdapters logo" align="right"></picture>

<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://distributionsinference.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://distributionsinference.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/DistributionsInference.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/DistributionsInference.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/DistributionsInference.jl) [![AD](https://github.com/EpiAware/DistributionsInference.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/DistributionsInference.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FInferenceAdapters&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/InferenceAdapters) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FInferenceAdapters&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/InferenceAdapters) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/DistributionsInference.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/DistributionsInference.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

Fit a delay, a time series or any other EpiAware model with Turing, Wren or an optimiser, and read the result back as the same kind of model.

## Why InferenceAdapters?

- Fit a delay, a pathway of several delays or a time series in the same way.
- Choose which parameters to estimate by giving them priors, and keep the rest fixed.
- Get back the same kind of model that you started with, so a fitted `Gamma` is a `Gamma` that the next model can use.
- Move between an optimiser and a sampler without rewriting the model.

## Getting started

See the [documentation](https://distributionsinference.epiaware.org/dev/) for worked examples.
Besides this package, the code below needs `Distributions`, `Bijectors`, `Optim` and `ComposedDistributions`.

Say what is not known with `@uncertain`, where `~` gives a prior and `=` a value.

```julia
using InferenceAdapters, Distributions, Random
using InferenceAdapters: @uncertain

delay = @uncertain Gamma(
    alpha ~ LogNormal(1.0, 0.5), theta ~ Exponential(1.0))
```

Three steps find the peak of the posterior of any model with an optimiser.
`to_logdensity` joins a model and the data, `to_unconstrained` gives a place to start, and `from_inference` turns the answer back into a model.
`unconstrained = true` lets each parameter take any value, so the peak is the one on that scale.

```julia
using InferenceAdapters: from_inference, logdensity, priors, to_logdensity,
    to_unconstrained
using Bijectors, Optim

function posterior_mode(model, data)
    problem = to_logdensity(model, data; unconstrained = true)
    result = Optim.optimize(
        z -> -logdensity(problem, z), to_unconstrained(problem), LBFGS())
    return from_inference(problem, Optim.minimizer(result))
end
```

### A delay

The fit gives a `Gamma` back.

```julia
delays = rand(Xoshiro(1), Gamma(3.0, 1.5), 200)
fitted_delay = posterior_mode(delay, delays)
```

`priors` lists what is unknown and what is known.
A block changes some of it and leaves the rest, and each line of the list can go into one.

```julia
one_unknown = @uncertain delay begin
    theta = 1.5
end
priors(one_unknown)
```

### A pathway of several delays

[ComposedDistributions](https://composeddistributions.epiaware.org/dev/) joins the delays between events.
Each parameter is named by its place in the pathway, and one that is not named stays known.

```julia
using ComposedDistributions
using ComposedDistributions: event

delays_apart = compose((
    onset_admit = Gamma(2.0, 1.0), onset_report = LogNormal(1.0, 0.5)))
pathway = @uncertain delays_apart begin
    onset_admit.alpha ~ LogNormal(1.0, 0.5)
    onset_report.mu ~ Normal(1.0, 1.0)
end
truth = compose((
    onset_admit = Gamma(4.0, 1.0), onset_report = LogNormal(0.5, 0.5)))
patients = [rand(Xoshiro(i), truth) for i in 1:100]
fitted = posterior_mode(pathway, patients)
```

![The fitted delay, and the two fitted delays of the pathway, each against its data](docs/src/assets/readme-fit.svg)

### A sampler

For the whole posterior, `to_wren` and `to_turing` take the same model and data, and give a model for [Wren](https://distributionsinference.epiaware.org/dev/tutorials/wren) or [Turing](https://distributionsinference.epiaware.org/dev/tutorials/turing).
`from_inference` reads the chain back.

The [tutorials guide](https://distributionsinference.epiaware.org/dev/tutorials/) goes further, with models of several delays and of steps in time.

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

InferenceAdapters is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling.
See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors!
Please open an issue or pull request on [GitHub](https://github.com/EpiAware/DistributionsInference.jl).
This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use InferenceAdapters in your work, please cite it.
Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/DistributionsInference.jl).

## Code of conduct

Please note that the InferenceAdapters project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md).
By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->
