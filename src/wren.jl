# A Wren model and NUTS sampler over a fittable object's estimated parameters,
# declared here as a stub with its docstring; the implementation lives in
# `ext/DistributionsInferenceWrenExt.jl`.

@doc "

A `Wren` model, or posterior chain sampled with `Wren.nuts`, over a fittable
object's estimated parameters.

- `distribution_to_wren(obj, data; loglik)` returns a `WrenCore.Model` whose
  sole stochastic parameter block `θ` draws one coordinate per
  [`estimated_rows`](@ref)`(obj)` row from a `NamedTuple` product prior,
  reconstructs `obj`, and adds [`extra_logprior`](@ref) plus `loglik` via
  `Wren.@addloglikelihood`. Its total `logjoint` matches
  [`logdensity`](@ref)`(distribution_to_logdensity(obj, data), x)` at the
  corresponding constrained `x`.
- `distribution_to_wren(obj, data, nsamples::Integer; nchains = 1,
  adtype = Wren.AutoForwardDiff(), rng = Random.default_rng(), progress = false,
  loglik, kwargs...)` runs `Wren.nuts` directly and returns the resulting
  `FlexiChains.FlexiChain{Wren.VarName}`, preserving HMC diagnostics and log
  densities in `FlexiChains.Extra`.

Both [`inference_to_distribution`](@ref), [`inference_to_distributions`](@ref),
[`inference_to_parameters`](@ref), and (with `Bijectors`)
[`inference_to_parameter_distribution`](@ref) accept `Wren` `FlexiChain{VarName}`
chains directly by mapping `θ`'s named fields back onto `obj`'s dotted names.

An object with zero estimated rows, or an estimated row with no fixed `prior`
(`prior === nothing`, scored through [`extra_logprior`](@ref)), cannot be
sampled through per-row `~` priors and is rejected with an `ArgumentError`.
Sample such an object with [`distribution_to_logdensity`](@ref) +
`LogDensityProblemsAD` instead.

Because `Wren.nuts` evaluates `reconstruct` under automatic differentiation, each
estimated field of `obj`'s type must be generically typed (`<: Real`). The
3-argument form defaults to `AutoForwardDiff()`, requiring `ForwardDiff` to be
loaded unless another available `adtype` is supplied.

These methods are available only when `Wren` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.
- `nsamples`: number of NUTS iterations per chain (3-argument form).

# Keyword Arguments
- `nchains`: number of independent MCMC chains to run (default `1`).
- `adtype`: `ADTypes` backend passed to `Wren.nuts` (default
  `Wren.AutoForwardDiff()`).
- `rng`: random number generator forwarded to `Wren.nuts` (default
  `Random.default_rng()`).
- `progress`: whether to show `Wren`'s sampling progress output (default
  `false`).
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`).
- `kwargs...`: extra keyword arguments forwarded to `Wren.nuts`.

# Examples
```jldoctest
using DistributionsInference, Distributions, Wren, ForwardDiff, Random

struct WrenGammaLeaf{S <: Real}
    shape::S
    scale::Float64
end

Distributions.logpdf(d::WrenGammaLeaf, y::Real) = logpdf(Gamma(d.shape, d.scale), y)

function DistributionsInference.parameter_rows(d::WrenGammaLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct(d::WrenGammaLeaf, x::AbstractVector)
    return WrenGammaLeaf(x[1], d.scale)
end

leaf = WrenGammaLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]

chain = distribution_to_wren(leaf, data, 50; rng = Random.Xoshiro(1))
fitted = inference_to_distribution(leaf, chain, mean)
fitted.scale

# output

1.0
```

# See also
- [`distribution_to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`distribution_to_turing`](@ref): the `DynamicPPL` alternative.
- [`inference_to_distribution`](@ref) / [`inference_to_distributions`](@ref) /
  [`inference_to_parameters`](@ref): read a fitted chain back onto `obj`.
"
function distribution_to_wren end

function distribution_to_wren(args...; kwargs...)
    return _extension_required(:distribution_to_wren, "Wren", "DistributionsInferenceWrenExt")
end
