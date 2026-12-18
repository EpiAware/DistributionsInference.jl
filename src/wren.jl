# A Wren model and NUTS sampler over a fittable object's estimated parameters,
# declared here as a stub with its docstring; the implementation lives in
# `ext/DistributionsInferenceWrenExt.jl`.

@doc "

A `Wren` model over a fittable object's estimated parameters.

`distribution_to_wren(obj, data; loglik)` returns a `WrenCore.Model` whose sole
stochastic parameter block `θ` draws one coordinate per
[`estimated_rows`](@ref)`(obj)` row from a `NamedTuple` product prior,
reconstructs `obj`, and adds [`extra_logprior`](@ref) plus `loglik` via
`Wren.@addloglikelihood`.
Its total `logjoint` matches
[`logdensity`](@ref)`(distribution_to_logdensity(obj, data), x)` at the
corresponding constrained `x`.
It returns the model only.
Sample it with `Wren`'s own tools, for example
`Wren.nuts(rng, model, niters, nchains; adtype = AutoForwardDiff())`, which
returns a `VNChain`.
`Wren.nuts` defaults to a reverse-mode Enzyme `adtype`, so pass `adtype`
explicitly unless that backend is loaded.

[`inference_to_distribution`](@ref), [`inference_to_parameters`](@ref) and
(with `Bijectors`) [`inference_to_parameter_distribution`](@ref) accept the
`VNChain` directly by mapping `θ`'s named fields back onto `obj`'s dotted
names.

An object that estimates nothing is an `ArgumentError`, as is an estimated row
with no fixed `prior` (`prior === nothing`, scored through
[`extra_logprior`](@ref)), which cannot be sampled through per-row `~` priors.
Sample such an object with [`distribution_to_logdensity`](@ref) +
`LogDensityProblemsAD` instead.
An unknown keyword is an `ArgumentError` naming it and the valid set.

Because `Wren.nuts` evaluates `reconstruct` under automatic differentiation,
each estimated field of `obj`'s type must be generically typed (`<: Real`).

The parameter block is always named `θ`, so unlike
[`distribution_to_turing`](@ref) there is no `prefix` keyword.
`dist_to_wren` is an alias for this function.
This method is available only when `Wren` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.

# Keyword Arguments
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: sum of `logpdf(obj, record)`).

# Examples
```jldoctest
using DistributionsInference, Distributions, Wren, ForwardDiff, Random

struct WrenGammaLeaf{S <: Real}
    shape::S
    scale::Float64
end

function Distributions.logpdf(d::WrenGammaLeaf, y::Real)
    return logpdf(Gamma(d.shape, d.scale), y)
end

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

model = dist_to_wren(leaf, data)
chain = Wren.nuts(Random.Xoshiro(1), model, 50, 1;
    adtype = Wren.AutoForwardDiff(), progress = false)
fitted = inference_to_distribution(leaf, chain, mean)
fitted.scale

# output

1.0
```

# See also
- [`distribution_to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`distribution_to_turing`](@ref): the `DynamicPPL` alternative.
- [`inference_to_distribution`](@ref) / [`inference_to_parameters`](@ref):
  read a sampled chain back onto `obj`.
"
function distribution_to_wren end

function distribution_to_wren(obj, data, rest...; kwargs...)
    isempty(rest) && return _extension_required(
        :distribution_to_wren, "Wren", "DistributionsInferenceWrenExt"
    )
    return _model_only(:distribution_to_wren, "`Wren.nuts(rng, model, niters)`")
end

@doc "

Alias for [`distribution_to_wren`](@ref).

`dist_to_wren` is the same function under a shorter name: the binding is
identical, so every method, keyword and result is the same.

# Arguments
- `args...`: the arguments of [`distribution_to_wren`](@ref), unchanged.

# Keyword Arguments
- `kwargs...`: the keywords of [`distribution_to_wren`](@ref), unchanged.

# Examples
```jldoctest
using DistributionsInference

dist_to_wren === distribution_to_wren

# output

true
```
"
const dist_to_wren = distribution_to_wren
