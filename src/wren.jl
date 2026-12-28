# A Wren model and NUTS sampler over a fittable object's estimated parameters,
# declared here as a stub with its docstring; the implementation lives in
# `ext/DistributionsInferenceWrenExt.jl`.

@doc "

A `Wren` model over a fittable object's estimated parameters.

`to_wren(obj, data; loglik)` returns a `WrenCore.Model` with one variable per
[`estimated_rows`](@ref)`(obj)` row, drawn from its own `prior`.
The variables are named after the rows under `θ`, as `θ.shape`.
The model rebuilds `obj` from them, and adds [`extra_logprior`](@ref) and
`loglik` to the log-density.
Its total `logjoint` matches
[`logdensity`](@ref)`(to_logdensity(obj, data), x)` at the
corresponding constrained `x`.
It returns the model only.
Sample it with `Wren`'s own tools, for example
`Wren.nuts(rng, model, niters, nchains; adtype = AutoForwardDiff())`, which
returns a `VNChain`.
`Wren.nuts` defaults to a reverse-mode Enzyme `adtype`, so pass `adtype`
explicitly unless that backend is loaded.

[`from_inference`](@ref), [`to_parameters`](@ref) and
(with `Bijectors`) [`to_parameter_distribution`](@ref) accept the
`VNChain` directly.

The model returns the law built from its parameters.
Where they give no law the log-density is `-Inf` and the law is the one at the
values in `obj`, as for [`to_turing`](@ref).

`to_wren(obj)`, with no data, is a part of a larger model.
With `part = to_wren(obj)` and `law = delay ~ part` in that model, the
parameters are drawn from their priors as `delay.shape`, no likelihood is
added, and `law` is what [`reconstruct_rows`](@ref) returns.
Build the part once, outside the larger model, and pass it in.
Building it in the body repeats that work at every evaluation, and Enzyme
reverse cannot differentiate it.
It takes any `obj` with [`parameter_rows`](@ref) and
[`reconstruct_rows`](@ref), and no keywords.

An estimated row with no prior of its own (`prior === nothing`, scored through
[`extra_logprior`](@ref)) has a flat density on its `support`.
It has no prior to draw from, so a simulated draw of it is a value near the one
in `obj`: that value on the unconstrained scale plus a tenth of a standard
normal.
`Wren.nuts` starts each chain from such a draw by default.
An object that estimates nothing is an `ArgumentError`.
An unknown keyword is an `ArgumentError` naming it and the valid set.

Because `Wren.nuts` evaluates `reconstruct_rows` under automatic
differentiation, each estimated field of `obj`'s type must be generically typed
(`<: Real`).

The parameters of a model with data are always under `θ`, so unlike
[`to_turing`](@ref) there is no `prefix` keyword.
This method is available only when `Wren` is loaded.

# Arguments
- `obj`: the template fittable object, carrying its [`parameter_rows`](@ref).
- `data`: the observed records scored by `loglik`.
  Leave it out for a part of a larger model.

# Keyword Arguments
- `loglik`: a reducer `(obj, data) -> Real` scoring `data` against the
  reconstructed object (default: [`default_loglik`](@ref)`(obj)`, which sums
  `logpdf(obj, record)` unless `obj` has a likelihood of its own).

# Examples
```jldoctest
using DistributionsInference, Distributions, Wren, ForwardDiff, Random
using DistributionsInference: from_inference, to_wren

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

function DistributionsInference.reconstruct_rows(
        d::WrenGammaLeaf, x::AbstractVector
    )
    return WrenGammaLeaf(x[1], d.scale)
end

leaf = WrenGammaLeaf(2.0, 1.0)
data = [1.5, 2.0, 3.2]

model = to_wren(leaf, data)
chain = Wren.nuts(Random.Xoshiro(1), model, 50, 1;
    adtype = Wren.AutoForwardDiff(), progress = false)
fitted = from_inference(leaf, chain, mean)
fitted.scale

# output

1.0
```

# See also
- [`to_logdensity`](@ref): the PPL-neutral log-density this wraps.
- [`to_turing`](@ref): the `DynamicPPL` alternative.
- [`from_inference`](@ref) / [`to_parameters`](@ref):
  read a sampled chain back onto `obj`.
"
function to_wren end

function to_wren(obj, rest...; kwargs...)
    length(rest) < 2 && return _extension_required(
        :to_wren, "Wren", "DistributionsInferenceWrenExt"
    )
    return _model_only(:to_wren, "`Wren.nuts(rng, model, niters)`")
end
