# Native fit-protocol methods (`parameter_rows` and splat `reconstruct`) for
# standard parametric `Distributions.jl` univariate families.
#
# Dispatch is restricted to an explicit closed union of parametric families
# whose constructor accepts `Distributions.params(d)` positionally. Wrapper
# distributions (`Truncated`, `MixtureModel`, `PrimaryCensored`,
# `IntervalCensored`, `AbstractModifiedDistribution`) also subtype
# `UnivariateDistribution`, so an unrestricted fallback would report flattened
# wrapper parameters that cannot be splatted back into their type wrapper;
# keeping the union explicit avoids that hazard and leaves wrappers to their
# own extensions or the generic `ArgumentError` fallback.
#
# Every row reported on a bare distribution is fixed (`prior = nothing`,
# `flat_dimension == 0`), matching
# `DistributionsInferenceModifiedDistributionsExt`: a bare `Distributions.jl`
# struct carries no prior of its own. Attach priors via `with_priors(d; ...)`
# paired with a `loglik` (or inside a composed tree), or override
# `parameter_rows` for a family — `reconstruct` below merges fixed and
# estimated values in row order and splats into the distribution's type wrapper
# automatically.

const _BareUnivariateDistribution = Union{
    Distributions.Bernoulli,
    Distributions.Beta,
    Distributions.Cauchy,
    Distributions.Exponential,
    Distributions.Gamma,
    Distributions.Geometric,
    Distributions.InverseGamma,
    Distributions.Laplace,
    Distributions.LogNormal,
    Distributions.Logistic,
    Distributions.NegativeBinomial,
    Distributions.Normal,
    Distributions.Pareto,
    Distributions.Poisson,
    Distributions.Uniform,
    Distributions.Weibull,
}

# Each entry maps a parametric family to `(name, support)` pairs in
# `Distributions.params(d)` positional order, carrying parameter-domain
# supports rather than the distribution's data support.
_bare_param_specs(::Distributions.Normal) = ((:mu, (-Inf, Inf)), (:sigma, (0.0, Inf)))
_bare_param_specs(::Distributions.LogNormal) = ((:mu, (-Inf, Inf)), (:sigma, (0.0, Inf)))
_bare_param_specs(::Distributions.Gamma) = ((:shape, (0.0, Inf)), (:scale, (0.0, Inf)))
_bare_param_specs(::Distributions.Weibull) = ((:shape, (0.0, Inf)), (:scale, (0.0, Inf)))
_bare_param_specs(::Distributions.Exponential) = ((:scale, (0.0, Inf)),)
_bare_param_specs(::Distributions.Uniform) = ((:lower, (-Inf, Inf)), (:upper, (-Inf, Inf)))
_bare_param_specs(::Distributions.Beta) = ((:alpha, (0.0, Inf)), (:beta, (0.0, Inf)))
function _bare_param_specs(::Distributions.InverseGamma)
    return ((:shape, (0.0, Inf)), (:scale, (0.0, Inf)))
end
_bare_param_specs(::Distributions.Cauchy) = ((:mu, (-Inf, Inf)), (:scale, (0.0, Inf)))
_bare_param_specs(::Distributions.Laplace) = ((:mu, (-Inf, Inf)), (:scale, (0.0, Inf)))
_bare_param_specs(::Distributions.Logistic) = ((:mu, (-Inf, Inf)), (:scale, (0.0, Inf)))
_bare_param_specs(::Distributions.Pareto) = ((:shape, (0.0, Inf)), (:scale, (0.0, Inf)))
_bare_param_specs(::Distributions.Poisson) = ((:lambda, (0.0, Inf)),)
_bare_param_specs(::Distributions.Bernoulli) = ((:p, (0.0, 1.0)),)
_bare_param_specs(::Distributions.Geometric) = ((:p, (0.0, 1.0)),)
_bare_param_specs(::Distributions.NegativeBinomial) = ((:r, (0.0, Inf)), (:p, (0.0, 1.0)))

function parameter_rows(d::_BareUnivariateDistribution)
    vals = Distributions.params(d)
    specs = _bare_param_specs(d)
    return [
        (
            name = specs[i][1], value = vals[i], prior = nothing,
            support = specs[i][2],
        ) for i in eachindex(specs)
    ]
end

# Static-arity reconstruction for 1- and 2-parameter bare families avoids
# dynamic splatting and heap allocation so AD tracers flow cleanly.
function _splat_reconstruct(
        d::_BareUnivariateDistribution, rows, x::AbstractVector, ::Val{1}
    )
    v1 = rows[1].prior === nothing ? rows[1].value : x[1]
    return Base.typename(typeof(d)).wrapper(v1)
end

function _splat_reconstruct(
        d::_BareUnivariateDistribution, rows, x::AbstractVector, ::Val{2}
    )
    p1 = rows[1].prior !== nothing
    p2 = rows[2].prior !== nothing
    v1 = p1 ? x[1] : rows[1].value
    v2 = p2 ? x[p1 ? 2 : 1] : rows[2].value
    return Base.typename(typeof(d)).wrapper(v1, v2)
end

function reconstruct(d::_BareUnivariateDistribution, x::AbstractVector)
    rows = parameter_rows(d)
    n = count(row -> row.prior !== nothing, rows)
    length(x) == n || throw(
        DimensionMismatch(
            "$(typeof(d)) has $n estimated parameter(s), got flat vector of " *
                "length $(length(x))"
        )
    )
    n == 0 && return d
    return _splat_reconstruct(d, rows, x, Val(length(_bare_param_specs(d))))
end
