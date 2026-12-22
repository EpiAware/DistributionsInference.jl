# A negative binomial in its mean and dispersion, `NegBin(R, k)`, as a fittable
# family. `Distributions.NegativeBinomial(r, p)` is fittable already, but its
# `(r, p)` scale is the wrong one for offspring data: a prior and a readback
# are wanted on the mean `R` and the dispersion `k`. The two are one law,
# `NegBin(R, k) == NegativeBinomial(k, k / (k + R))`, and every density and
# sampling call delegates to it.

@doc "

A negative binomial with mean `R` and dispersion `k`.

`NegBin(R, k)` has mean `R` and variance `R + R^2 / k`, so a small `k` is a
heavy-tailed, over-dispersed law and `k -> Inf` approaches a `Poisson(R)`. It is
the same law as `NegativeBinomial(k, k / (k + R))`, to which `pdf`, `logpdf`,
`cdf`, `logcdf` and `rand` delegate.

It is fittable as it stands: [`parameter_rows`](@ref) gives the rows `:R` and
`:k`, both positive, each with a weakly informative default prior
([`default_prior`](@ref)), and [`reconstruct_rows`](@ref) rebuilds a `NegBin`. A
fitted result read back with [`from_inference`](@ref) is a `NegBin`
with fields `R` and `k`.

# Arguments
- `R`: the mean, positive.
- `k`: the dispersion, positive.

# Examples
```jldoctest
using DistributionsInference, Distributions

d = NegBin(1.5, 0.5)
(mean(d), var(d))

# output

(1.5, 6.0)
```

# See also
- [`parameter_rows`](@ref), [`reconstruct_rows`](@ref): the fit protocol it
  carries.
"
struct NegBin{T <: Real} <: Distributions.DiscreteUnivariateDistribution
    R::T
    k::T
    function NegBin{T}(R, k; check_args::Bool = true) where {T <: Real}
        if check_args && !(R > 0 && k > 0)
            throw(
                DomainError(
                    (R, k), "NegBin needs a positive mean R and dispersion k"
                )
            )
        end
        return new{T}(R, k)
    end
end

function NegBin(R::Real, k::Real; check_args::Bool = true)
    T = float(promote_type(typeof(R), typeof(k)))
    return NegBin{T}(T(R), T(k); check_args = check_args)
end

# The `(r, p)` law this is, built without argument checks so a sampler or
# optimiser proposal at the boundary scores as a non-finite log-density.
function _nb(d::NegBin)
    return Distributions.NegativeBinomial(
        d.k, d.k / (d.k + d.R); check_args = false
    )
end

Distributions.params(d::NegBin) = (d.R, d.k)
Base.eltype(::Type{<:NegBin}) = Int
Distributions.minimum(::NegBin) = 0
Distributions.maximum(::NegBin) = Inf
Distributions.insupport(::NegBin, x::Real) = isinteger(x) && x >= 0
Distributions.mean(d::NegBin) = d.R
Distributions.var(d::NegBin) = d.R + d.R^2 / d.k
Distributions.logpdf(d::NegBin, x::Real) = Distributions.logpdf(_nb(d), x)
Distributions.pdf(d::NegBin, x::Real) = Distributions.pdf(_nb(d), x)
Distributions.cdf(d::NegBin, x::Real) = Distributions.cdf(_nb(d), x)
Distributions.logcdf(d::NegBin, x::Real) = Distributions.logcdf(_nb(d), x)
Base.rand(rng::Random.AbstractRNG, d::NegBin) = rand(rng, _nb(d))
Base.:(==)(a::NegBin, b::NegBin) = a.R == b.R && a.k == b.k

function ComposedDistributions.param_supports(::NegBin)
    return ((0.0, Inf), (0.0, Inf))
end

function parameter_rows(d::NegBin)
    rows = (
        (name = :R, value = d.R, prior = nothing, support = (0.0, Inf)),
        (name = :k, value = d.k, prior = nothing, support = (0.0, Inf)),
    )
    return map(row -> merge(row, (; prior = default_prior(row))), rows)
end

function reconstruct_rows(d::NegBin, x::AbstractVector)
    length(x) == 2 || throw(
        DimensionMismatch(
            "NegBin has 2 estimated parameters, got a flat vector of " *
                "length $(length(x))"
        )
    )
    T = float(promote_type(typeof(x[1]), typeof(x[2])))
    return NegBin{T}(T(x[1]), T(x[2]); check_args = false)
end
