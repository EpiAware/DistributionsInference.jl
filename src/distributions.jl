# The fit protocol for standard `Distributions.jl` families, so a plain
# `Gamma`, `LogNormal`, ... is fittable without hand-written methods.
#
# ComposedDistributions knows the names and the ranges of the parameters and how
# to rebuild a law from them, so a distribution has one set of names standalone,
# inside a modifier and inside a composed tree.

# Whether `d` is a plain law with known ranges. A wrapper is not, as rebuilding
# the law inside it would lose the wrapper.
_is_family(d) = false
function _is_family(d::Distributions.UnivariateDistribution)
    return ComposedDistributions.free_leaf(d) === d &&
        all(!isnothing, ComposedDistributions.param_supports(d))
end

# Whether each parameter can be estimated, as a `Val`. A sampler moves in real
# numbers, so a parameter whose field is declared as an integer, such as the
# number of trials of a `Binomial`, is fixed. The declared type is asked and not
# the value, which is an integer for `LogLogistic(5, 1)` too.
@generated function _estimable(::Type{D}, ::Type{P}) where {D, P}
    family = Base.unwrap_unionall(Base.typename(D).wrapper)
    return ntuple(fieldcount(P)) do i
        declared = i <= fieldcount(D) ? fieldtype(family, i) : Any
        return Val(
            !(
                declared isa DataType && declared <: Integer &&
                    fieldtype(P, i) <: Integer
            )
        )
    end
end
_estimable(d) = _estimable(typeof(d), typeof(Distributions.params(d)))
_n_estimable(d) = count(==(Val(true)), _estimable(d))

@doc "

Parameter rows for a univariate `Distributions.jl` law, every parameter
estimated under a default prior.

`parameter_rows(d)` returns one row per parameter for any law whose parameter
ranges ComposedDistributions knows, such as `Normal`, `Gamma`,
`InverseGaussian` or `NegativeBinomial`. The rows are named after the family's
own fields with Greek letters spelt in Latin (`Gamma` is `:alpha` and `:theta`,
`Normal` is `:mu` and `:sigma`, `Exponential` is `:theta`). Each row's `support`
is the parameter's own admissible domain and its `prior` is
[`default_prior`](@ref), so a distribution is fittable as it stands. A parameter
that has to be an integer, such as the number of trials of a `Binomial`, is
fixed. Use
[`with_priors`](@ref) to override a prior, and [`reconstruct_rows`](@ref) to
rebuild the family from a flat vector.

A law with an unknown range is an `ArgumentError`. Give its type a
`ComposedDistributions.param_supports` method, or implement `parameter_rows` and
`reconstruct_rows` for it.

# Arguments
- `d`: the distribution.

# Examples
```jldoctest
using DistributionsInference, Distributions

rows = parameter_rows(Gamma(2.0, 1.0))
[row.name for row in rows]

# output

2-element Vector{Symbol}:
 :alpha
 :theta
```

# See also
- [`with_priors`](@ref): override the default priors.
- [`reconstruct_rows`](@ref): rebuild the distribution from a flat vector.
"
function parameter_rows(d::Distributions.UnivariateDistribution)
    d isa Distributions.AbstractMixtureModel && _throw_mixture(d)
    inner = _inner(d)
    inner === nothing || return parameter_rows(inner)
    ComposedDistributions.free_leaf(d) === d || _throw_no_rows(d)
    return map(
        ComposedDistributions.param_names(d), Distributions.params(d),
        ComposedDistributions.param_supports(d), _estimable(d)
    ) do name, value, support, estimable
        row = (; name, value, prior = nothing, support)
        return estimable === Val(true) ?
            merge(row, (; prior = default_prior(row))) : row
    end
end

@noinline function _throw_mixture(d)
    throw(
        ArgumentError(
            "a mixture cannot be fitted as it stands; to fit one, write a " *
                "type of your own with `parameter_rows` and " *
                "`reconstruct_rows` methods"
        )
    )
end

# The law with its estimated parameters taken from `x`. A proposal at the edge
# of a range must not throw, which `rebuild_leaf` sees to.
function _rebuild_family(d, x)
    n = _n_estimable(d)
    length(x) == n || throw(
        DimensionMismatch(
            "$(nameof(typeof(d))) has $n estimated parameter(s), got a flat " *
                "vector of length $(length(x))"
        )
    )
    values = _fill_values(Distributions.params(d), _estimable(d), x, 1)
    return ComposedDistributions.rebuild_leaf(d, values)
end

# The parameter values with those to estimate read from `x`, starting at `i`.
# One at a time, as Enzyme cannot index a tuple of integers and reals.
_fill_values(::Tuple{}, ::Tuple{}, x, i) = ()
function _fill_values(values::Tuple, estimable::Tuple{Val{true}, Vararg}, x, i)
    rest = _fill_values(Base.tail(values), Base.tail(estimable), x, i + 1)
    return (x[i], rest...)
end
function _fill_values(values::Tuple, estimable::Tuple{Val{false}, Vararg}, x, i)
    rest = _fill_values(Base.tail(values), Base.tail(estimable), x, i)
    return (first(values), rest...)
end

# Whether the parameters make a law. The range of each one alone cannot say so
# for the bounds of a `Uniform`, which have to be in order.
function _is_law(obj)
    inner = _inner(obj)
    return inner === nothing || _is_law(inner)
end
_is_law(d::Distributions.Uniform) = d.a < d.b

# A truncated law is fitted through the law it truncates. The mass kept of a
# plain law needs an AD-safe `cdf`.
_inner(d::Distributions.Truncated) = d.untruncated
function reconstruct_rows(d::Distributions.Truncated, x::AbstractVector)
    law = reconstruct_rows(d.untruncated, x)
    _is_family(d.untruncated) &&
        return truncated_ad_safe(law, d.lower, d.upper)
    return Distributions.truncated(law; lower = d.lower, upper = d.upper)
end
