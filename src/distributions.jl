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

# A sampler moves in real numbers, so a parameter held as an integer, such as
# the number of trials of a `Binomial`, is fixed.
_is_estimable(value) = !(value isa Integer)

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
held as an integer, such as the number of trials of a `Binomial`, is fixed. Use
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
    inner = _inner(d)
    inner === nothing || return parameter_rows(inner)
    ComposedDistributions.free_leaf(d) === d || _throw_no_rows(d)
    return map(
        ComposedDistributions.param_names(d), Distributions.params(d),
        ComposedDistributions.param_supports(d)
    ) do name, value, support
        row = (; name, value, prior = nothing, support)
        return _is_estimable(value) ?
            merge(row, (; prior = default_prior(row))) : row
    end
end

# The law with its estimated parameters taken from `x`. A proposal at the edge
# of a range must not throw, which `rebuild_leaf` sees to.
function _rebuild_family(d, x)
    values = Distributions.params(d)
    n = count(_is_estimable, values)
    length(x) == n || throw(
        DimensionMismatch(
            "$(nameof(typeof(d))) has $n estimated parameter(s), got a flat " *
                "vector of length $(length(x))"
        )
    )
    return ComposedDistributions.rebuild_leaf(d, _fill_values(values, x, 1))
end

# The parameter values with those to estimate read from `x`, starting at `i`.
# One at a time, as Enzyme cannot index a tuple of integers and reals.
_fill_values(::Tuple{}, x, i) = ()
function _fill_values(values::Tuple, x, i)
    value, rest = first(values), Base.tail(values)
    _is_estimable(value) || return (value, _fill_values(rest, x, i)...)
    return (x[i], _fill_values(rest, x, i + 1)...)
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
