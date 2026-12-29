# The fit protocol for standard `Distributions.jl` families, so a plain
# `Gamma`, `LogNormal`, ... is fittable without hand-written methods.
#
# Whether `d` is a plain law, made of its parameters and nothing else. A wrapper
# is not, as rebuilding the law inside it would lose the wrapper. A type that is
# not a distribution says that it is one by having a method of `param_supports`.
function _is_family(d)
    _inner(d) === nothing || return false
    supports = param_supports(d)
    return supports !== nothing && all(!isnothing, supports)
end
_is_family(d::Distributions.UnivariateDistribution) =
    _inner(d) === nothing && !_holds_law(d) &&
    _all_real(typeof(Distributions.params(d)))
_is_family(::Distributions.AbstractMixtureModel) = false
_all_real(::Type{P}) where {P} = all(T -> T <: Real, fieldtypes(P))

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

Parameter rows for a univariate `Distributions.jl` law.

`parameter_rows(d)` returns one row per parameter for any law whose parameter
ranges are known, such as `Normal`, `Gamma`,
`InverseGaussian` or `NegativeBinomial`. The rows are named after the family's
own fields with Greek letters spelt in Latin (`Gamma` is `:alpha` and `:theta`,
`Normal` is `:mu` and `:sigma`, `Exponential` is `:theta`). Each row's `support`
is the parameter's own admissible domain and its `prior` is
[`default_prior`](@ref), which [`uncertain`](@ref)`(d)` gives it; a fit takes a
parameter as known until then. One that has to be an integer, such as the number
of trials of a `Binomial`, is always known.

A parameter whose range is not known has no default prior, so it needs one of
its own or a [`param_supports`](@ref) method for the type.

# Arguments
- `d`: the distribution.

# Examples
```jldoctest
using InferenceAdapters, Distributions

rows = parameter_rows(Gamma(2.0, 1.0))
[row.name for row in rows]

# output

2-element Vector{Symbol}:
 :alpha
 :theta
```

# See also
- [`uncertain`](@ref): says which parameters are unknown.
- [`reconstruct_rows`](@ref): rebuild the distribution from a flat vector.
"
function parameter_rows(d::Distributions.UnivariateDistribution)
    d isa Distributions.AbstractMixtureModel && _throw_mixture(d)
    inner = _inner(d)
    inner === nothing || return parameter_rows(inner)
    _is_family(d) || _throw_no_rows(d)
    return _family_rows(d)
end
function _family_rows(d)
    _check_names(d)
    return map(
        param_names(d), Distributions.params(d), param_supports(d),
        _estimable(d)
    ) do name, value, support, estimable
        row = (; name, value, prior = nothing, support)
        estimable === Val(true) || return row
        prior = support === nothing ? _NoDefault() : default_prior(row)
        return merge(row, (; prior))
    end
end

# Names that come from the fields are wrong where `params` has another order.
function _check_names(d)
    values = Distributions.params(d)
    names, fields = param_names(d), fieldnames(typeof(d))
    length(fields) >= length(values) || return nothing
    for (name, value, field) in zip(names, values, fields)
        name === _in_latin(field) || continue
        isequal(getfield(d, field), value) || throw(
            ArgumentError(
                "`params` of $(_kind(d)) has another order than its fields, " *
                    "so the names of its parameters are not known. Give them " *
                    "with a method of `InferenceAdapters.param_names`"
            )
        )
    end
    return nothing
end

# In place of the default prior of a parameter whose range is not known. Only a
# prior that is given to it can be fitted.
struct _NoDefault end

# A wrapper with no methods of its own, whose parameters are not those of a law.
_holds_law(d) =
    any(T -> T <: Distributions.Distribution, fieldtypes(typeof(d)))
_holds_law(::Distributions.InverseGamma) = false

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
            "$(_kind(d)) has $n estimated parameter(s), got a flat " *
                "vector of length $(length(x))"
        )
    )
    values = _fill_values(Distributions.params(d), _estimable(d), x, 1)
    return rebuild_leaf(d, values)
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

# A law scaled and shifted by numbers.
_inner(d::Distributions.AffineDistribution) = d.ρ
reconstruct_rows(d::Distributions.AffineDistribution, x::AbstractVector) =
    Distributions.AffineDistribution(d.μ, d.σ, reconstruct_rows(d.ρ, x))

# A law censored to an interval.
_inner(d::Distributions.Censored) = d.uncensored
reconstruct_rows(d::Distributions.Censored, x::AbstractVector) =
    Distributions.censored(reconstruct_rows(d.uncensored, x), d.lower, d.upper)

# A truncated law is fitted through the law it truncates.
_inner(d::Distributions.Truncated) = d.untruncated
function reconstruct_rows(d::Distributions.Truncated, x::AbstractVector)
    law = reconstruct_rows(d.untruncated, x)
    return truncated_ad_safe(law, d.lower, d.upper)
end
