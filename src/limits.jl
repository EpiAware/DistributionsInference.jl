# An array prior whose values are each changed to the unconstrained scale by
# their own limits, for laws that no package with changes of scale knows.

@doc "

The limits of each value of an array prior.

`prior_limits(law)` returns `(lower, upper)`, each a number for all the values
or an array of the size of `law`, or `nothing` for a law that has not said.
Samplers work on an unconstrained scale, and the packages that change to it go
by the type of a law, so one of your own is an error there.
With a method, [`to_turing`](@ref), [`to_wren`](@ref) and
[`to_logdensity`](@ref) change each value by its own limits: as it is where both
are infinite, and through a log or a logit where one or both are finite.
The values have to be free to vary one by one between their limits.
Turing and Wren also draw from the prior, so there the law needs a method of
`Distributions._rand!`.

# Arguments
- `law`: a multivariate or matrix distribution.

# Examples
```jldoctest
using InferenceAdapters, Distributions

# Heavy tails for the first value, and normal ones for the rest.
struct Slopes <: ContinuousMultivariateDistribution
    n::Int
end
Base.length(d::Slopes) = d.n
Distributions._logpdf(::Slopes, x::AbstractVector{<:Real}) =
    logpdf(TDist(3), x[1]) + sum(logpdf.(Normal(), x[2:end]))
InferenceAdapters.prior_limits(::Slopes) = (-Inf, Inf)

InferenceAdapters.prior_limits(Slopes(3))

# output

(-Inf, Inf)
```

# See also
- [`parameter_rows`](@ref): the rows that such a law is the prior of.
"
prior_limits(law) = nothing

const _ArrayLaw{N, F} =
    Distributions.Distribution{Distributions.ArrayLikeVariate{N}, F}

# A law with the limits of its values, by which the extensions change the scale.
# `limits` is `nothing` where every one is infinite, so that the type says that
# there is nothing to change.
struct _Limited{N, F <: Distributions.ValueSupport, D, L} <: _ArrayLaw{N, F}
    law::D
    limits::L
end
_Limited(law::D, limits::L) where {N, F, D <: _ArrayLaw{N, F}, L} =
    _Limited{N, F, D, L}(law, limits)
Base.size(d::_Limited) = size(d.law)
Base.length(d::_Limited) = length(d.law)
Base.eltype(::Type{<:_Limited{<:Any, <:Any, D}}) where {D} = eltype(D)
Base.show(io::IO, d::_Limited) = show(io, d.law)
Distributions.insupport(d::_Limited{N}, x::AbstractArray{<:Real, N}) where {N} =
    Distributions.insupport(d.law, x)
Distributions._logpdf(d::_Limited{N}, x::AbstractArray{<:Real, N}) where {N} =
    Distributions.logpdf(d.law, x)
# Distributions has a method of its own for a matrix.
Distributions._logpdf(d::_Limited{2}, x::AbstractMatrix{<:Real}) =
    Distributions.logpdf(d.law, x)
Base.rand(rng::Random.AbstractRNG, d::_Limited) = rand(rng, d.law)

# Decided once, when a problem is built.
function _by_limits(law)
    limits = prior_limits(law)
    limits === nothing && return law
    lower, upper = map(limits) do limit
        full = limit isa AbstractArray ? limit : fill(limit, size(law))
        size(full) == size(law) || throw(
            DimensionMismatch(
                "`prior_limits` gives limits of size $(size(full)) for a law " *
                    "of size $(size(law))"
            )
        )
        vec(Float64[primal(v) for v in full])
    end
    all(==(-Inf), lower) && all(==(Inf), upper) &&
        return _Limited(law, nothing)
    return _Limited(law, (lower, upper))
end

# Independent laws of different types, one for each value. Those of one type are
# scored in one loop, which knows the type.
struct _Separate{N, F <: Distributions.ValueSupport, L, G <: Tuple} <:
    _ArrayLaw{N, F}
    laws::L
    groups::G
end
function _Separate(laws::AbstractArray{<:Any, N}) where {N}
    F = all(d -> d isa Distributions.DiscreteDistribution, laws) ?
        Distributions.Discrete : Distributions.Continuous
    groups = map(Tuple(unique(map(typeof, vec(laws))))) do T
        at = findall(d -> typeof(d) === T, vec(laws))
        (T[laws[i] for i in at], at)
    end
    return _Separate{N, F, typeof(laws), typeof(groups)}(laws, groups)
end
Base.size(d::_Separate) = size(d.laws)
Base.length(d::_Separate) = length(d.laws)
Base.eltype(::Type{<:_Separate}) = Float64
Base.show(io::IO, d::_Separate) = print(io, "[", join(d.laws, ", "), "]")
Distributions.insupport(
    d::_Separate{N}, x::AbstractArray{<:Real, N}
) where {N} = size(x) == size(d) &&
    all(splat(Distributions.insupport), zip(d.laws, x))
Distributions._logpdf(d::_Separate{N}, x::AbstractArray{<:Real, N}) where {N} =
    _score_groups(d.groups, x)
Distributions._logpdf(d::_Separate{2}, x::AbstractMatrix{<:Real}) =
    _score_groups(d.groups, x)
_score_groups(::Tuple{}, x) = zero(float(eltype(x)))
_score_groups(groups::Tuple, x) =
    _score_group(first(groups)..., x) + _score_groups(Base.tail(groups), x)
function _score_group(laws, at, x)
    total = zero(float(eltype(x)))
    for k in eachindex(laws, at)
        total += Distributions.logpdf(laws[k], x[at[k]])
    end
    return total
end
Base.rand(rng::Random.AbstractRNG, d::_Separate) =
    [float(rand(rng, law)) for law in d.laws]
prior_limits(d::_Separate) = (map(minimum, d.laws), map(maximum, d.laws))

# A row with a law for each of its values.
function _separate(row, dims)
    _check_prior(row.name, row.prior)
    size(row.prior) == dims || _throw_prior_size(row, dims)
    return _of_each(map(identity, row.prior))
end
# Laws of one type stay a product, which every package knows.
_of_each(laws) = isconcretetype(eltype(laws)) ?
    Distributions.product_distribution(laws) : _by_limits(_Separate(laws))
_of_each(laws::Tuple) = _of_each(collect(laws))
# A product of laws of different types is slow in Wren and Turing, and Enzyme
# cannot follow it there.
_split_product(prior) = prior
_split_product(prior::Distributions.Product) =
    isconcretetype(eltype(prior.v)) ? prior : _of_each(prior.v)
_split_product(prior::Distributions.ProductDistribution{<:Any, 0}) =
    eltype(prior.dists) <: Distributions.UnivariateDistribution &&
    isconcretetype(eltype(prior.dists)) ? prior : _of_each(prior.dists)

# From the unconstrained scale to the values and back, between arrays of the
# sizes `from` and `to`.
struct _FromFree{L, A, B}
    limits::L
    from::A
    to::B
end
struct _ToFree{L, A, B}
    limits::L
    from::A
    to::B
end
_reversed(f::_FromFree) = _ToFree(f.limits, f.to, f.from)
_reversed(f::_ToFree) = _FromFree(f.limits, f.to, f.from)
(f::_FromFree)(z) = first(_with_slope(f, z))
(f::_ToFree)(x) = first(_with_slope(f, x))
_shape(x::AbstractVector, ::Dims{1}) = x
_shape(x, dims) = reshape(x, dims)
_with_slope(f::Union{_FromFree{Nothing}, _ToFree{Nothing}}, x) =
    _shape(x, f.to), zero(float(eltype(x)))
_with_slope(f::_FromFree, z) = _each_by_limits(_into, f, z)
_with_slope(f::_ToFree, x) = _each_by_limits(_out_of, f, x)
function _each_by_limits(change::F, f, from) where {F}
    lower, upper = f.limits
    to = Vector{float(eltype(from))}(undef, length(from))
    slope = zero(eltype(to))
    for i in eachindex(to, lower, upper)
        value, own = change(from[i], lower[i], upper[i])
        to[i] = value
        slope += own
    end
    return _shape(to, f.to), slope
end
# One value and the log of the slope there.
function _into(z, lower, upper)
    isinf(lower) && isinf(upper) && return z, zero(z)
    isinf(upper) && return lower + exp(z), z
    isinf(lower) && return upper - exp(z), z
    width = upper - lower
    return lower + width / (1 + exp(-z)),
        log(width) - abs(z) - 2 * log1p(exp(-abs(z)))
end
function _out_of(x, lower, upper)
    isinf(lower) && isinf(upper) && return x, zero(x)
    isinf(upper) && return log(x - lower), -log(x - lower)
    isinf(lower) && return log(upper - x), -log(upper - x)
    below, above = log(x - lower), log(upper - x)
    return below - above, log(upper - lower) - below - above
end
