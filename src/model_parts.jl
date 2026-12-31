# A model of several parts, as a named tuple.

const _Parts = NamedTuple{<:Any, <:Tuple{Any, Vararg}}

# A distribution on its own is known in a model, and a part can be anything,
# such as a table that a likelihood reads.
_part_rows(part) = _has_rows(part) ? estimated_rows(part) : ()
_ready_part(part) = part
_ready_part(parts::_Parts) = _Model(parts)
_ready_part(d::Distributions.UnivariateDistribution) =
    _is_all_known(d) ? _Known(d) : _ready(d)
_is_all_known(d) = !_has_own_method(with_named_rows, d, []) &&
    all(row -> _is_known(row.prior), named_rows(d))
# A distribution that is taken as it is.
struct _Known{D}
    law::D
end
# An object that has every value given is the object with those values.
_ready_part(u::UncertainModel) = isempty(estimated_rows(u)) ?
    _Known(reconstruct_rows(u, Float64[])) : u
_part_rows(::_Known) = ()
_scored(part::_Known) = part
model_priors(::_Known) = Symbol[]
Base.show(io::IO, part::_Known) = print(io, part.law)
_has_rows(::_Parts) = true
_has_rows(::Real) = false
# A vector of named tuples is a table of data here, whatever its columns are.
_has_rows(::AbstractVector{<:NamedTuple}) = false
_has_rows(part) = _has_own_method(parameter_rows, part) ||
    _has_own_method(named_rows, part)
_in_part(name, row) = merge(
    row, (; name = row.name === :value ? name : Symbol(name, ".", row.name))
)
# Arguments that share a prior are a part whose rows have names of their own.
_rows_of_parts(parts) = map(
    identity, NamedTuple[
        isempty(_shared_names(part)) ? _in_part(name, row) : row
            for (name, part) in pairs(parts) for row in _part_rows(part)
    ]
)
_part_path(name, part) = isempty(_shared_names(part)) ? (name,) : ()
estimated_rows(parts::_Parts) = _rows_of_parts(map(_ready_part, parts))
parameter_rows(parts::_Parts) = estimated_rows(parts)

function _set(parts::_Parts, changes)
    changes = map(change -> _to_its_part(parts, change), changes)
    shared = mapreduce(_shared_names, vcat, values(parts); init = Symbol[])
    for (path, _) in changes
        if first(path) isa _Together
            _belongs(shared, first(path)) && continue
            throw(
                ArgumentError(
                    "a joint prior goes to one part of a model, as in " *
                        "`[(:delay, :mu), (:delay, :sigma)] => law`; got " *
                        "`$(first(path))`"
                )
            )
        end
        first(path) in keys(parts) || first(path) in shared || throw(
            ArgumentError(
                "there is no `$(first(path))` in the model. " *
                    "$(_dotted_hint(path))There is: " *
                    join(keys(parts), ", ")
            )
        )
    end
    for (path, setting) in changes
        length(path) == 1 && setting isa Known && throw(
            ArgumentError(
                "`$(only(path))` is a part of the model. Write " *
                    "`@set model.$(only(path)) = $setting` to change it"
            )
        )
    end
    return NamedTuple{keys(parts)}(
        map(keys(parts), values(parts)) do name, part
            names = _shared_names(part)
            own = isempty(names) ?
                _Change[
                    (Base.tail(path), setting) for (path, setting) in changes
                    if first(path) === name
                ] : filter(line -> _belongs(names, first(first(line))), changes)
            isempty(own) ? part : _set(part, own)
        end
    )
end
# `(delay.mu, delay.sigma) ~ law` is `(mu, sigma) ~ law` for the part `delay`,
# and `risk.log(x)` is `log(x)` for the part `risk`.
function _to_its_part(parts, (path, setting))
    first(path) isa Union{_Together, String, Cell} || return (path, setting)
    for name in keys(parts)
        inner = _within(name, path)
        inner === nothing && continue
        first(inner) isa _Together || return ((name, inner...), setting)
        names = _in_order_of(setting, first(inner).names)
        return ((name, _Together(names)), setting)
    end
    return (path, setting)
end
# The path without the part that it starts in, or `nothing` for another part.
function _within(name, path::Tuple)
    first(path) === name && length(path) > 1 && return Base.tail(path)
    inner = _within(name, first(path))
    return inner === nothing ? nothing : (inner, Base.tail(path)...)
end
_within(name, step) = nothing
_within(name, step::String) =
    startswith(step, "$name.") && occursin('(', step) ?
    String(chopprefix(step, "$name.")) : nothing
function _within(name, step::Cell)
    inner = _within(name, first(step.parts))
    return inner === nothing ? nothing : Cell([inner; step.parts[2:end]])
end
function _within(name, step::_Together)
    inner = [_within(name, _path(written)) for written in step.names]
    any(isnothing, inner) && return nothing
    return _Together(
        [length(path) == 1 ? only(path) : path for path in inner]
    )
end
_belongs(names, step) = step in names
_belongs(names, step::_Together) = !isempty(names) &&
    issubset(map(only ∘ _path, step.names), names)
_all_uncertain(parts::_Parts) = map(uncertain, parts)

# The parts with where the values of each are in the flat vector.
struct _Model{P <: NamedTuple, A <: NamedTuple}
    parts::P
    at::A
end
function _Model(given::_Parts)
    n, parts = 0, map(_ready_part, given)
    at = map(parts) do part
        k = sum(_row_length, _part_rows(part); init = 0)
        n += k
        k == 0 ? nothing : ((n - k + 1):n)
    end
    return _Model(parts, at)
end
Base.show(io::IO, m::_Model) = print(io, m.parts)
estimated_rows(m::_Model) = _rows_of_parts(m.parts)
parameter_rows(m::_Model) = _rows_of_parts(m.parts)
model_priors(m::_Model) = Symbol[
    _in_part(name, (; name = own)).name for (name, part) in pairs(m.parts)
        if m.at[name] !== nothing for own in model_priors(part)
]
_scored(m::_Model) = _Model(map(_scored, m.parts), m.at)
_is_law(::NamedTuple) = true
_no_score(::_Model) = throw(
    ArgumentError(
        "a model of several parts has no score of its own. $_LOGLIK_HINT"
    )
)
_check_records(m::_Model, data) = _no_score(m)
_check_records(m::_Model, data::AbstractVector) =
    isempty(data) ? nothing : _no_score(m)

reconstruct_rows(m::_Model, x::AbstractVector) = first(_law_and_parts(m, x))
# A line for each part, as Enzyme cannot follow a `map` over parts of different
# types where some are known.
@generated function _law_and_parts(m::_Model{<:NamedTuple{names}}, x) where {
        names,
    }
    both = [
        :(_law_and_parts_of(m.parts.$name, m.at.$name, x)) for name in names
    ]
    pairs = [gensym(name) for name in names]
    return quote
        $((:($pair = $code) for (pair, code) in zip(pairs, both))...)
        return NamedTuple{names}(($((:($pair[1]) for pair in pairs)...),)),
            NamedTuple{names}(($((:($pair[2]) for pair in pairs)...),))
    end
end
_law_and_parts_of(part, ::Nothing, x) = part, part
# Enzyme cannot tell a constant array from an active one in the same object, so
# one with decimals in it is copied.
function _law_and_parts_of(part::Array, ::Nothing, x)
    own = _own_array(part)
    return own, own
end
@generated _own_array(part::Array{T}) where {T} =
    isbitstype(T) && _holds_floats(T) ? :(_copied(part)) : :part
_holds_floats(T) = T <: AbstractFloat || any(_holds_floats, fieldtypes(T))
# One element at a time: after `copy` of a table of whole numbers and decimals,
# Enzyme forward gives a wrong gradient with no error.
function _copied(part)
    own = similar(part)
    for i in eachindex(part)
        own[i] = part[i]
    end
    return own
end
_law_and_parts_of(part::_Known, ::Nothing, x) = part.law, part.law
_law_and_parts_of(part::_Model, ::Nothing, x) = _law_and_parts(part, x)
_law_and_parts_of(part, at, x) = _law_and_parts(part, x[at])

extra_prior_state(m::_Model) = map(m.parts, m.at) do part, at
    at === nothing ? nothing : extra_prior_state(part)
end
extra_logprior(m::_Model, law, x, state) =
    _sum_extra(values(m.parts), values(m.at), values(law), values(state), x)
_sum_extra(::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, x) = 0.0
_sum_extra(parts, at, law, state, x) =
    _part_extra(first(parts), first(at), first(law), first(state), x) +
    _sum_extra(
    Base.tail(parts), Base.tail(at), Base.tail(law), Base.tail(state), x
)
_part_extra(part, ::Nothing, law, state, x) = 0.0
_part_extra(part, at, law, state, x) = extra_logprior(part, law, x[at], state)

draw_priors(rng::Random.AbstractRNG, parts::_Parts) =
    _drawn(rng, _Model(parts))
_drawn(rng, m::_Model) = map(m.parts, m.at) do part, at
    at === nothing || return _drawn(rng, part)
    return _with_numbers_of(part, at, Float64[])
end

to_logdensity(parts::_Parts, data; keywords...) =
    to_logdensity(_Model(parts), data; keywords...)
for verb in (:to_wren, :to_turing)
    @eval $verb(parts::_Parts, data; keywords...) =
        $verb(_Model(parts), data; keywords...)
end

# A chain is read back through the parts as they were given.
model_priors(parts::_Parts) = model_priors(_Model(parts))
reconstruct_rows(parts::_Parts, x::AbstractVector) =
    reconstruct_rows(_Model(parts), x)
extra_prior_state(parts::_Parts) = extra_prior_state(_Model(parts))
extra_logprior(parts::_Parts, law, x, state) =
    extra_logprior(_Model(parts), law, x, state)
