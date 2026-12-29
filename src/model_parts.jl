# A model of several parts, as a named tuple.

const _Parts = NamedTuple{<:Any, <:Tuple{Any, Vararg}}

# A distribution on its own is known in a model, and a part can be anything,
# such as a table that a likelihood reads.
_part_rows(::Distributions.UnivariateDistribution) = ()
_part_rows(part) = _has_rows(part) ? estimated_rows(part) : ()
_has_rows(::_Parts) = true
_has_rows(part) = _has_own_method(parameter_rows, part)
_in_part(name, row) = merge(
    row, (; name = row.name === :value ? name : Symbol(name, ".", row.name))
)
estimated_rows(parts::_Parts) = map(
    identity, NamedTuple[
        _in_part(name, row) for (name, part) in pairs(parts)
            for row in _part_rows(part)
    ]
)
parameter_rows(parts::_Parts) = estimated_rows(parts)

function _set(parts::_Parts, changes)
    for (path, _) in changes
        first(path) isa _Together && throw(
            ArgumentError(
                "a joint prior goes to one part of a model, as in " *
                    "`:delay => (; ...)`; got `$(first(path))`"
            )
        )
        haskey(parts, first(path)) || throw(
            ArgumentError(
                "there is no `$(first(path))` in the model. There is: " *
                    join(keys(parts), ", ")
            )
        )
    end
    return NamedTuple{keys(parts)}(
        map(keys(parts), values(parts)) do name, part
            own = _Change[
                (Base.tail(path), setting) for (path, setting) in changes
                    if first(path) === name
            ]
            isempty(own) ? part : _set(part, own)
        end
    )
end
_all_uncertain(parts::_Parts) = map(uncertain, parts)

# The parts with where the values of each are in the flat vector.
struct _Model{P <: NamedTuple, A <: NamedTuple}
    parts::P
    at::A
end
function _Model(parts::_Parts)
    n = 0
    at = map(parts) do part
        k = sum(_row_length, _part_rows(part); init = 0)
        n += k
        k == 0 ? nothing : ((n - k + 1):n)
    end
    return _Model(parts, at)
end
Base.show(io::IO, m::_Model) = print(io, m.parts)
estimated_rows(m::_Model) = estimated_rows(m.parts)
parameter_rows(m::_Model) = estimated_rows(m.parts)
model_priors(m::_Model) = Symbol[
    _in_part(name, (; name = own)).name for (name, part) in pairs(m.parts)
        if m.at[name] !== nothing for own in model_priors(part)
]
_scored(m::_Model) = _Model(map(_scored, m.parts), m.at)
_is_law(::NamedTuple) = true

reconstruct_rows(m::_Model, x::AbstractVector) =
    map((part, at) -> _rebuilt_part(part, at, x), m.parts, m.at)
_rebuilt_part(part, ::Nothing, x) = part
_rebuilt_part(part, at, x) = reconstruct_rows(part, x[at])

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
