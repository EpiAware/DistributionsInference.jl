# A model that is a plain function of its arguments.

# The function with its arguments, some of which are unknown or have unknown
# parameters. `result` gives the call that a fit makes at each step.
struct FunctionModel{F, A <: NamedTuple}
    f::F
    args::A
end
_args(m::FunctionModel) = getfield(m, :args)
_function(m::FunctionModel) = getfield(m, :f)
_kind(m::FunctionModel) = string(nameof(_function(m)))
Base.propertynames(m::FunctionModel) = keys(_args(m))
function Base.getproperty(m::FunctionModel, name::Symbol)
    haskey(_args(m), name) && return _args(m)[name]
    for (_, part) in pairs(_args(m))
        name in _shared_names(part) && _throw_shared_argument(name, part)
    end
    return _throw_no_argument(m, name)
end
@noinline _throw_no_argument(m, name) = throw(
    ArgumentError(
        "`$(_kind(m))` has no argument `$name` here. There is: " *
            "$(join(propertynames(m), ", "))"
    )
)
function _with_arguments(m::FunctionModel, new::NamedTuple)
    foreach(name -> getproperty(m, name), keys(new))
    return FunctionModel(_function(m), merge(_args(m), new))
end
Base.:(==)(a::FunctionModel, b::FunctionModel) =
    _function(a) === _function(b) && _args(a) == _args(b)
Base.hash(m::FunctionModel, h::UInt) =
    hash(_args(m), hash(_function(m), hash(:FunctionModel, h)))

# `given` has a prior for each unknown argument, which starts at its middle.
function _function_model(f, given, known::NamedTuple)
    unknown = map(given) do pair
        _is_joint_pair(pair) && return _several_arguments(pair...)
        path, prior = _path(first(pair)), last(pair)
        length(path) == 1 && only(path) isa Symbol || throw(
            ArgumentError(
                "`$(_path_text(path))` is not the name of an argument of " *
                    "`$(nameof(f))`. Give the prior inside the argument that " *
                    "it is in"
            )
        )
        prior = last(pair)
        prior isa Distributions.Distribution || throw(
            ArgumentError(
                "`$(only(path)) ~ $prior` needs a distribution. Write " *
                    "`$(only(path)) = $prior` for a known value"
            )
        )
        only(path) => uncertain(_center(prior, nothing), prior)
    end
    names = [map(first, unknown)..., keys(known)...]
    shared = mapreduce(_shared_names ∘ last, vcat, unknown; init = Symbol[])
    allunique([names; shared]) || throw(
        ArgumentError("an argument of `$(nameof(f))` is given twice")
    )
    return FunctionModel(f, merge(NamedTuple(unknown), known))
end
# The arguments in the order that they are written in the macro.
_in_order_written(m, names) = m
_in_order_written(m::FunctionModel, names) =
    FunctionModel(_function(m), NamedTuple{names}(_args(m)))
# What the macro writes for its whole expression, which has to have an unknown.
# One can be inside an argument, as in a formula, which marks its own.
function _outermost_call(f; args...)
    names = join(("`$k`" for k in keys(args)), ", ")
    any(_has_unknown, values(args)) || throw(
        ArgumentError(
            "nothing in `$(nameof(f))` is unknown. Write `name ~ prior` for " *
                "each unknown. It has $names"
        )
    )
    return _call(f; args...)
end
# What the macro writes for a call with named arguments only.
function _call(f; args...)
    f isa Function && any(_has_unknown, values(args)) || return f(; args...)
    model = _function_model(f, (), values(args))
    # A wrong length or name shows here, and not later in a fit.
    _checked_call(model, _ready(model))
    return model
end
_has_unknown(x) = !isempty(_part_rows(_ready_part(x)))
_is_one_number(x) = x isa Uncertain && x.template isa Real

# --- An array with one prior --------------------------------------------------

struct _Array{A <: AbstractArray{<:Real}}
    value::A
end
parameter_rows(a::_Array) =
    [(; name = :value, a.value, prior = nothing, support = nothing)]
estimated_rows(a::_Array) = parameter_rows(a)
named_rows(a::_Array) =
    [merge(only(parameter_rows(a)), (; prior = a.value, together = true))]
value_paths(::_Array, row) = [()]
model_priors(::_Array) = Symbol[]
reconstruct_rows(a::_Array, x::AbstractVector) = _reshaped(x, size(a.value))
_reshaped(x, ::Tuple{Int}) = x[1:end]
_reshaped(x, size) = reshape(x[1:end], size)
Base.show(io::IO, a::_Array) = print(io, a.value)
uncertain(x::AbstractArray{<:Real}, prior::Distributions.Distribution) =
    _set(_Array(float(x)), _Change[((), prior)])

# --- A type of the user's own -------------------------------------------------

# Builds a `T` from its fields by name, so that it can be a model.
struct _Fields{T} <: Function end
(::_Fields{T})(; args...) where {T} =
    T(_of_shared_types(T, map(name -> args[name], fieldnames(T)))...)
Base.nameof(::_Fields{T}) where {T} = nameof(T)
# The numbers of fields declared with one type parameter as one type, since one
# that is known stays a `Float64` where a gradient changes the type of the rest.
# The generator cannot see the promotion rules of a package loaded after this
# one, so they are used in the code that it gives.
@generated function _of_shared_types(::Type{T}, values::Tuple) where {T}
    parameters = map(_parameter_of, fieldtypes(Base.unwrap_unionall(T)))
    parts = map(eachindex(parameters)) do i
        at = findall(==(parameters[i]), collect(parameters))
        (parameters[i] === nothing || length(at) == 1) && return :(values[$i])
        numbers = [:(_number_type($(fieldtype(values, k)))) for k in at]
        return :(_as_numbers(promote_type($(numbers...)), values[$i]))
    end
    return Expr(:tuple, parts...)
end
_number_type(T) = T <: AbstractArray ? eltype(T) : T
_as_numbers(N, x) = x
_as_numbers(::Type{N}, x::Real) where {N <: Real} = convert(N, x)
_as_numbers(::Type{N}, x::AbstractArray) where {N <: Real} =
    convert(AbstractArray{N}, x)
# The parameter that a number, or each number of an array, has as its type.
function _parameter_of(kind)
    array = Base.unwrap_unionall(kind isa TypeVar ? kind.ub : kind)
    if array isa DataType && array <: AbstractArray
        while array.name !== Base.unwrap_unionall(AbstractArray).name
            array = supertype(array)
        end
        array.parameters[1] isa TypeVar && return array.parameters[1]
    end
    return kind isa TypeVar ? kind : nothing
end
function uncertain(T::Type, given...; named...)
    T <: Distributions.Distribution && return invoke(
        uncertain, Tuple{Any, Vararg{Any}}, T, given...; named...
    )
    names = fieldnames(T)
    priors, known = [], Pair{Symbol, Any}[pairs(named)...]
    for x in filter(x -> x isa Pair, given)
        _is_joint_pair(x) || last(x) isa Distributions.Distribution ?
            push!(priors, x) : push!(known, only(_path(first(x))) => last(x))
    end
    # What has no name goes to the other fields in their order.
    unknown = mapreduce(_names_of, vcat, priors; init = Symbol[])
    taken = [unknown; first.(known)]
    in_order = filter(x -> !(x isa Pair), collect(Any, given))
    left = setdiff(names, taken)
    length(left) == length(in_order) && issubset(taken, names) || throw(
        ArgumentError(
            "`$(nameof(T))` has the fields $(join(names, ", ")), and takes a " *
                "prior or a value for each"
        )
    )
    append!(known, map(=>, left, in_order))
    foreach(name -> _check_holds(T, name), unknown)
    build = _Fields{T}()
    model = _function_model(build, Tuple(priors), NamedTuple(known))
    model = _in_order_written(model, _keys_in_order(model, names))
    _checked_call(model, _ready(model))
    _check_mixes(T, _ready(model))
    return model
end
# A gradient changes the type of what is unknown, as big numbers do here.
function _check_mixes(T, call)
    try
        reconstruct_rows(call, big.(_start_of(call)))
    catch err
        err isa MethodError && err.f === T && throw(
            ArgumentError(
                "`$(nameof(T))` cannot hold a known value beside an unknown " *
                    "one in a gradient, which changes the type of the " *
                    "unknown one. Give each field a type parameter of its own"
            )
        )
        err isa InterruptException && rethrow()
    end
    return nothing
end
# The arguments in the order of the fields, where some share a prior.
_keys_in_order(m, names) = Tuple(
    sort(
        collect(keys(_args(m))); by = key -> findfirst(
            in([_shared_names(_args(m)[key]); key]), names
        )
    )
)
function _check_holds(T, name)
    F = fieldtype(T, name)
    F isa Type && isconcretetype(F) && F <: Real && throw(
        ArgumentError(
            "the field `$name` of `$(nameof(T))` is a `$F`, which cannot " *
                "hold the numbers of a gradient. Give it a type parameter, " *
                "as in `struct $(nameof(T)){T <: Real}`"
        )
    )
    return nothing
end

# --- Arguments that share one prior -------------------------------------------

# They are one part of the model, under the name `a, b`, whose rows have the
# names of the arguments themselves. A fit gives a `_Several`, and `_spread`
# puts its values among the other arguments of the call.
struct _Arguments{names, N}
    values::NTuple{N, Float64}
    ranges::Vector{Tuple{Float64, Float64}}
end
struct _Several{V <: NamedTuple}
    values::V
end
function _several_arguments(names, law)
    names = map(only ∘ _path, _in_order_of(law, names))
    n = length(names)
    n == length(law) || throw(
        DimensionMismatch(
            "the joint prior has $(length(law)) value(s) and " *
                "`($(join(names, ", ")))` has $n"
        )
    )
    start = _center(law, zeros(n))
    args = _Arguments{Tuple(names), n}(Tuple(start), _ranges(law))
    return Symbol(join(names, ", ")) => uncertain(args, names => law)
end
_ranges(law) = fill((-Inf, Inf), length(law))
_ranges(law::Distributions.Product) = _range.(law.v)
_ranges(law::Distributions.ProductDistribution) = vec(_range.(law.dists))
_ranges(law::Distributions.MvLogNormal) = fill((0.0, Inf), length(law))
_range(law) = map(Float64, extrema(law))

const _SharedArguments = UncertainModel{<:_Arguments}
_shared_names(part) = Symbol[]
_shared_names(::UncertainModel{<:_Arguments{names}}) where {names} =
    collect(Symbol, names)
# Another prior brings its own ranges, and with known values there is no prior.
function _set(part::_SharedArguments, changes)
    if length(changes) == 1 && _is_together(first(only(changes)))
        (path, law) = only(changes)
        return last(_several_arguments(last(path).names, law))
    end
    part = invoke(_set, Tuple{Any, Any}, part, changes)
    return _has_unknown(part) ? part : reconstruct_rows(part, Float64[])
end
parameter_rows(a::_Arguments{names}) where {names} = [
    (; name, value, prior = nothing, support)
        for (name, value, support) in zip(names, a.values, a.ranges)
]
estimated_rows(a::_Arguments) = parameter_rows(a)
named_rows(a::_Arguments) =
    [merge(row, (; prior = row.value)) for row in parameter_rows(a)]
model_priors(::_Arguments) = Symbol[]
reconstruct_rows(::_Arguments{names, N}, x::AbstractVector) where {names, N} =
    _Several(NamedTuple{names}(ntuple(i -> x[i], Val(N))))
Base.show(io::IO, ::_Arguments{names}) where {names} =
    print(io, "(", join(names, ", "), ")")

@generated function _spread(args::NamedTuple{names, T}) where {names, T}
    types = fieldtypes(T)
    any(t -> t <: _Several, types) || return :args
    each = [
        t <: _Several ? :(args[$i].values) :
            :(NamedTuple{$((names[i],))}((args[$i],)))
            for (i, t) in enumerate(types)
    ]
    return :(merge($(each...)))
end
@noinline _throw_shared_argument(name, part) = throw(
    ArgumentError(
        "`$name` shares a prior with the others of " *
            "($(join(_shared_names(part), ", "))). Set all of them with " *
            "`uncertain`, or read it from `priors(model)`"
    )
)

# --- What a fit reads ---------------------------------------------------------

struct _Call{F, M <: _Model}
    f::F
    args::M
end
_ready(m::FunctionModel) = _Call(_function(m), _Model(_args(m)))
_ready_part(m::FunctionModel) = _ready(m)
_kind(c::_Call) = string(nameof(c.f))
estimated_rows(c::_Call) = estimated_rows(c.args)
parameter_rows(c::_Call) = parameter_rows(c.args)
model_priors(c::_Call) = model_priors(c.args)
_scored(c::_Call) = _Call(c.f, _scored(c.args))
reconstruct_rows(c::_Call, x::AbstractVector) = first(_law_and_parts(c, x))
function _law_and_parts(c::_Call, x)
    args, parts = _law_and_parts(c.args, x)
    return c.f(; _spread(args)...), parts
end
_law_and_parts_of(c::_Call, ::Nothing, x) = _law_and_parts(c, x)
extra_prior_state(c::_Call) = extra_prior_state(c.args)
extra_logprior(c::_Call, parts, x, state) =
    extra_logprior(c.args, parts, x, state)
Base.show(io::IO, c::_Call) = print(io, _kind(c), "(...)")

_with_numbers(c::_Call, x) =
    FunctionModel(c.f, _spread(_with_numbers(c.args, x)))
_with_numbers(m::_Model, x) =
    map((part, at) -> _with_numbers_of(part, at, x), m.parts, m.at)
_with_numbers_of(part, at, x) = first(_law_and_parts_of(part, at, x))
_with_numbers_of(part::Union{_Call, _Model}, at, x) =
    _with_numbers(part, at === nothing ? x : x[at])
_drawn(rng, c::_Call) = FunctionModel(c.f, _spread(_drawn(rng, c.args)))
# What the function gives, once every argument is known.
function (m::FunctionModel)()
    _has_unknown(m) && throw(
        ArgumentError(
            "`$(_kind(m))` still has unknown arguments. Fit it, or set each " *
                "with `uncertain(model, name => value)`"
        )
    )
    return _law(_args(m), _function(m))
end
_law(args, f) = f(; _evaluated(args)...)
_evaluated(x) = x
_evaluated(m::FunctionModel) = m()
_evaluated(x::NamedTuple) = map(_evaluated, x)

parameter_rows(m::FunctionModel) = parameter_rows(_ready(m))
estimated_rows(m::FunctionModel) = estimated_rows(_ready(m))
model_priors(m::FunctionModel) = model_priors(_ready(m))
reconstruct_rows(m::FunctionModel, x::AbstractVector) =
    reconstruct_rows(_ready(m), x)
extra_prior_state(m::FunctionModel) = extra_prior_state(_ready(m))

# --- Priors by name -----------------------------------------------------------

_set(m::FunctionModel, changes) =
    FunctionModel(_function(m), _spread(_set(_args(m), changes)::NamedTuple))
_all_uncertain(m::FunctionModel) =
    FunctionModel(_function(m), _all_uncertain(_args(m))::NamedTuple)
priors(m::FunctionModel) = priors(_args(m))
Base.show(io::IO, m::FunctionModel) =
    print(io, _kind(m), "(", join(propertynames(m), ", "), ")")
function Base.show(io::IO, mime::MIME"text/plain", m::FunctionModel)
    print(io, m, " with\n")
    show(io, mime, priors(m))
    for names in _given_again(m)
        print(
            io, "\n# ", join(("`$name`" for name in names), ", ", " and "),
            " have the same priors, and are estimated apart"
        )
    end
    return nothing
end
# The names of the parts with unknowns that are the same, where a reader could
# take them for one. Two numbers with the same prior are not listed.
function _given_again(m)
    uses = Pair{Any, Vector{String}}[]
    _find_uses!(uses, _args(m), "")
    return [names for (_, names) in uses if length(names) > 1]
end
function _find_uses!(uses, parts, outer)
    for (name, part) in pairs(parts)
        _has_unknown(part) && !_is_one_number(part) || continue
        path = "$outer$name"
        k = findfirst(use -> first(use) === part, uses)
        if k !== nothing
            push!(last(uses[k]), path)
            continue
        end
        push!(uses, part => [path])
        inner = part isa FunctionModel ? _args(part) : part
        inner isa NamedTuple && _find_uses!(uses, inner, "$path.")
    end
    return nothing
end

# --- The score ----------------------------------------------------------------

# A function that gives one distribution is scored as that distribution is, one
# that gives a distribution for each data point by those, and a named tuple of
# either by the data of the same name.
default_loglik(::Union{FunctionModel, _Call}) = _score_result
_score_result(law, data) = _default_loglik(law, data)
function _score_result(laws::AbstractArray, data)
    total = Distributions.logpdf(laws[1], data[1])
    for i in 2:length(laws)
        total += Distributions.logpdf(laws[i], data[i])
    end
    return total
end
_score_result(laws::NamedTuple{names}, data) where {names} =
    _sum_scores(values(laws), values(NamedTuple{names}(data)))
_sum_scores(::Tuple{}, ::Tuple{}) = false
_sum_scores(laws::Tuple, data::Tuple) =
    _score_result(first(laws), first(data)) +
    _sum_scores(Base.tail(laws), Base.tail(data))

# Where the function gives one distribution the data are records of it, checked
# and counted as for any other.
function _prepare_scored_data(c::_Call, data, ::typeof(_score_result))
    law = reconstruct_rows(c, _start_of(c))
    law isa Distributions.UnivariateDistribution || return data
    return _prepare_scored_data(law, data, _default_loglik)
end
_start_of(c::_Call) = _flatten([row.value for row in estimated_rows(c)])

function _impossible_record(laws::AbstractArray, data)
    for i in eachindex(laws, data)
        _no_density(Distributions.logpdf(laws[i], data[i])) || continue
        return "record $i, $(data[i]), has no density under $(laws[i])"
    end
    return "the data have no density under the model"
end
function _impossible_record(laws::NamedTuple, data)
    for (name, law) in pairs(laws)
        _no_density(_score_result(law, data[name])) || continue
        return "in `$name`, " * _impossible_record(law, data[name])
    end
    return "the data have no density under the model"
end

# --- One call before a fit ----------------------------------------------------

for verb in (:to_logdensity, :to_wren, :to_turing)
    @eval function $verb(m::FunctionModel, data; keywords...)
        call = _ready(m)
        laws = _checked_call(m, call)
        haskey(keywords, :loglik) || _check_against(laws, data, "")
        return $verb(call, data; keywords...)
    end
end
function _checked_call(m, call)
    return _attempt(call, m, _start_of(call), "the model")
end
# The innermost call that fails is the one to name.
function _attempt(call::_Call, m, x, name)
    names = keys(call.args.parts)
    args = map(names) do k
        part, at = call.args.parts[k], call.args.at[k]
        own = at === nothing ? x[1:0] : x[at]
        _attempt(part, _args(m)[k], own, k)
    end
    args = NamedTuple{names}(args)
    try
        return call.f(; _spread(args)...)
    catch err
        err isa InterruptException && rethrow()
        _throw_failed_call(call, m, args, name, err)
    end
end
_attempt(part, given, x, name) = first(
    _law_and_parts_of(part, isempty(x) ? nothing : eachindex(x), x)
)
@noinline function _throw_failed_call(call, m, args, name, err)
    lines = map(collect(pairs(args))) do (k, value)
        given = _args(m)[k]
        how = given isa FunctionModel ? "worked out" :
            _has_unknown(given) ? "unknown" : "given"
        "  $k ($how): $(_about(value))"
    end
    known = [
        k for k in keys(args)
            if _args(m)[k] isa Distributions.Distribution &&
            !_has_unknown(_args(m)[k])
    ]
    hint = isempty(known) || !(err isa MethodError) ? "" :
        "\n`$(first(known))` is a known distribution. If it is the prior of " *
        "a number, write `$(first(known)) ~ ...`."
    text = first(split(sprint(showerror, err), "\n"))
    throw(
        ArgumentError(
            "`$(_kind(call))` failed at the starting values, as `$name`, " *
                "with\n$(join(lines, "\n"))\n$text$hint"
        )
    )
end
_about(x::Real) = string(round(x; sigdigits = 3))
_about(x::AbstractArray) =
    "$(join(size(x), " × ")) $(eltype(x) <: Real ? "numbers" : "values")"
_about(x::Distributions.Distribution) = sprint(print, x)
_about(x::_Several) = join(map(_about, values(x.values)), ", ")
_about(x) = summary(x)

# Whether the data are what the laws of a model can score.
function _check_against(laws::AbstractArray, data, name)
    length(laws) == length(data) || throw(
        DimensionMismatch(
            "the model gives $(length(laws)) distributions$name, and there " *
                "are $(length(data)) data"
        )
    )
    eltype(data) <: Real && return nothing
    for (i, (law, record)) in enumerate(zip(laws, data))
        _check_record(law, record, i, name)
    end
    return nothing
end
_check_against(law, data, name) = nothing
_check_against(law::Distributions.Distribution, data, name) =
    _check_records(law, data, name)
function _check_against(laws::NamedTuple, data, name)
    data isa NamedTuple || throw(
        ArgumentError(
            "the model gives several sets of data, so the data are a named " *
                "tuple with $(join(("`$k`" for k in keys(laws)), ", "))"
        )
    )
    for k in keys(laws)
        haskey(data, k) || throw(
            ArgumentError(
                "the model gives `$k`, and the data have no `$k`. There is: " *
                    "$(join(propertynames(data), ", "))"
            )
        )
        _check_against(laws[k], data[k], " for `$k`")
    end
    return nothing
end
