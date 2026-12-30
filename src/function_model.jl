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
    haskey(_args(m), name) || _throw_no_argument(m, name)
    return _args(m)[name]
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
    names = [first.(unknown)..., keys(known)...]
    allunique(names) || throw(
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
    return c.f(; args...), parts
end
_law_and_parts_of(c::_Call, ::Nothing, x) = _law_and_parts(c, x)
extra_prior_state(c::_Call) = extra_prior_state(c.args)
extra_logprior(c::_Call, parts, x, state) =
    extra_logprior(c.args, parts, x, state)
Base.show(io::IO, c::_Call) = print(io, _kind(c), "(...)")

_with_numbers(c::_Call, x) = FunctionModel(c.f, _with_numbers(c.args, x))
_with_numbers(m::_Model, x) =
    map((part, at) -> _with_numbers_of(part, at, x), m.parts, m.at)
_with_numbers_of(part, at, x) = first(_law_and_parts_of(part, at, x))
_with_numbers_of(part::Union{_Call, _Model}, at, x) =
    _with_numbers(part, at === nothing ? x : x[at])
_drawn(rng, c::_Call) = FunctionModel(c.f, _drawn(rng, c.args))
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
    FunctionModel(_function(m), _set(_args(m), changes)::NamedTuple)
_all_uncertain(m::FunctionModel) =
    FunctionModel(_function(m), _all_uncertain(_args(m))::NamedTuple)
priors(m::FunctionModel) = priors(_args(m))
Base.show(io::IO, m::FunctionModel) =
    print(io, _kind(m), "(", join(propertynames(m), ", "), ")")
function Base.show(io::IO, mime::MIME"text/plain", m::FunctionModel)
    print(io, m, " with\n")
    return show(io, mime, priors(m))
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
        Distributions.logpdf(laws[i], data[i]) == -Inf || continue
        return "record $i, $(data[i]), has no density under $(laws[i])"
    end
    return "the data have no density under the model"
end
function _impossible_record(laws::NamedTuple, data)
    for (name, law) in pairs(laws)
        _score_result(law, data[name]) == -Inf || continue
        return "in `$name`, " * _impossible_record(law, data[name])
    end
    return "the data have no density under the model"
end

# --- One call before a fit ----------------------------------------------------

for verb in (:to_logdensity, :to_wren, :to_turing)
    @eval function $verb(m::FunctionModel, data; keywords...)
        call = _ready(m)
        laws = _checked_call(m, call)
        haskey(keywords, :loglik) || _check_lengths(laws, data, "")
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
        return call.f(; args...)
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
_about(x) = summary(x)

function _check_lengths(laws::AbstractArray, data, name)
    length(laws) == length(data) && return nothing
    throw(
        DimensionMismatch(
            "the model gives $(length(laws)) distributions$name, and there " *
                "are $(length(data)) data"
        )
    )
end
_check_lengths(laws, data, name) = nothing
function _check_lengths(laws::NamedTuple, data, name)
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
        _check_lengths(laws[k], data[k], " for `$k`")
    end
    return nothing
end
