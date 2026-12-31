# Entry checks shared by the verbs. Each verb accepts `kwargs...` and hands
# the extras to `_check_keywords`, so an unknown or misspelt keyword raises an
# `ArgumentError` naming the keyword and the valid set, rather than the
# `MethodError` Julia raises for a keyword no method takes. `_require_estimated`
# refuses an object that estimates nothing, since every verb here fits,
# samples or reads back the estimated parameters.

# The kind of an object for a message, without its type parameters.
_kind(obj) = nameof(typeof(obj))

function _check_prior(name, prior::AbstractArray)
    for law in prior
        law isa Distributions.UnivariateDistribution || throw(
            ArgumentError(
                "the prior of $(repr(name)) is an array, so each entry has " *
                    "to be the distribution of a number; got $law"
            )
        )
    end
    return nothing
end
function _check_prior(name, prior)
    prior isa Union{Nothing, Distributions.Distribution} || throw(
        ArgumentError(
            "the prior of $(repr(name)) has to be a distribution, such as " *
                "`LogNormal(0, 1)`, or `nothing` to hold the parameter at " *
                "its value; got $(prior)"
        )
    )
    return nothing
end

# Without a `loglik` the data are records that the law scores one by one. What
# it cannot score stops here, where the problem is built, and not in a sampler.
function _check_records(obj, data, name = "")
    data isa Real && return _check_record(obj, data, 1, name)
    data isa Union{NamedTuple, Distributions.Distribution} ||
        !applicable(iterate, data) || return nothing
    _has_own_method(_default_loglik, obj, data) && return nothing
    throw(
        ArgumentError(
            "$(_kind(obj)) scores records one by one, and the data$name " *
                "are a $(_kind(data)). $_LOGLIK_HINT"
        )
    )
end
const _LOGLIK_HINT = "Give the score of the whole data with " *
    "`loglik = (law, data) -> ...`"
function _check_records(obj, data::AbstractVector, name = "")
    eltype(data) <: Integer && return nothing
    foreach(((i, record),) -> _check_record(obj, record, i, name), pairs(data))
    return nothing
end
function _check_record(obj, record, i, name)
    unusable = record isa Union{Missing, AbstractString}
    law = obj isa Distributions.UnivariateDistribution
    if _holds_nan(record)
        # A type of your own can have a use for one, so its density decides.
        applicable(Distributions.logpdf, obj, record) &&
            !_no_density(_density_at_start(obj, record)) && return nothing
        hint = "Leave it out"
    elseif unusable || law && !(record isa Real)
        applicable(Distributions.logpdf, obj, record) && return nothing
        hint = unusable ? "Leave it out or convert it to a number" :
            _LOGLIK_HINT
    else
        return nothing
    end
    throw(
        ArgumentError(
            "record $i of the data$name is $(repr(record)), which " *
                "$(_kind(obj)) cannot score. $hint"
        )
    )
end
function _density_at_start(obj, record)
    start = _flatten([row.value for row in estimated_rows(obj)])
    law = isempty(start) ? obj : reconstruct_rows(obj, start)
    return Distributions.logpdf(law, record)
end
_holds_nan(x) = false
_holds_nan(x::Real) = isnan(x)
_holds_nan(x::Union{NamedTuple, Tuple, AbstractArray}) = any(_holds_nan, x)

function _check_keywords(fn::Symbol, kwargs, valid::Tuple{Vararg{Symbol}})
    for key in keys(kwargs)
        key in valid && continue
        throw(
            ArgumentError(
                "`$fn` got an unknown keyword `$key`; " * (
                    isempty(valid) ? "it takes none here" :
                        "the valid keywords are " *
                        join(["`$k`" for k in valid], ", ")
                )
            )
        )
    end
    return nothing
end

function _require_estimated(fn::Symbol, obj)
    isempty(estimated_rows(_ready(obj))) || return nothing
    return _throw_nothing_estimated(fn, obj)
end

function _throw_nothing_estimated(fn::Symbol, given)
    obj = _unwrapped(given)
    name = obj isa Distributions.UnivariateDistribution ? "$obj" : "obj"
    throw(
        ArgumentError(
            "`$fn` has nothing to fit, as every parameter of " *
                "`$(_kind(obj))` is known. Give a prior to each unknown " *
                "one, as in `uncertain($name, :name => prior)`, or a default " *
                "prior to all of them with `uncertain($name)`"
        )
    )
end

# The model-building verbs return a model and nothing else. A positional
# sampler or draw count lands here, and the message says where sampling
# lives.
function _model_only(fn::Symbol, sampler::AbstractString)
    throw(
        ArgumentError(
            "`$fn(obj, data; ...)` returns the model only and takes no " *
                "further positional arguments; sample the model with the " *
                "package's own tools, for example $sampler."
        )
    )
end
