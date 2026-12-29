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

# A record that is missing or text stops here, unless the object can score one.
_check_records(obj, data) = nothing
function _check_records(obj, data::AbstractVector)
    eltype(data) <: Real && return nothing
    for (i, record) in pairs(data)
        record isa Union{Missing, AbstractString} || continue
        applicable(Distributions.logpdf, obj, record) && continue
        throw(
            ArgumentError(
                "record $i of the data is $(repr(record)), which " *
                    "$(_kind(obj)) cannot score; leave it out or convert it " *
                    "to a number"
            )
        )
    end
    return nothing
end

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
    isempty(estimated_rows(obj)) || return nothing
    return _throw_nothing_estimated(fn, obj)
end

function _throw_nothing_estimated(fn::Symbol, obj)
    throw(
        ArgumentError(
            "`$fn` needs at least one estimated parameter, but " *
                "`$(_kind(obj))` estimates nothing: every row of " *
                "`parameter_rows(obj)` has `prior = nothing`. Give a " *
                "parameter a prior in the object's own `parameter_rows` (for " *
                "a composed tree, `uncertain(...)`), or call " *
                "`parameter_rows(obj)` to see which rows are fixed."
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
