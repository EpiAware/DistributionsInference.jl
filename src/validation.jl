# Entry checks shared by the verbs. Each verb accepts `kwargs...` and hands
# the extras to `_check_keywords`, so an unknown or misspelt keyword raises an
# `ArgumentError` naming the keyword and the valid set, rather than the
# `MethodError` Julia raises for a keyword no method takes. `_require_estimated`
# refuses an object that estimates nothing, since every verb here fits,
# samples or reads back the estimated parameters.

function _check_keywords(fn::Symbol, kwargs, valid::Tuple{Vararg{Symbol}})
    for key in keys(kwargs)
        key in valid && continue
        throw(
            ArgumentError(
                "`$fn` got an unknown keyword `$key`; the valid keywords are " *
                    join(["`$k`" for k in valid], ", ")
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
            "`$fn` needs at least one estimated parameter, but `$(typeof(obj))` " *
                "estimates nothing: every row of `parameter_rows(obj)` has " *
                "`prior = nothing`. Give a parameter a prior (for example " *
                "`with_priors(obj; ...)`, or `uncertain(...)` on a composed " *
                "tree), or call `parameter_rows(obj)` to see which rows are " *
                "fixed."
        )
    )
end

# The model-building verbs return a model and nothing else. A positional
# sampler or draw count (the old sampling form) lands here, and the message
# says where sampling lives now.
function _model_only(fn::Symbol, sampler::AbstractString)
    throw(
        ArgumentError(
            "`$fn(obj, data; ...)` returns the model only and takes no " *
                "further positional arguments; sample the model with the " *
                "package's own tools, for example $sampler."
        )
    )
end
