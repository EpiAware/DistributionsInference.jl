# The prior of a parameter that nobody chose one for.

@doc "

Pick a default prior for one `parameter_rows` row, brms-style.

`default_prior(row)` is what [`uncertain`](@ref) gives a parameter when it is
not told which ones are unknown. `row` is a [`parameter_rows`](@ref)-shaped
`NamedTuple` `(; name, value, prior, support)`, and the prior follows its
`support`, the range the parameter can take:

- `(0, 1)`, a probability -> `Uniform(0, 1)`.
- the whole line, a location -> `Normal(value, scale)`.
- any other range, such as the `(0, Inf)` of a scale or a shape ->
  `truncated(Normal(value, scale), lower, upper)`.

A row whose `support` is `nothing` has no known range, which is an
`ArgumentError`.

The spread `scale` is `max(abs(value), 1)`, a weakly-informative width that
scales with the parameter's magnitude.
A row that holds an array gets this prior for each element.

# Arguments
- `row`: a [`parameter_rows`](@ref) row `(; name, value, prior, support)`.

# Examples
```jldoctest
using InferenceAdapters, Distributions

row = (name = Symbol(\"onset.shape\"), value = 2.0, prior = nothing,
    support = (0.0, Inf))
InferenceAdapters.default_prior(row) ==
    truncated(Normal(2.0, 2.0); lower = 0)

# output

true
```

# See also
- [`uncertain`](@ref): with no names, gives this to every parameter.
"
function default_prior(row)
    if row.value isa AbstractArray
        return Distributions.product_distribution(
            map(v -> default_prior(merge(row, (; value = v))), row.value)
        )
    end
    isnothing(row.support) && _throw_no_range(row.name)
    lower, upper = row.support
    lower == 0 && upper == 1 && return Distributions.Uniform(0, 1)
    value = float(row.value)
    # A weakly informative spread that follows the size of the parameter.
    prior = Distributions.Normal(value, max(abs(value), one(value)))
    isfinite(lower) || isfinite(upper) || return prior
    return Distributions.truncated(
        prior; lower = isfinite(lower) ? lower : nothing,
        upper = isfinite(upper) ? upper : nothing
    )
end

@noinline function _throw_no_range(name)
    throw(
        ArgumentError(
            "the range of parameter `$name` is not known. Give its " *
                "distribution type a " *
                "`InferenceAdapters.param_supports` method, such as " *
                "`param_supports(::MyDelay) = ((0.0, Inf), (-Inf, Inf))`, or " *
                "its own `parameter_rows` and `reconstruct_rows` methods"
        )
    )
end
