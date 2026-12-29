# Default-prior assembly over the fit protocol: a brms-style default prior per
# parameter, and `with_priors` to fill a whole row set.

@doc "

Pick a default prior for one `parameter_rows` row, brms-style.

`default_prior(row)` is [`with_priors`](@ref)'s per-row default for
rows the caller does not override. `row` is a [`parameter_rows`](@ref)-shaped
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
- [`with_priors`](@ref): assembles a full row set from this default.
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

@doc "

A fittable wrapper that overrides some priors of an object.

`with_priors(obj; alpha = prior)` returns a `WithPriors`: it carries `obj`'s
[`parameter_rows`](@ref) with the overrides applied, and its
[`reconstruct_rows`](@ref) is `obj`'s own, so a fitted result is `obj`'s own
kind of object (a `Gamma` stays a `Gamma`). The wrapper is passed to every verb
in place of `obj`: [`to_logdensity`](@ref),
[`to_turing`](@ref), [`to_wren`](@ref),
[`from_inference`](@ref).

An override replaces the prior of the row with that `name`. A dotted name is
given as a pair, as in `with_priors(tree, Symbol(\"onset.alpha\") => prior)`,
and a `Dict` of them is given as `with_priors(tree, priors...)`. An override of
`nothing` holds the parameter at its value in `obj`, so it is no longer
estimated. A parameter with no override keeps the prior it has in `obj`, where
`ComposedDistributions.uncertain` would hold it fixed.

A prior can only go to a row `obj` already estimates, because `obj`'s
`reconstruct_rows` reads exactly the estimated rows: giving one to a row `obj`
holds fixed (for example the thinning probability `p` of a `thin` layer, whose
`prior` is `nothing`), or naming a row `obj` does not have, is an
`ArgumentError`. A fixed row is estimated by giving `obj` itself a prior for it,
for example with `uncertain` on a composed tree.

A joint prior is given as it is, `with_priors(obj, law)`, or with the name that
its parameters are under, `with_priors(tree, :onset => law)`. Any law with
[`parameter_names`](@ref) is one, such as a fitted result from
[`to_parameter_distribution`](@ref). It is the one prior of the parameters it
names, matched by name, so giving one of them another is an `ArgumentError`.
So is a fitted law whose parameters have other labels than those of `obj`; see
[`parameter_rows`](@ref).

A joint prior over every estimated parameter is the whole prior, so it takes the
place of [`extra_logprior`](@ref) too. One over some of them cannot name a
parameter that only `extra_logprior` scores, such as a member of a centred pool.

A bare row vector is its own object ([`parameter_rows`](@ref)`(rows) === rows`),
so `with_priors(rows; default)` returns a row vector of the same shape with
every row's `prior` filled instead: an override for that row's `name`, else the
row's own `prior` if set, else `default(row)` (support-derived,
[`default_prior`](@ref) unless another function is given; `default = nothing`
refuses to invent one).

# Arguments
- `obj`: the fittable object, or a bare row vector.
- `given`: `name => prior` pairs, for any name, and joint priors.

# Keyword Arguments
- `name = prior`: the same for a name with no dot.
- `default`: row vectors only; a function `row -> prior` for rows not
  overridden and not already carrying a `prior` (default:
  [`default_prior`](@ref)).

# Examples
```jldoctest
using InferenceAdapters, Distributions

template = with_priors(Gamma(2.0, 2.0); alpha = LogNormal(log(2.5), 0.3))
fitted = InferenceAdapters.reconstruct_rows(template, [3.0, 1.5])
(fitted isa Gamma, fitted.α, fitted.θ)

# output

(true, 3.0, 1.5)
```

# See also
- [`default_prior`](@ref): the support-derived per-row default.
- [`parameter_rows`](@ref): the row inventory read and replaced.
"
function with_priors(obj, given...; default = missing, priors...)
    joints = filter(_is_joint, given)
    overrides = filter(!_is_joint, given)
    all(prior -> prior isa Pair{Symbol}, overrides) || _throw_not_named()
    ismissing(default) || throw(
        ArgumentError(
            "with_priors: `default` applies to a bare row vector only"
        )
    )
    rows = collect(parameter_rows(obj))
    chosen = _overrides(obj, rows, overrides, priors)
    _check_joint(obj, rows, joints, chosen)
    for row in rows
        get(chosen, row.name, nothing) !== nothing && row.prior === nothing &&
            throw(
            ArgumentError(
                "with_priors: $(repr(row.name)) is fixed by $(_kind(obj)) " *
                    "(its `prior` is `nothing`), and `reconstruct_rows` does " *
                    "not read it, so a prior cannot be attached from outside"
            )
        )
    end
    overridden = map(rows) do row
        merge(row, (; prior = get(chosen, row.name, row.prior)))
    end
    held = [name for (name, prior) in chosen if prior === nothing]
    held_values = _hold(estimated_rows(obj), held)
    isempty(joints) && return WithPriors(obj, overridden, held_values, ())
    covered = _cover(overridden, joints)
    free = estimated_rows(WithPriors(obj, covered, held_values, ()))
    return WithPriors(obj, covered, held_values, _locate(free, joints))
end

function with_priors(
        rows::AbstractVector{<:NamedTuple}, overrides::Pair{Symbol}...;
        default = default_prior, priors...
    )
    _refuse_joint(overrides)
    chosen = _overrides(rows, rows, overrides, priors)
    return map(rows) do row
        prior = if haskey(chosen, row.name)
            chosen[row.name]
        elseif row.prior !== nothing
            row.prior
        elseif default !== nothing
            default(row)
        else
            throw(
                ArgumentError(
                    "no prior for $(row.name) and no default supplied"
                )
            )
        end
        return merge(row, (; prior = prior))
    end
end

# Priors in any other form, such as `"onset.alpha" => prior`.
function with_priors(
        rows::AbstractVector{<:NamedTuple}, given...; keywords...
    )
    _refuse_joint(given)
    return _throw_not_named()
end
_refuse_joint(given) = any(_is_joint, given) && throw(
    ArgumentError(
        "with_priors: a joint prior needs an object, as bare rows have no " *
            "place for it"
    )
)
@noinline _throw_not_named() = throw(
    ArgumentError(
        "with_priors takes each prior by the name of its parameter, as in " *
            "`with_priors(obj; alpha = prior)`, or " *
            "`with_priors(obj, Symbol(\"onset.alpha\") => prior)` for a name " *
            "with a dot"
    )
)

# The prior chosen for each name, from the pairs and the keywords.
function _overrides(obj, rows, pairs, keywords)
    names = [row.name for row in rows]
    haskey(keywords, :priors) && !(:priors in names) && throw(
        ArgumentError(
            "with_priors takes no `priors` keyword. Give each prior by the " *
                "name of its parameter, as in `with_priors(obj; alpha = " *
                "prior)`, or a `Dict` of them as `with_priors(obj, priors...)`"
        )
    )
    chosen = Dict{Symbol, Any}()
    for (name, prior) in Iterators.flatten((pairs, keywords))
        name in names || throw(
            ArgumentError(
                "with_priors: $(repr(name)) is not a parameter of " *
                    "$(_kind(obj)); its parameters are $names"
            )
        )
        haskey(chosen, name) && throw(
            ArgumentError("with_priors: $(repr(name)) is given twice")
        )
        _check_prior(name, prior)
        chosen[name] = prior
    end
    return chosen
end

@doc "

The fittable object [`with_priors`](@ref) returns.

`parameter_rows(w)` is `obj`'s rows with the prior overrides applied. The rows
`obj` estimates are estimated, apart from those with an override of `nothing`,
which keep their value in `obj`. `reconstruct_rows(w, x)` is
`reconstruct_rows(obj, x)` with those values added to `x`. The object-dependent
hooks ([`extra_logprior`](@ref), [`extra_prior_state`](@ref), the data
preparation and the concrete-field guard) forward to `obj`.

# Fields
- `obj`: the wrapped object.
- `rows`: its rows with the overrides applied.
- `held`: the values that are held, or `nothing` where there are none.
- `joint`: the joint priors, each with where its parameters are.
"
struct WithPriors{O, R <: AbstractVector{<:NamedTuple}, H, J <: Tuple}
    obj::O
    rows::R
    held::H
    joint::J
end

# The parameters of an object that are held at a value. `values` is a whole flat
# vector of the object, and `free` is where the values left to estimate go.
struct _HeldValues{T}
    names::Vector{Symbol}
    values::Vector{T}
    free::Vector{Int}
end

function _hold(rows, names)
    any(row -> row.name in names, rows) || return nothing
    is_free = _flatten(
        [fill(!(row.name in names), _row_length(row)) for row in rows]
    )
    values = float(_flatten([row.value for row in rows]))
    return _HeldValues(names, values, findall(is_free))
end

# The flat vector of the wrapped object.
_with_held(::Nothing, x) = x
function _with_held(held::_HeldValues, x)
    (; values, free) = held
    length(x) == length(free) || throw(
        DimensionMismatch(
            "flat vector has length $(length(x)) but $(length(free)) " *
                "parameter value(s) are estimated"
        )
    )
    # Choosing between `values` and `x` for each entry is more than Enzyme can
    # follow, so the estimated ones are written over a copy.
    full = Vector{promote_type(eltype(values), eltype(x))}(values)
    for (i, value) in zip(free, x)
        full[i] = value
    end
    return full
end
_is_held(::Nothing, name) = false
_is_held(held::_HeldValues, name) = name in held.names

_kind(w::WithPriors) = _kind(w.obj)

parameter_rows(w::WithPriors) = w.rows
# `obj` decides which rows are estimated: a centred pooled row is, although it
# has no prior of its own.
function estimated_rows(w::WithPriors)
    names = Set(row.name for row in estimated_rows(w.obj))
    return filter(w.rows) do row
        row.name in names && !_is_held(w.held, row.name)
    end
end
function reconstruct_rows(w::WithPriors, x::AbstractVector)
    return reconstruct_rows(w.obj, _with_held(w.held, x))
end
extra_prior_state(w::WithPriors) = extra_prior_state(w.obj)
default_loglik(w::WithPriors) = default_loglik(w.obj)
model_priors(w::WithPriors) = model_priors(w.obj)
function extra_logprior(w::WithPriors, reconstructed, x, state)
    return _joint_logprior(w.joint, x) +
        _own_extra(w.joint, w, reconstructed, x, state)
end
_own_extra(::Tuple{_JointPrior{true}}, w, reconstructed, x, state) = false
_own_extra(joint, w, reconstructed, x, state) =
    extra_logprior(w.obj, reconstructed, _with_held(w.held, x), state)
# The object may need every parameter, so the ones that are held go in too.
function reported_parameters(w::WithPriors, draws)
    w.held === nothing && return reported_parameters(w.obj, draws)
    rows = estimated_rows(w.obj)
    n = length(first(draws))
    all_draws = map(rows, _row_slots(rows)) do row, slot
        haskey(draws, row.name) && return draws[row.name]
        value = row.value isa AbstractArray ?
            _read_slot(w.held.values, slot, _row_size(row)) :
            w.held.values[only(slot)]
        return fill(value, n)
    end
    names = Tuple(row.name for row in rows)
    reported = reported_parameters(w.obj, NamedTuple{names}(Tuple(all_draws)))
    return Base.structdiff(
        reported, NamedTuple{Tuple(w.held.names)}(w.held.names)
    )
end
_jointly_covered(w::WithPriors) = Symbol[
    _jointly_covered(w.obj);
    reduce(vcat, [joint.names for joint in w.joint]; init = Symbol[])
]
_check_records(w::WithPriors, data::AbstractVector) =
    _check_records(w.obj, data)
function _prepare_default_loglik_data(w::WithPriors, data)
    return _prepare_default_loglik_data(w.obj, data)
end
function _concrete_field_candidates(::Type{<:WithPriors{O}}, rows) where {O}
    return _concrete_field_candidates(O, rows)
end
