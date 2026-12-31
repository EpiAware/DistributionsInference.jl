# Giving an object its priors and known values by the names a user writes.

@doc "

The parameters of an object as a user names them, each with its prior or value.

`named_rows(obj)` returns rows as [`parameter_rows`](@ref) does, but a number in
`prior` says that the parameter is known.
For an array, `prior` can be an array too, with a law or a number for each
value.
A row can have a field `default`, `true` where nobody chose its prior, and a
field `together`, `true` where its values have one prior between them, such as
probabilities that add to one.
A field `usual` is the prior that a value gets where [`uncertain`](@ref) is
given no names, instead of its [`default_prior`](@ref).
A field `fixed`, `true`, says that [`uncertain`](@ref) cannot change it.
`missing` in `prior` is something that is not given yet, which a fit refuses.
The default is the [`parameter_rows`](@ref) of `obj`, with what it does not
estimate as fixed.
Add a method where a fit works on other rows than the ones a user names, or
where some numbers are known.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: named_rows, uncertain

delay = uncertain(Gamma, :alpha => LogNormal(0.7, 0.2); theta = 1.0)
[row.name => row.prior for row in named_rows(delay)]

# output

2-element Vector{Pair{Symbol}}:
 :alpha => LogNormal(0.7, 0.2)
 :theta => 1.0
```

# See also
- [`with_named_rows`](@ref): the other way.
"
function named_rows(obj)
    inner = _inner(obj)
    inner === nothing || return _named_rows_of_part(inner; keep_own = true)
    free = Set(row.name for row in estimated_rows(obj))
    # The numbers of a plain distribution are known until they get a prior.
    known = _is_plain(obj)
    from_model = _names_from_model(obj)
    return map(collect(parameter_rows(obj))) do row
        row.name in free ||
            return (; row..., prior = row.value, fixed = true)
        known && return merge(row, (; prior = row.value))
        # One that is part of the model is a default unless the row says that
        # the user chose it. For any other it is not known who did.
        default = row.prior === nothing || row.name in from_model
        return (; default, row...)
    end
end

# The names of what an object still has to be given.
_not_given(obj) = _has_own_method(named_rows, obj) ?
    ["`$(row.name)`" for row in named_rows(obj) if row.prior === missing] :
    String[]

# Whether the numbers of an object are known unless they are given a prior,
# whatever prior its rows have.
_is_plain(obj) = _is_family(obj) && !_has_own_rows(obj)
# One with rows of its own may have no `params`.
_is_plain(d::Distributions.UnivariateDistribution) =
    !_has_own_rows(d) && _is_family(d)
# Whether the type says itself what is unknown, by a method of `parameter_rows`.
# The laws that the extensions have rows for do not.
_has_own_rows(obj) = _says_its_rows(obj)

# Whether there is a method of `parameter_rows` for its type at all.
_says_its_rows(obj) = !(
    only(_method_types(parameter_rows, obj)) in
        (Any, Distributions.UnivariateDistribution)
)

@doc "

An object with other priors and known values.

`with_named_rows(obj, rows)` takes the [`named_rows`](@ref) of `obj` with their
new `prior`s, and returns an object that has them.
Without a method `obj` is wrapped, and its [`reconstruct_rows`](@ref) then gets
every value, the known ones as well.
Add a method where the object has to be built again.

# Arguments
- `obj`: the fittable object.
- `rows`: its named rows, with a law or a number in each `prior`.

# Examples
```jldoctest
using InferenceAdapters, Distributions, ComposedDistributions
using InferenceAdapters: named_rows, priors, with_named_rows

tree = compose((admission = Gamma(2.0, 1.0),))
rows = named_rows(tree)
rows[1] = merge(rows[1], (; prior = LogNormal(0.7, 0.2)))
priors(with_named_rows(tree, rows))

# output

admission.alpha ~ LogNormal(0.7, 0.2)
admission.theta = 1.0
```

# See also
- [`named_rows`](@ref): the rows.
"
with_named_rows(obj, rows) = throw(
    ArgumentError("$(_kind(obj)) has no method of `with_named_rows`")
)

# A number that can have a prior, such as the seeds of an outbreak.
struct _Number
    value::Float64
end

# --- The wrapper --------------------------------------------------------------

# Any other object with the priors and known values that `uncertain` gave it,
# and what a fit makes of a distribution with unknown parameters.
#
# - `obj`: the object.
# - `given`: its named rows and the setting of each value, for `priors`.
# - `free`: the rows that a fit estimates.
# - `held`: the values that are known, or `nothing` where there are none.
# - `joint`: the joint priors, each with where its parameters are.
struct UncertainModel{O, G, F, H, J <: Tuple}
    obj::O
    given::G
    free::F
    held::H
    joint::J
end

# The parameters of an object that are held at a value. `values` is a whole flat
# vector of the object, and `free` is where the values left to estimate go.
# `Own` says whether the numbers of a wrapper itself are among them.
struct _HeldValues{Own, T}
    values::Vector{T}
    free::Vector{Int}
    _HeldValues{Own}(values::Vector{T}, free) where {Own, T} =
        new{Own, T}(values, free)
end
_mark_own(::_HeldValues{false}, x) = x
_mark_own(::_HeldValues{true}, x) = _WithOwn(x)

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
    return _mark_own(held, full)
end

# Rows that a problem keeps for reading results and printing, and not for its
# density. Mooncake goes through all that a problem holds at each gradient, and
# its extension says that there is nothing to do here.
struct _Aside{T}
    rows::T
end
_rows_of(rows) = rows
_rows_of(aside::_Aside) = aside.rows
_scored(obj) = obj
_scored(u::UncertainModel) =
    UncertainModel(
    u.obj, _Aside(_rows_of(u.given)), _Aside(_rows_of(u.free)), u.held, u.joint
)

parameter_rows(u::UncertainModel) = _rows_of(u.free)
estimated_rows(u::UncertainModel) = _rows_of(u.free)
reconstruct_rows(u::UncertainModel, x::AbstractVector) =
    reconstruct_rows(u.obj, _with_held(u.held, x))
extra_prior_state(u::UncertainModel) = extra_prior_state(u.obj)
default_loglik(u::UncertainModel) = default_loglik(u.obj)
model_priors(u::UncertainModel) =
    intersect(model_priors(u.obj), [row.name for row in estimated_rows(u)])
extra_logprior(u::UncertainModel, law, x, state) =
    _joint_logprior(u.joint, x) + _own_extra(u.joint, u, law, x, state)
_kind(u::UncertainModel) = _kind(u.obj)
_check_records(u::UncertainModel, data) = _check_records(u.obj, data)
_check_records(u::UncertainModel, data::AbstractVector) =
    _check_records(u.obj, data)
_prepare_default_loglik_data(u::UncertainModel, data) =
    _prepare_default_loglik_data(u.obj, data)
# A joint prior over all that is unknown is the whole prior.
_own_extra(::Tuple{_JointPrior{true}}, u, law, x, state) = false
_own_extra(joint, u, law, x, state) =
    extra_logprior(u.obj, law, _with_held(u.held, x), state)
# The object may need every parameter, so the known ones go in too.
function reported_parameters(u::UncertainModel, draws)
    _has_own_method(reported_parameters, u.obj, draws) || return draws
    u.held === nothing && return reported_parameters(u.obj, draws)
    free = [draws[row.name] for row in estimated_rows(u)]
    whole = map(eachindex(first(free))) do i
        _with_held(u.held, _flatten([draw[i] for draw in free]))
    end
    rows = estimated_rows(u.obj)
    all_draws = map(rows, _row_slots(rows)) do row, slot
        row.value isa AbstractArray || return [x[only(slot)] for x in whole]
        return [_read_slot(x, slot, _row_size(row)) for x in whole]
    end
    names = Tuple(row.name for row in rows)
    reported = reported_parameters(u.obj, NamedTuple{names}(Tuple(all_draws)))
    known = Tuple(setdiff(names, [row.name for row in estimated_rows(u)]))
    return Base.structdiff(reported, NamedTuple{known}(known))
end
_concrete_field_candidates(::Type{<:UncertainModel{O}}, rows) where {O} =
    _concrete_field_candidates(O, rows)

# --- What is given ------------------------------------------------------------

# The named rows with the setting of each value, one by one: a number is known,
# a distribution is a prior, `nothing` is scored by the model, and `_Shared` has
# its prior with others, in `shared`.
struct _Given
    rows::Vector{Any}
    settings::Vector{Vector{Any}}
    defaults::Vector{Vector{Bool}}
    shared::Vector{Any}
end
struct _Shared end
# What a row says of each of its values, as an array or as one for all.
_each_setting(x, row) = _is_together_row(row) ? Any[x] :
    x isa AbstractArray ? collect(Any, vec(x)) :
    Any[x for _ in 1:_row_length(row)]
function _given(obj)
    rows = named_rows(obj)
    return _Given(
        collect(Any, rows), [_each_setting(row.prior, row) for row in rows],
        [_each_setting(get(row, :default, false), row) for row in rows], []
    )
end
function _given(u::UncertainModel)
    (; rows, settings, defaults, shared) = _rows_of(u.given)
    return _Given(rows, map(copy, settings), map(copy, defaults), copy(shared))
end
named_rows(u::UncertainModel) = _with_settings(_rows_of(u.given))
# The rows of a part. Its container takes what the part estimates and no more.
function _named_rows_of_part(part; keep_own = false)
    taken = Set(row.name for row in estimated_rows(part))
    # One that is `Uncertain` takes no more than its own unknowns.
    keep_own = keep_own && !(part isa Uncertain)
    return map(collect(named_rows(part))) do row
        if _is_own_row(row)
            keep_own && return row
            row = merge(row, (; own = false))
        end
        _is_known(row.prior) && !(row.name in taken) ?
            (; row..., fixed = true) : row
    end
end
_is_fixed_row(row) = get(row, :fixed, false)
# A number of a wrapper itself, which `_own_rows` lists.
_is_own_row(row) = get(row, :own, false)
# Whether something other than its own value is given for one of those.
function _sets_own(given::_Given)
    return any(zip(given.rows, given.settings)) do (row, settings)
        _is_own_row(row) && !_is_fixed_row(row) &&
            !isequal(settings, [row.value])
    end
end
_is_left_out(row, with_own) =
    _is_fixed_row(row) || _is_own_row(row) && !with_own
_is_together_row(row) = get(row, :together, false)
named_rows(d::Uncertain) = _has_only_laws(d) ?
    _with_specs(named_rows(_base(d)), d.specs, (; default = true)) :
    named_rows(_taken_over(d))
_unwrapped(obj) = obj
_unwrapped(d::Uncertain) = _has_only_laws(d) ? _base(d) : _taken_over(d)
_unwrapped(u::UncertainModel) = u.obj

_flat_simplex(row) = row.value isa AbstractVector ?
    Distributions.Dirichlet(ones(length(row.value))) : _throw_no_flat(row)
# Whether the columns of a matrix add up to one, or its rows, is not known.
@noinline _throw_no_flat(row) = throw(
    ArgumentError(
        "`$(row.name)` is $(join(size(row.value), " × ")) numbers with one " *
            "prior, and has no default. Give it one of that size" *
            _such_a_law(size(row.value))
    )
)
_such_a_law((n,)::Tuple{Int}) = ", such as `Dirichlet(ones($n))`"
_such_a_law((n, m)::Tuple{Int, Int}) = ", such as " *
    "`$(_copies_text("Dirichlet(ones($n))", m))` where each column adds up " *
    "to one"
_such_a_law(shape) = ""
_is_known(setting) = setting isa Union{Real, AbstractArray{<:Real}}

function _set_value!(given, (r, i), setting; default = false)
    given.settings[r][i] = setting
    given.defaults[r][i] = default
    return given
end

function _with_settings(given)
    return map(given.rows, given.settings, given.defaults) do row, all_of, own
        (row.value isa Real || _is_together_row(row)) &&
            return (; row..., prior = all_of[1], default = own[1])
        shaped(x) = reshape(map(identity, x), size(row.value))
        one_law = allequal(all_of) && !(first(all_of) isa Real)
        prior = one_law ? first(all_of) : shaped(all_of)
        default = allequal(own) ? first(own) : shaped(own)
        return (; row..., prior, default)
    end
end

# To the object, which may build itself again, or to the wrapper around it.
function _finish(obj, given::_Given)
    if !_has_own_method(with_named_rows, obj, given.rows)
        law = _uncertain_law(obj, given)
        return law === nothing ? _wrap(obj, given) : law
    end
    isempty(given.shared) &&
        return with_named_rows(obj, _with_settings(given))
    # The wrapper has the joint priors, and inside it the object has to
    # estimate what they are over.
    now = Dict(
        row.name => _each_setting(row.prior, row) for row in named_rows(obj)
    )
    open = map(given.rows, given.settings) do row, settings
        return Any[
            !(s isa _Shared) ? s : _is_known(old) ?
                SupportFlat(row.support...) : old
                for (s, old) in zip(settings, now[row.name])
        ]
    end
    inside = with_named_rows(
        obj, _with_settings(_Given(given.rows, open, given.defaults, []))
    )
    rows = collect(Any, estimated_rows(inside))
    names = [row.name for row in rows]
    shared = map(given.shared) do group
        at = map(group.at) do (r, i)
            name = given.rows[r].name
            here = findfirst(==(name), names)
            here === nothing && throw(
                ArgumentError(
                    "`$name` cannot be part of a joint prior, as " *
                        "$(_kind(obj)) estimates other numbers in its place"
                )
            )
            # The row has only the values that are unknown.
            (here, count(!_is_known, given.settings[r][1:i]))
        end
        merge(group, (; at))
    end
    settings = [_each_setting(row.prior, row) for row in rows]
    for group in shared, (r, i) in group.at
        settings[r][i] = _Shared()
    end
    u = _wrap(inside, _Given(rows, settings, [], shared))
    return UncertainModel(inside, given, u.free, u.held, u.joint)
end

# A distribution prints as it is written, and its problem does too.
function Base.show(io::IO, u::UncertainModel)
    given = _rows_of(u.given)
    law = _uncertain_law(u.obj, given)
    law === nothing || return print(io, law)
    isempty(given.shared) && return print(io, u.obj)
    # Without its joint prior it would look like one that is known.
    print(io, "uncertain(", u.obj)
    for (; written, law) in given.shared
        names = join(map(_as_written, written), ", ")
        print(io, ", [", names, "] => ", _law_text(law))
    end
    return print(io, ")")
end

# A distribution with its new values, and with the priors of the unknown ones.
# It is `nothing` where a distribution cannot say all that is given: a joint
# prior, a prior for an array, or known values in a type that has priors of its
# own for them.
function _uncertain_law(d, given::_Given)
    d isa Union{Distributions.UnivariateDistribution, _Number} ||
        _is_plain(d) || return nothing
    isempty(given.shared) || return nothing
    with_own = _sets_own(given)
    taken = filter(eachindex(given.rows)) do r
        !_is_left_out(given.rows[r], with_own)
    end
    rows = given.rows[taken]
    all(row -> row.value isa Real, rows) || return nothing
    settings = map(only, given.settings[taken])
    any(isnothing, settings) && return nothing
    changes = any(zip(rows, settings)) do (row, s)
        s isa Real && s != row.value
    end
    template = changes ? _with_all(d, rows, settings, with_own) : d
    template === nothing && return nothing
    all(row -> _is_known(row.prior), named_rows(template)) || return nothing
    defaults = map(only, given.defaults[taken])
    specs = [
        row.name => default ? DefaultPrior(s) : s
            for (row, s, default) in zip(rows, settings, defaults)
            if !(s isa Real)
    ]
    isempty(specs) && return template
    return Uncertain(_as_template(template), NamedTuple(specs))
end

# The distribution with its new known values, each number in its place.
function _with_all(d, rows, settings, with_own)
    values = [
        s isa Real ? float(s) : float(row.value)
            for (row, s) in zip(rows, settings)
    ]
    n_own = with_own ? count(_is_own_row, rows) : 0
    length(values) == _flat_length(d) + n_own || return nothing
    return reconstruct_rows(d, with_own ? _WithOwn(values) : values)
end

_as_template(d) = d
_as_template(n::_Number) = n.value

# What a verb fits. Everything known is held at its value, wherever it is.
_ready(obj) = _is_plain(obj) ? _with_known_held(obj) : obj
_ready(u::UncertainModel) = u
_ready(rows::AbstractVector{<:NamedTuple}) = rows
_ready(d::Uncertain) =
    _has_only_laws(d) ? _wrap(_base(d), _given(d)) : _taken_over(d)
function _ready(d::Distributions.UnivariateDistribution)
    (_has_own_rows(d) || _has_own_method(with_named_rows, d, [])) && return d
    # A wrapper of an uncertain law puts every value in place once this way.
    lifted = _lifted(d)
    return lifted isa Uncertain ? _ready(lifted) : _with_known_held(d)
end
function _with_known_held(obj)
    given = _given(obj)
    settings = Iterators.flatten(
        s for (row, s) in zip(given.rows, given.settings)
            if !_is_left_out(row, false)
    )
    any(_is_known, settings) || return obj
    return _wrap(obj, given)
end
# --- The function -------------------------------------------------------------

@doc "

An object with some of its parameters unknown, each with a prior, or known.

`uncertain(obj, name => setting, ...)` returns a copy of `obj` with the settings
given: a distribution is the prior of an unknown, and a number is a known value.
Everything else stays as it is.
[`@uncertain`](@ref) writes the same call with `~` and `=`, and
[`priors`](@ref) lists the result.

- `obj` can be a distribution, a tree, a formula, a named tuple of parts, or a
  type of your own with [`parameter_rows`](@ref).
  The numbers of a plain distribution are known until they are given a prior.
- It can be a family too, as in `uncertain(Gamma, :alpha => law; theta = 1.0)`,
  which needs a setting for each parameter, by name or in order.
- With nothing named, every number gets the default prior for its range.
- A joint prior is given to several names, `[:mu, :sigma] => law`.
  A law from [`to_parameter_distribution`](@ref) knows its names and is given as
  it is, or with the part that they are in, `:onset => law`.
  Over every unknown it is the whole prior, and takes the place of
  [`extra_logprior`](@ref) too.

A name is a `Symbol`, or a tuple for a path: `(:place, :σ)`, and
`(:age, \"Old\")` for one level of a term, or
[`Level`](@ref)`(:age, :old)` for a level that is a `Symbol`.
The name of a term reaches all its levels, and the more specific name wins,
whatever the order.
Two names that set one value, neither more specific, are an error.

# Arguments
- `obj`: the object, or a family of distributions.
- `given`: pairs of a name and its setting, joint priors, or for a family also
  numbers and priors in order.

# Keyword Arguments
- `name = value`: a known number, for a plain name.
  A named tuple is a group, as in `place = (; σ = 0.3)`.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: priors, uncertain

delay = uncertain(LogNormal, :mu => Normal(1.5, 0.5); sigma = 0.6)
priors(uncertain(delay; sigma = 0.4))

# output

mu ~ Normal(1.5, 0.5)
sigma = 0.4
```

# See also
- [`@uncertain`](@ref): the same with `~` and `=`.
- [`priors`](@ref): lists the unknowns and the known values.
- [`named_rows`](@ref), [`with_named_rows`](@ref), [`value_paths`](@ref): what a
  package can add for its own type.
"
function uncertain(obj, given...; named...)
    changes = _changes(_in_order(obj, given, keys(named)), named)
    obj = _lifted(obj)
    return isempty(changes) ? _all_uncertain(obj) : _set(obj, changes)
end

# A wrapper of an uncertain distribution as an uncertain wrapper, so that one
# distribution has the priors of both.
_lifted(obj) = obj
function _lifted(d::Distributions.UnivariateDistribution)
    known = _with_template(d)
    return known === nothing ? d : Uncertain(known, uncertain_specs(d))
end
_with_template(d) = nothing

function _all_uncertain(obj)
    given = _given(obj)
    for (r, row) in enumerate(given.rows), i in eachindex(given.settings[r])
        _is_known(given.settings[r][i]) && !_is_fixed_row(row) || continue
        _set_value!(given, (r, i), _usual_prior(row, i); default = true)
    end
    return _finish(_unwrapped(obj), given)
end

# The prior of a value that nobody chose one for.
function _usual_prior(row, i)
    usual = get(row, :usual, _is_known(row.prior) ? nothing : row.prior)
    usual isa AbstractArray && (usual = usual[i])
    usual isa Distributions.Distribution && return usual
    _is_together_row(row) && return _flat_simplex(row)
    row.value isa Real && return default_prior(row)
    return default_prior(merge(row, (; value = row.value[i])))
end

# `(path, setting)` for each thing given, where the path of a joint prior is its
# names.
struct _Together
    names::Vector{Any}
end
Base.show(io::IO, t::_Together) =
    print(io, "(", join(map(_path_text ∘ _path, t.names), ", "), ")")
const _Change = Tuple{Tuple, Any}
function _changes(given, named)
    changes = _Change[]
    foreach(x -> _add_change!(changes, (), x), given)
    for (name, value) in pairs(named)
        _check_known((name,), value)
        _add_change!(changes, (), name => value)
    end
    return changes
end
# A keyword is a known value, as `=` is in the macro.
_check_known(path, ::Union{Real, AbstractArray{<:Real}}) = nothing
_check_known(path, group::NamedTuple) =
    foreach(((name, x),) -> _check_known((path..., name), x), pairs(group))
function _check_known(path, setting)
    throw(
        ArgumentError(
            "`$(_line_text(path, Known(setting)))` gives a known value, " *
                "which has to be a number. For a prior write " *
                "`$(_as_written(path)) => $(_law_text(setting))`"
        )
    )
end
function _add_change!(changes, outer, (name, setting)::Pair)
    path = (outer..., _path(name)...)
    _is_joint(setting) && return _add_change!(changes, path, setting)
    setting isa NamedTuple || return push!(changes, (path, setting))
    foreach(x -> _add_change!(changes, path, x), pairs(setting))
    return changes
end
_add_change!(changes, outer, (names, law)::Pair{<:AbstractVector}) =
    push!(changes, ((outer..., _Together(_in_order_of(law, names))), law))
# A law that knows its names is over those, in whatever order they are written.
function _in_order_of(law, names)
    known = parameter_names(law)
    same = known !== nothing && length(known) == length(names) &&
        issetequal(known, names)
    return same ? collect(Any, known) : names
end
function _add_change!(changes, outer, law)
    _is_joint(law) || throw(
        ArgumentError(
            "`$(_law_text(law))` has no name. Write what it is for, as in " *
                "`:mu => $(_law_text(law))`"
        )
    )
    names = _Together(collect(parameter_names(law)))
    return push!(changes, ((outer..., names), law))
end
_is_together(path) = !isempty(path) && last(path) isa _Together

function _set(obj, changes)
    given, base = _given(obj), _unwrapped(obj)
    paths = [value_paths(base, row) for row in given.rows]
    single = filter(!_is_together ∘ first, changes)
    reached = [_reached(first(line), given.rows, paths) for line in single]
    _check_reached(base, given.rows, paths, single, reached)
    set = Set(Iterators.flatten(reached))
    joint = map(filter(_is_together ∘ first, changes)) do (path, law)
        (; law, _places_of(given, base, paths, path, law)...)
    end
    _replace_shared!(given, paths, union(set, (new.at for new in joint)...))
    for at in set
        line = _most_specific(at, single, reached, given.rows, paths)
        _set_value!(given, at, last(line))
    end
    foreach(new -> _share!(given, paths, new, set), joint)
    return _finish(base, given)
end
# A joint prior goes when all of its values are given anew.
function _replace_shared!(given, paths, set)
    for group in given.shared
        new = filter(in(set), group.at)
        isempty(new) || length(new) == length(group.at) ||
            _throw_shared(_path_at(paths, first(new)), group)
    end
    filter!(given.shared) do group
        any(in(set), group.at) || return true
        foreach(((r, i),) -> given.settings[r][i] = nothing, group.at)
        return false
    end
    return nothing
end
_path_at(paths, (r, i)) = _shown_path(paths[r][i])

# The values that a path means. The name of a row means all of it.
function _reached(written, rows, paths)
    is_row(r) = written == _row_path(rows[r])
    found = [
        (r, i) for r in eachindex(rows) for i in eachindex(paths[r])
            if is_row(r) ||
            any(path -> _means(written, path), _all_paths(paths[r][i]))
    ]
    owners = unique(map(first, found))
    length(owners) > 1 && any(is_row, owners) && _throw_two(written)
    return found
end
@noinline _throw_two(path) = throw(
    ArgumentError(
        "`$(_path_text(path))` is the name of two things in the model. " *
            "Rename one of them"
    )
)

function _check_reached(obj, rows, paths, lines, reached)
    inner = _inner_names(obj, rows)
    for ((written, setting), found) in zip(lines, reached)
        isempty(found) && _throw_no_path(obj, written, rows, paths)
        any(((r, _),) -> rows[r].name in inner, found) &&
            _throw_inner(obj, written)
        any(found) do (r, _)
            _is_fixed_row(rows[r]) && setting != rows[r].value
        end && _throw_fixed(written)
        foreach(((r, _),) -> _check_setting(rows[r], written, setting), found)
    end
    return nothing
end
function _check_setting(row, path, setting)
    setting isa Known && throw(
        ArgumentError(
            "`$(_line_text(path, setting))` gives a known value, which has " *
                "to be a number. Write " *
                "`$(_line_text(path, setting.value))` for a prior"
        )
    )
    if _is_together_row(row)
        shape = size(row.value)
        setting isa Union{Distributions.Distribution, AbstractArray{<:Real}} &&
            size(setting) == shape && return nothing
        throw(
            ArgumentError(
                "`$(_path_text(path))` is $(join(shape, " × ")) numbers with " *
                    "one prior. It takes an array or a distribution of that " *
                    "size$(_such_a_law(shape)); got $(_law_text(setting))"
            )
        )
    end
    if setting isa Real && row.support !== nothing
        lower, upper = row.support
        lower <= setting <= upper || throw(
            ArgumentError(
                "`$(_path_text(path))` cannot be $setting, as its range is " *
                    "$lower to $upper"
            )
        )
    end
    (setting isa Real || is_prior(setting)) && return nothing
    throw(
        ArgumentError(
            "`$(_path_text(path))` takes a distribution of a number, as its " *
                "prior, or a number; got $setting"
        )
    )
end

# Values that a model uses inside, such as the scaled effects of a group, where
# nobody chose their prior.
_inner_names(obj, rows) = intersect(
    _names_from_model(obj),
    [row.name for row in rows if all(get(row, :default, true))]
)
# Those whose prior is part of the model, whoever chose it. A type says so with
# a method of `model_priors`.
function _names_from_model(obj)
    _is_plain(obj) && return Symbol[]
    _has_own_method(model_priors, obj) && return model_priors(obj)
    # One with places to fill has nothing to fit yet.
    _has_own_method(parameter_rows, obj) || return Symbol[]
    return [row.name for row in estimated_rows(obj) if row.prior === nothing]
end

_has_own_method(f, x...) = any(!=(Any), _method_types(f, x...))
# The types that the method for `x` is written for. Looking a method up is slow,
# so the one for any object is told by its types and not looked up too.
_method_types(f, x...) = Base.tail(
    Tuple(
        Base.unwrap_unionall(which(f, Tuple{map(typeof, x)...}).sig).parameters
    )
)

# Of the lines that set one value, the one whose values are all among those of
# each other line. Of two for the same values, the name of a row is broader.
function _most_specific(at, lines, reached, rows, paths)
    here = findall(found -> at in found, reached)
    is_row(k) = rows[first(at)].value isa AbstractArray &&
        first(lines[k]) == _row_path(rows[first(at)])
    wins(k, j) = reached[k] == reached[j] ? !is_row(k) && is_row(j) :
        issubset(reached[k], reached[j])
    for k in here
        all(j -> j == k || wins(k, j), here) && return lines[k]
    end
    a, b = first(
        (a, b) for a in here for b in here
            if a < b && !wins(a, b) && !wins(b, a)
    )
    return _throw_tie(lines[a], lines[b], _path_at(paths, at))
end

# The values that a joint law is over, in its order, and their names.
function _places_of(given, obj, paths, path, law)
    rows, own = given.rows, last(path).names
    fitted = parameter_names(law) == own
    # The law of a fit is over what the fit did not know.
    function values_of(r)
        settings = given.settings[r]
        unknown = fitted ? findall(!_is_known, settings) : Int[]
        return isempty(unknown) ? collect(eachindex(settings)) : unknown
    end
    # The names of a fitted law are those of rows, dots and all.
    names = [Any[Base.front(path)..., _path(name)...] for name in own]
    at = mapreduce(vcat, names) do name
        r = findfirst(==(Symbol(_path_text(name))), [row.name for row in rows])
        r === nothing || return [(r, i) for i in values_of(r)]
        written = _split_path(name)
        found = _reached(written, rows, paths)
        isempty(found) && _throw_no_path(obj, written, rows, paths)
        found
    end
    length(at) == length(law) || throw(
        DimensionMismatch(
            "the joint prior has $(length(law)) value(s) and " *
                "`$(last(path))` has $(length(at))"
        )
    )
    fitted && _same_labels(
        [_some_labels(rows[r], values_of(r)) for r in unique(map(first, at))],
        law
    )
    return (;
        at, names = map(_path_text, names), written = map(_split_path, names),
    )
end
const _Simplex = Union{Distributions.Dirichlet, Distributions.MvLogitNormal}
# Give a joint law to its values.
function _share!(given, paths, (; law, at, names, written), set)
    rows = given.rows
    law isa _Simplex && throw(
        ArgumentError(
            "the values of a $(nameof(typeof(law))) add up to one, so " *
                "($(join(names, ", "))) are not free to vary one by one. " *
                "Estimate a positive number for each and divide by their " *
                "sum: with `Gamma(a, 1)` for each, that is a `Dirichlet`"
        )
    )
    for (r, i) in at
        ((r, i) in set || given.settings[r][i] isa _Shared) && throw(
            ArgumentError(
                "`$(_path_text(_path_at(paths, (r, i))))` has a joint prior, " *
                    "so it takes no other"
            )
        )
        _is_together_row(rows[r]) && throw(
            ArgumentError(
                "`$(_path_text(_path_at(paths, (r, i))))` is several numbers " *
                    "with one prior already, so it cannot be part of another"
            )
        )
        _set_value!(given, (r, i), _Shared())
    end
    start = _middle(law)
    return push!(given.shared, (; law, at, names, written, start))
end
function _some_labels(row, at)
    labels = _labels_of(row)
    labels === nothing && return row
    length(at) == length(labels) && return row
    return merge(row, (; labels = vec(collect(labels))[at]))
end
_split_path(name) = Tuple(
    mapreduce(vcat, name) do step
        step isa Symbol ? Any[_row_path((; name = step))...] : Any[step]
    end
)

@noinline _throw_shared(path, group) = throw(
    ArgumentError(
        "`$(_path_text(path))` shares a prior with the others of " *
            "($(join(group.names, ", "))). Set all of them"
    )
)
# A name with dots in it is one step, and not a path.
function _dotted_hint(written)
    steps = mapreduce(vcat, written; init = Any[]) do step
        step isa Union{Symbol, String} || return Any[step]
        return collect(Any, _row_path((; name = Symbol(step))))
    end
    length(steps) == length(written) && return ""
    return "Write `($(join(map(repr, steps), ", ")))` for a path. "
end
@noinline function _throw_no_path(obj, written, rows, paths)
    inner = _inner_names(obj, rows)
    shown = [
        _shown_path(entry) for (row, entries) in zip(rows, paths)
            if !(row.name in inner) for entry in entries
    ]
    known = map(_path_text, shown)
    # The same text can stand for a name with a bracket in it or for an element.
    same = findfirst(==(_path_text(written)), known)
    same === nothing || throw(
        ArgumentError(
            "write `$(_as_written(shown[same]))` for `$(known[same])`"
        )
    )
    hint = _dotted_hint(written) * path_hint(obj, written) *
        _level_hint(written, rows, paths)
    more = length(known) > 20 ? ", and $(length(known) - 20) more" : ""
    throw(
        ArgumentError(
            "there is no `$(_path_text(written))`. " *
                "$(hint)There is: " *
                join(first(known, 20), ", ") * more
        )
    )
end
# A level that is a `Symbol` reads as a name.
function _level_hint(written, rows, paths)
    is_level = length(written) > 1 &&
        all(step -> step isa Symbol, written[(end - 1):end])
    is_level || return ""
    level = Level(written[end - 1], written[end])
    isempty(_reached((written[1:(end - 2)]..., level), rows, paths)) &&
        return ""
    return "Write `$(_whole_code(level))` for a level that is a `Symbol`. "
end
@noinline _throw_tie(a, b, path) = throw(
    ArgumentError(
        "`$(_path_text(path))` is set twice, by `$(_line_text(a...))` and by " *
            "`$(_line_text(b...))`. Keep one, or write " *
            "`$(_path_text(path))` itself"
    )
)
@noinline _throw_fixed(path) = throw(
    ArgumentError(
        "`$(_path_text(path))` is fixed in the object. Set it where the " *
            "object is built"
    )
)
@noinline _throw_inner(obj, path) = throw(
    ArgumentError(
        rstrip(
            "`$(_path_text(path))` is part of the model and not a choice: " *
                "another prior for it would change what the parameters " *
                "around it mean. " * path_hint(obj, path)
        )
    )
)
_line_text(path, setting) = "$(_path_text(path)) " *
    "$(_is_known(setting) || setting isa Known ? "=" : "~") " *
    _law_text(setting)

# Distributions prints every number of a law of many values. A long one is
# written by the law that each value has, or by how many values there are.
_law_text(setting) = string(setting)
function _law_text(law::Distributions.Distribution)
    text = _law_code(law)
    law isa Distributions.UnivariateDistribution && return text
    length(text) > 80 || return text
    each = _law_of_each(law)
    each === nothing &&
        return "$(nameof(typeof(law))) of $(length(law)) values"
    # A copy of a law of several values fills the first dimensions itself.
    n = join(size(law)[(length(size(each)) + 1):end], ", ")
    return _copies_text(_law_code(each), n)
end
_copies_text(each, n) = "product_distribution(fill($each, $n))"
# Distributions keeps some arrays as `Zeros(2)` or `Fill(1.0, 3)`, which are
# names of FillArrays. The functions of Base for them need no other package.
_law_code(law) = replace(
    string(law), r"\bZeros\{(\w+)\}\(" => s"zeros(\1, ",
    r"\bZeros\(" => "zeros(", r"\bFill\(" => "fill("
)
_law_of_each(law) = nothing
_law_of_each(law::Distributions.Product) = _only_law(law.v)
_law_of_each(law::Distributions.ProductDistribution) = _only_law(law.dists)
function _law_of_each(law::Distributions.AbstractMvNormal)
    means, spreads = Distributions.mean(law), Distributions.std(law)
    isdiag(Distributions.cov(law)) || return nothing
    allequal(means) && allequal(spreads) || return nothing
    return Distributions.Normal(first(means), first(spreads))
end
_only_law(laws) = allequal(laws) ? first(laws) : nothing

# --- What a fit reads ---------------------------------------------------------

function _wrap(obj, given::_Given)
    start = Dict(
        at => group.start[k] for group in given.shared
            if group.start !== nothing for (k, at) in enumerate(group.at)
    )
    free, values, places = NamedTuple[], Float64[], Tuple{Int, Int}[]
    settings_of = map(_setting_of_each, given.rows, given.settings)
    with_own, n_own = _sets_own(given), 0
    for (r, (row, settings)) in enumerate(zip(given.rows, settings_of))
        _is_left_out(row, with_own) && continue
        n_own += _is_own_row(row)
        own = [
            s isa Real ? Float64(s) : get(start, (r, i), Float64(v))
                for (i, (s, v)) in enumerate(zip(settings, _each(row.value)))
        ]
        unknown = findall(s -> !(s isa Real), settings)
        append!(values, own)
        append!(places, [(r, i) for i in eachindex(settings)])
        isempty(unknown) && continue
        row = merge(row, (; default = _all_default(given, r)))
        push!(free, _free_row(row, settings, own, unknown))
    end
    length(values) == _flat_length(obj) + n_own || throw(
        ArgumentError(
            "$(_kind(obj)) names other values than its `reconstruct_rows` " *
                "takes, so it needs a method of `with_named_rows`"
        )
    )
    is_free = [!(settings_of[r][i] isa Real) for (r, i) in places]
    held = all(is_free) && !with_own ? nothing :
        _HeldValues{with_own}(values, findall(is_free))
    order = Dict(at => k for (k, at) in enumerate(places[is_free]))
    joint = map(Tuple(given.shared)) do group
        whole = length(group.at) == length(order)
        whole || _check_scored(obj, given.rows, group)
        _JointPrior{whole}(
            group.law, Symbol.(group.names), [order[at] for at in group.at]
        )
    end
    return UncertainModel(obj, given, map(identity, free), held, joint)
end
_all_default(given, r) =
    isassigned(given.defaults, r) && all(given.defaults[r])
function _setting_of_each(row, settings)
    _is_together_row(row) || return settings
    law = only(settings)
    return _is_known(law) ? vec(collect(Any, law)) :
        Any[law for _ in vec(row.value)]
end
_each(value::Real) = (value,)
_each(value) = vec(value)

# A value with no prior of its own is scored with others by the model, so a law
# over some of them would count twice.
function _check_scored(obj, rows, group)
    for (r, _) in group.at
        rows[r].prior === nothing && throw(
            ArgumentError(
                "`$(rows[r].name)` has no prior of its own, as the model " *
                    "scores it with other parameters, so a joint prior has " *
                    "to be over all of them"
            )
        )
    end
    return nothing
end

# The row of a fit, without the values that are known.
function _free_row(row, settings, values, unknown)
    laws = [s isa _Shared ? nothing : s for s in settings[unknown]]
    row.value isa Real &&
        return merge(row, (; value = only(values), prior = only(laws)))
    whole = length(unknown) == length(settings)
    shaped(x) = whole ? reshape(x, size(row.value)) : x
    # A value that has its prior with others is flat in the row.
    prior = allequal(laws) ? first(laws) : shaped(
            [something(law, SupportFlat(row.support...)) for law in laws]
        )
    row = merge(row, (; value = shaped(values[unknown]), prior))
    labels = _labels_of(row)
    (whole || labels === nothing) && return row
    return merge(row, (; labels = vec(collect(labels))[unknown]))
end

@doc "

An object with one draw of its priors in place of its unknowns.

`draw_priors(rng, obj)` draws every unknown once and returns what a fit gives
for those numbers, as [`reconstruct_rows`](@ref) does.
A joint prior is drawn once for all of its values.
For `n` draws from one set of numbers write `rand(rng, draw_priors(rng, d), n)`,
as `rand(rng, d, n)` of an uncertain distribution draws new ones each time.

Add a method for a type whose own model gives some values their prior, such as
the members of a group.

# Arguments
- `rng`: the random number generator, which can be left out.
- `obj`: the object, with unknowns.

# Examples
```jldoctest
using InferenceAdapters, Distributions, Random
using InferenceAdapters: draw_priors, uncertain

delay = uncertain(LogNormal, :mu => Normal(1.5, 0.5); sigma = 0.4)
draw_priors(Xoshiro(1), delay).σ

# output

0.4
```
"
draw_priors(obj) = draw_priors(Random.default_rng(), obj)
draw_priors(rng::Random.AbstractRNG, obj) = _drawn(rng, _ready(obj))
function _drawn(rng, ready)
    rows = estimated_rows(ready)
    drawn = _joint_draws(rng, ready)
    values = map(zip(rows, _row_slots(rows))) do (row, slot)
        if row.prior !== nothing
            own = rand(rng, _flat_prior(row))
            row.value isa Real && return own
            # Some values of an array can be under a joint prior.
            at = findall(k -> haskey(drawn, k), slot)
            own[at] = [drawn[k] for k in slot[at]]
            return own
        end
        all(k -> haskey(drawn, k), slot) || throw(
            ArgumentError(
                "`$(row.name)` has no prior of its own, as the model scores " *
                    "it with other parameters, so $(_kind(ready)) needs a " *
                    "method of `draw_priors`"
            )
        )
        own = [drawn[k] for k in slot]
        return row.value isa Real ? only(own) : reshape(own, _row_size(row))
    end
    return reconstruct_rows(ready, _flatten(values))
end
_joint_draws(rng, obj) = Dict{Int, Float64}()
function _joint_draws(rng, u::UncertainModel)
    draws = Dict{Int, Float64}()
    for joint in u.joint
        merge!(draws, Dict(zip(joint.at, rand(rng, joint.law))))
    end
    return draws
end

# --- Rows with no object ------------------------------------------------------

named_rows(rows::AbstractVector{<:NamedTuple}) = map(rows) do row
    row.prior === nothing ? merge(row, (; prior = row.value)) : row
end
with_named_rows(::AbstractVector{<:NamedTuple}, rows) = map(rows) do row
    row = Base.structdiff(row, (; default = nothing))
    row.prior isa AbstractArray && !_is_known(row.prior) &&
        any(_is_known, row.prior) && throw(
        ArgumentError(
            "`$(row.name)` is one row, so its values are all known or all " *
                "unknown. Give the object itself to `uncertain`"
        )
    )
    _is_known(row.prior) || return row
    return merge(row, (; value = row.prior, prior = nothing))
end

# --- Families -----------------------------------------------------------------

const _Family = Type{<:Distributions.Distribution}

# The numbers and priors without a name, given to the parameters that have none.
_in_order(obj, given, named) = given
function _in_order(D::_Family, given, named)
    names = collect(param_names(_of_family(D)))
    taken = Any[named...]
    for x in given
        x isa Pair || continue
        left = first(x) isa AbstractVector ? first(x) : (first(x),)
        foreach(name -> append!(taken, _path(name)), left)
    end
    open = filter(name -> !(name in taken), names)
    return map(given) do x
        x isa Real || is_prior(x) || return x
        isempty(open) && throw(
            ArgumentError(
                "`$(nameof(D))` has the parameters $(join(names, ", ")), and " *
                    "`$x` is one value too many"
            )
        )
        return popfirst!(open) => x
    end
end

function _set(D::_Family, changes)
    d = _of_family(D)
    values = map(param_names(d), Distributions.params(d)) do name, value
        _starting_value(D, name, value, changes)
    end
    # The values to start from may not make a law together.
    return _set(rebuild_leaf(d, values), changes)
end
function _of_family(D)
    try
        return D()
    catch
        throw(
            ArgumentError(
                "`$(nameof(D))` has no values to start from; give a " *
                    "distribution, as in `uncertain($(nameof(D))(...); ...)`"
            )
        )
    end
end
function _starting_value(D, name, value, changes)
    for (path, setting) in changes
        path == (name,) && return _center(setting, value)
        _is_together(path) || continue
        i = findfirst(==((name,)) ∘ _path, last(path).names)
        i === nothing || return _center(setting, nothing)[i]
    end
    i = findfirst(((path, _),) -> name in path, changes)
    hint = i === nothing ? "" : ". `$(_path_text(first(changes[i])))` is " *
        "one value inside another; for one prior of several values write " *
        "`[$(join(map(repr, first(changes[i])), ", "))]`"
    throw(
        ArgumentError(
            "`$(nameof(D))` needs a prior or a number for `$name`$hint"
        )
    )
end
_center(x::Real, value) = x
_center(spec::DefaultPrior, value) = _center(spec.law, value)
# A spec of another package, such as a pool, starts at the usual value.
_center(spec, value) = value === nothing ? _throw_no_center(spec) : value
_center(d::Uncertain, value) = _center(d.template, value)
function _center(law::Distributions.Distribution, value)
    middle = _middle(law)
    middle === nothing || return middle
    # Some laws have no mean, and a flat one has no median either.
    for summary in (Distributions.mean, Distributions.median)
        center = try
            summary(law)
        catch
            continue
        end
        all(isfinite, center) && return center
    end
    return value === nothing ? _throw_no_center(law) : value
end
@noinline _throw_no_center(spec) = throw(
    ArgumentError(
        "$spec gives no value to build the distribution with; build it " *
            "first, and give it the prior with `uncertain`"
    )
)

# --- Functions that build a distribution --------------------------------------

@doc "

A model that is a function, or a distribution that a function builds.

With named arguments only, `uncertain(f, name => prior, ...; name = value)` is a
model: a fit calls `f` at each step, with a value for each unknown.
Where `f` only builds a distribution with those parameters, it is that
distribution with unknown parameters.
`f` can also be a type of your own, whose fields are the arguments, in their
order or by name.
Give an array field a type parameter, as in `values::V`, because ReverseDiff
does not use a `Vector`.
An argument can be a number or an array, a distribution or another object with
unknown parameters, a named tuple of those, or another such model.
The function gives a distribution, one for each data point, or a named tuple of
these for data of the same names.
`@set model.name = value` changes an argument, and [`priors`](@ref) lists what
is unknown.
[`to_logdensity`](@ref), [`to_turing`](@ref) and [`to_wren`](@ref) call the
function once first, so that an error names the argument.
[`from_inference`](@ref) gives the model back with numbers in it, and `model()`
is then what the function gives.

With an argument that has no name, `uncertain(f, args...)` calls `f` now, such
as a modifier of a delay, with a value of the prior for each argument
`name => prior`, and then gives that parameter of the result its prior.
The result has to have the value that `f` is called with, which is checked.
A named argument goes where it is written, or by keyword where `f` has no method
that takes it there.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, to_logdensity

counts(; cases, share) = [Poisson(share * n) for n in cases]
model = @uncertain counts(cases = [120.0, 90.0], share ~ Beta(2, 2))
to_logdensity(model, [55, 48]);
model

# output

counts(cases, share) with
share ~ Beta(2.0, 2.0)
```
"
function uncertain(f::Function, arg, args...; keywords...)
    all_args = map((arg, args...)) do a
        a isa Pair{<:AbstractVector} || return a
        return _in_order_of(last(a), first(a)) => last(a)
    end
    given = filter(a -> a isa Pair, all_args)
    built(values) = _built(f, all_args, values, keywords)
    # A function that takes one of them by its place only builds a distribution.
    if length(given) == length(all_args) && hasmethod(f, Tuple{})
        model = _function_model(f, given, values(keywords))
        law = _checked_call(model, _ready(model))
        any(_has_unknown, values(values(keywords))) && return model
        return something(_as_distribution(f, law, built, given), model)
    end
    law = uncertain(built([_center(last(a), nothing) for a in given]), given...)
    _gives(f, law, built, given) && return law
    shown = join(("`$name`" for a in given for name in _names_of(a)), ", ")
    throw(
        ArgumentError(
            "`$(nameof(f))` does not give a distribution whose $shown is the " *
                "value that it is called with, so a prior for the argument " *
                "is not one for the parameter. Give the prior to a " *
                "distribution inside the call, or name every argument to " *
                "make a model"
        )
    )
end
# What `f` gives where each named argument has one of `values`, which is several
# numbers for a joint prior.
function _built(f, all_args, values, keywords)
    n = 0
    in_place = map(a -> a isa Pair ? values[n += 1] : a, all_args)
    given = filter(a -> a isa Pair, all_args)
    any(_is_joint_pair, given) || !applicable(f, in_place...) ||
        return f(in_place...; keywords...)
    named = mapreduce(_numbers_of, vcat, given, values)
    return f(filter(a -> !(a isa Pair), all_args)...; named..., keywords...)
end
_is_joint_pair((name, _)) = name isa AbstractVector
_names_of(a) = _is_joint_pair(a) ? map(only ∘ _path, first(a)) :
    [only(_path(first(a)))]
_numbers_of(a, x) = Pair{Symbol, Any}[
    name => v for (name, v) in zip(_names_of(a), _is_joint_pair(a) ? x : (x,))
]

# Whether the distribution has the values that the function is called with. A
# function can change one first, and then a prior for the parameter of that name
# is another prior. The start alone does not show it, as 1 squared is 1, and a
# limit shows only in the tails.
function _gives(f, law, built, given)
    failed, compared = nothing, 0
    for k in 1:4
        values = [_other_value(last(a), k) for a in given]
        # A prior can reach values that the function refuses.
        other = try
            _lifted(built(values))
        catch err
            err isa InterruptException && rethrow()
            failed = err
            continue
        end
        compared += 1
        numbers = mapreduce(_numbers_of, vcat, given, values)
        _is_alike(other, uncertain(law, numbers...)) || return false
    end
    compared == 0 && throw(failed)
    return true
end
_as_distribution(f, law, built, given) = nothing
function _as_distribution(
        f, law::Distributions.UnivariateDistribution, built, given
    )
    names = [row.name for row in named_rows(law)]
    all(a -> issubset(_names_of(a), names), given) || return nothing
    unknown = uncertain(law, given...)
    return _gives(f, unknown, built, given) ? unknown : nothing
end
_other_value(spec::DefaultPrior, k) = _other_value(spec.law, k)
_other_value(d::Uncertain, k) = _other_value(d.template, k)
_other_value(law, k) = try
    Distributions.quantile(law, (0.01, 0.3, 0.8, 0.99)[k])
catch
    rand(Random.Xoshiro(k), law)
end
# A type may have no `==` that compares its arrays.
_is_alike(a, b) = a == b ||
    typeof(a) === typeof(b) && _same_rows(a, b) && _same_density(a, b)
_is_alike(a::Uncertain, b::Uncertain) =
    a.specs == b.specs && _is_alike(a.template, b.template)
function _same_rows(a, b)
    rows = zip(parameter_rows(a), parameter_rows(b))
    return all(((r, s),) -> r.name === s.name && r.value ≈ s.value, rows)
end
_same_density(a, b) = all((-1.0, 0.0, 0.4, 1.0, 2.0, 5.0, 20.0)) do x
    p, q = Distributions.logpdf(a, x), Distributions.logpdf(b, x)
    return isequal(p, q) || p ≈ q
end
uncertain(f::Function; args...) = _call(f; args...)

# --- Plain numbers ------------------------------------------------------------

parameter_rows(n::_Number) =
    [(; name = :value, n.value, prior = nothing, support = nothing)]
estimated_rows(n::_Number) = parameter_rows(n)
named_rows(n::_Number) = [merge(only(parameter_rows(n)), (; prior = n.value))]
value_paths(::_Number, row) = [()]
model_priors(::_Number) = Symbol[]
reconstruct_rows(::_Number, x::AbstractVector) = only(x)
named_rows(x::Real) = named_rows(_Number(x))
Base.eltype(::Type{_Number}) = Float64
_is_law(::Real) = true
Base.show(io::IO, n::_Number) = print(io, n.value)
uncertain(x::Real, setting::Distributions.UnivariateDistribution) =
    _set(x, _Change[((), setting)])
function _set(x::Real, changes)
    isfinite(x) || throw(
        ArgumentError("an unknown number starts at a finite value; got $x")
    )
    return _set(_Number(x), changes)
end
_all_uncertain(x::Real) = throw(
    ArgumentError(
        "a plain number has no default prior; write `uncertain($x, law)`"
    )
)
