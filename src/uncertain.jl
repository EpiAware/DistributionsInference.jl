# Setting and reading the priors of an object by the names a user writes.

# --- Paths --------------------------------------------------------------------

# One step of a path that is not a plain name: some levels of a term, an
# interaction of such steps, or a call such as `log(x)` as it is written.
struct Level
    name::Symbol
    level::Any
end
struct Cell
    parts::Vector{Any}
end
const Call = String

Base.show(io::IO, s::Level) = print(io, s.name, "[", repr(s.level), "]")
Base.show(io::IO, s::Cell) = join(io, s.parts, " & ")
_print_path(io, path::Tuple) = join(io, path, ".")
_path_text(path) = sprint(_print_path, path)

# The step for what the function form has: `(:age, "Old")` is a level, and a
# tuple of tuples an interaction.
_path(name::Symbol) = (name,)
_path(name::Call) = (name,)
_path(step::Union{Level, Cell}) = (step,)
function _path(steps::Tuple)
    path = Any[]
    for step in steps
        if step isa Union{Symbol, Call, Level, Cell} && !(step isa Call && !isempty(path))
            push!(path, step)
        elseif step isa Tuple
            append!(path, _path(step))
        else
            path[end] = Level(path[end], step)
        end
    end
    return Tuple(path)
end

# Whether what a user wrote means a value: each step the same, or a term without
# its levels.
_means(written::Tuple, path::Tuple) = length(written) == length(path) &&
    all(splat(_step_means), zip(written, path))
_step_means(a, b) = isequal(a, b)
_step_means(a::Symbol, b::Level) = a === b.name
_step_means(a::Level, b::Level) = a.name === b.name && isequal(a.level, b.level)
function _step_means(a::Cell, b::Cell)
    length(a.parts) == length(b.parts) || return false
    left = copy(b.parts)
    for part in a.parts
        i = findfirst(other -> _step_means(part, other), left)
        i === nothing && return false
        deleteat!(left, i)
    end
    return true
end

# --- What a package can add for its own type ----------------------------------

@doc "

The parameters of an object as a user names them, each with its prior or value.

`named_rows(obj)` returns rows as [`parameter_rows`](@ref) does, but a number in
`prior` says that the parameter is known.
For an array `prior` can be an array too, with a law or a number for each value.
A row can have `default`, `true` where its prior was not chosen.
The default is [`estimated_rows`](@ref)`(obj)`.
Add a method where a fit works on other rows than the ones a user names, or
where some numbers are known.
"
named_rows(obj) = [(; row..., default = true) for row in estimated_rows(obj)]

@doc "

An object with other priors and known values.

`with_named_rows(obj, rows)` takes [`named_rows`](@ref)`(obj)` with their new
`prior`s, and returns an object that has them.
The default wraps `obj`, which then gets every value in `reconstruct_rows`, the
known ones as well.
Add a method where the object has to be built again.
"
function with_named_rows end

@doc "

The path of each value of a row, as a user writes it.

`value_paths(obj, row)` returns a vector with an entry for each value of `row`.
An entry is a tuple of names, [`Level`](@ref)s and [`Cell`](@ref)s, or a vector
of such tuples for a value that is in several places, with the one to print
first.
The default takes the name of the row, with its `labels` in brackets.
"
value_paths(obj, row) = _own_paths(row)

# What to add to the error for a path that is not there.
path_hint(obj, path) = ""

_all_paths(entry::Tuple) = (entry,)
_all_paths(entry) = entry
_shown_path(entry) = first(_all_paths(entry))
_row_path(row) = Tuple(Symbol.(split(string(row.name), ".")))
function _own_paths(row)
    path = Tuple(Symbol.(split(string(row.name), ".")))
    row.value isa AbstractArray || return [path]
    labels = something(_labels_of(row), CartesianIndices(row.value))
    return [
        (path[1:(end - 1)]..., Level(path[end], _index(label)))
            for label in vec(collect(labels))
    ]
end
_index(label) = label
_index(i::CartesianIndex{1}) = i[1]

# --- An object with its priors ------------------------------------------------

struct Uncertain{O, S, F, H, J <: Tuple}
    obj::O
    # Every value with its setting, for `priors`.
    seen::S
    # What a fit reads.
    free::F
    held::H
    joint::J
end

_scored(obj) = obj
_scored(u::Uncertain) =
    Uncertain(u.obj, nothing, _Aside(u.free), u.held, u.joint)
# Rows that a problem keeps for reading results and printing, and not for its
# density. Mooncake goes through all that a problem holds for each gradient, and
# its extension says that there is nothing to do here.
struct _Aside{T}
    rows::T
end
_rows_of(rows) = rows
_rows_of(aside::_Aside) = aside.rows
parameter_rows(u::Uncertain) = _rows_of(u.free)
estimated_rows(u::Uncertain) = _rows_of(u.free)
reconstruct_rows(u::Uncertain, x::AbstractVector) =
    reconstruct_rows(u.obj, _with_held(u.held, x))
extra_prior_state(u::Uncertain) = extra_prior_state(u.obj)
default_loglik(u::Uncertain) = default_loglik(u.obj)
model_priors(u::Uncertain) = model_priors(u.obj)
extra_logprior(u::Uncertain, law, x, state) =
    _joint_logprior(u.joint, x) + _rest(u.joint, u, law, x, state)
_rest(::Tuple{_JointPrior{true}}, u, law, x, state) = false
_rest(joint, u, law, x, state) =
    extra_logprior(u.obj, law, _with_held(u.held, x), state)
_kind(u::Uncertain) = _kind(u.obj)
_check_records(u::Uncertain, data::AbstractVector) = _check_records(u.obj, data)
_prepare_default_loglik_data(u::Uncertain, data) =
    _prepare_default_loglik_data(u.obj, data)
_concrete_field_candidates(::Type{<:Uncertain{O}}, rows) where {O} =
    _concrete_field_candidates(O, rows)
Base.show(io::IO, u::Uncertain) = print(io, u.obj)

# The setting of each value, one by one: a number is known, a distribution is a
# prior, and `nothing` is scored by the model.
function _settings(obj)
    rows = named_rows(obj)
    each(x, row) = x isa AbstractArray ? collect(Any, vec(x)) :
        Any[x for _ in 1:_row_length(row)]
    return rows, [each(row.prior, row) for row in rows],
        [collect(Bool, each(get(row, :default, false), row)) for row in rows]
end
# The numbers of a plain distribution are known until they are given a prior.
named_rows(d::Distributions.UnivariateDistribution) =
    [(; row..., prior = row.value) for row in parameter_rows(d)]
_settings(u::Uncertain) =
    u.seen.rows, map(copy, u.seen.settings), map(copy, u.seen.defaults)
# To the object, which may build itself again, or to the wrapper around it.
function _finish(obj, rows, settings, defaults, shared)
    hasmethod(with_named_rows, Tuple{typeof(obj), Any}) ||
        return _build(obj, rows, settings, defaults, shared)
    isempty(shared) || throw(ArgumentError("a joint prior cannot be given to $(_kind(obj)) by name"))
    new = map(rows, settings, defaults) do row, setting, default
        row.value isa Real && return (; row..., prior = setting[1], default = default[1])
        shaped(x) = reshape(map(identity, x), size(row.value))
        prior = allequal(setting) && !(first(setting) isa Real) ? first(setting) : shaped(setting)
        (; row..., prior, default = shaped(default))
    end
    return with_named_rows(obj, new)
end

function uncertain(obj, given...; named...)
    changes = _changes(_by_position(obj, given, keys(named)), named)
    return isempty(changes) ? _all_uncertain(obj) : _set(obj, changes)
end
# Nothing named: every value has the default for its range.
function _all_uncertain(obj)
    rows, settings, defaults = _settings(obj)
    for (row, setting, default) in zip(rows, settings, defaults), i in eachindex(setting)
        setting[i] isa Real || continue
        setting[i], default[i] = default_prior(row), true
    end
    base = obj isa Uncertain ? obj.obj : obj
    return _finish(base, rows, settings, defaults, obj isa Uncertain ? obj.seen.shared : [])
end
# Numbers without a name, in the order of the parameters that have none.
_by_position(obj, given, named) = given
function _by_position(D::Type{<:Distributions.Distribution}, given, named)
    taken = Any[named...]
    for p in given
        p isa Pair && append!(taken, first(p) isa AbstractVector ? first(p) : _path(first(p)))
    end
    left = Iterators.Stateful(filter(name -> !(name in taken), collect(param_names(D()))))
    return map(given) do x
        x isa Union{Pair, Distributions.MultivariateDistribution} && return x
        isempty(left) && throw(ArgumentError("`$(nameof(D))` takes $(length(param_names(D()))) parameters; `$x` is one too many"))
        popfirst!(left) => x
    end
end
# A family, with a prior or a number for each of its parameters.
function _set(D::Type{<:Distributions.Distribution}, changes)
    names = collect(param_names(D()))
    start = map(names) do name
        for (path, x) in changes
            path == (name,) && return _starting_value(x)
            together = path[1]
            together isa _Together && name in together.names &&
                return _starting_value(x, findfirst(==(name), together.names))
        end
        throw(ArgumentError("`$(nameof(D))` needs a value or a prior for `$name`"))
    end
    return _set(D(start...), changes)
end
_starting_value(x::Real) = float(x)
_starting_value(d::Distributions.UnivariateDistribution) =
    (m = Distributions.mean(d); isfinite(m) ? m : Distributions.median(d))

_starting_value(law, i) = (m = _middle(law); m === nothing ? Distributions.mean(law)[i] : m[i])

# `path => setting` for each thing given. A named tuple is a group of paths.
_changes(given, named) = Tuple{Tuple, Any}[
    reduce(vcat, map(_one_change, collect(Any, given)); init = []);
    reduce(vcat, map(_one_change, collect(pairs(named))); init = [])
]
_one_change((path, x)::Pair) = x isa NamedTuple ?
    [((_path(path)..., inner...), y) for (key, value) in pairs(x) for (inner, y) in _one_change(key => value)] :
    [(_path(path), x)]
_one_change((names, law)::Pair{<:AbstractVector}) = [((_Together(names),), law)]
function _one_change(law::Distributions.Distribution)
    parameter_names(law) === nothing && throw(ArgumentError("a prior goes with the name of what it is for, as in `:mu => $law`"))
    return [((_Together(parameter_names(law)),), law)]
end
struct _Together
    names::Vector{Any}
end
Base.show(io::IO, t::_Together) = print(io, "(", join(t.names, ", "), ")")

function _set(obj, changes)
    rows, settings, defaults = _settings(obj)
    base = obj isa Uncertain ? obj.obj : obj
    joints = filter(((path, _),) -> !isempty(path) && path[1] isa _Together, changes)
    single = filter(((path, _),) -> isempty(path) || !(path[1] isa _Together), changes)
    paths = [value_paths(base, row) for row in rows]
    reach = [_reached(written, rows, paths) for (written, _) in single]
    inner = _inner_names(base)
    for ((written, _), found) in zip(single, reach)
        isempty(found) && _throw_no_path(base, written, paths[[!(row.name in inner) for row in rows]])
        for (r, _) in found
            rows[r].name in inner && _throw_inner(written)
        end
    end
    from = Dict{Tuple{Int, Int}, Int}()
    for at in unique(Iterators.flatten(reach))
        k = _most_specific(at, single, reach, rows, paths)
        from[at] = k
        settings[at[1]][at[2]] = single[k][2]
        defaults[at[1]][at[2]] = false
    end
    shared = obj isa Uncertain ? copy(obj.seen.shared) : []
    for group in shared, at in group.at
        haskey(from, at) && _throw_shared(_shown_path(paths[at[1]][at[2]]), group)
    end
    for (path, law) in joints
        push!(shared, _share(base, rows, settings, defaults, paths, path[1], law, from))
    end
    return _finish(base, rows, settings, defaults, shared)
end
# The values that a path means. The name of a row means all of it.
_reached(written, rows, paths) = [
    (r, i) for r in eachindex(rows) for i in eachindex(paths[r])
        if written == _row_path(rows[r]) || any(path -> _means(written, path), _all_paths(paths[r][i]))
]
# Of the lines that set one value, the one whose values are all among those of
# each other line. Of two for the same values, the name of a row is the broader.
function _most_specific(at, single, reach, rows, paths)
    all_of = findall(found -> at in found, reach)
    is_row(k) = single[k][1] == _row_path(rows[at[1]])
    wins(k, j) = reach[k] != reach[j] ? issubset(reach[k], reach[j]) : !is_row(k) && is_row(j)
    for k in all_of
        all(j -> j == k || wins(k, j), all_of) && return k
    end
    a = first(all_of)
    b = first(j for j in all_of if j != a && !wins(a, j) && !wins(j, a))
    return _throw_tie(single[a], single[b], _shown_path(paths[at[1]][at[2]]))
end

# A value that has its prior with others.
struct _Shared end
# The values that a joint law is over, in its order, which are then unknown.
function _share(obj, rows, settings, defaults, paths, together, law, from)
    named = parameter_names(law) == together.names
    names = map(name -> named ? (name,) : _path(name), together.names)
    at = map(together.names, names) do name, written
        found = named ? [(r, i) for r in eachindex(rows) if rows[r].name === name for i in eachindex(paths[r])] :
            _reached(written, rows, paths)
        isempty(found) && _throw_no_path(obj, written, paths)
        found
    end
    at = reduce(vcat, at)
    length(at) == length(law) || throw(DimensionMismatch("the joint prior has $(length(law)) value(s) and `$together` has $(length(at))"))
    named && _check_labels(rows, law)
    middle = _middle(law)
    for (k, (r, i)) in enumerate(at)
        (haskey(from, (r, i)) || settings[r][i] isa _Shared) &&
            throw(ArgumentError("`$(_path_text(_shown_path(paths[r][i])))` has a joint prior, so it takes no other"))
        settings[r][i], defaults[r][i] = _Shared(), false
    end
    return (; law, at, middle, names = map(_path_text, names))
end
@noinline _throw_shared(path, group) = throw(
    ArgumentError(
        "`$(_path_text(path))` shares a prior with the others of " *
            "($(join(group.names, ", "))). Set all of them"
    )
)
@noinline _throw_no_path(obj, written, paths) = throw(
    ArgumentError(
        "there is no `$(_path_text(written))` in $(_kind(obj)). " *
            path_hint(obj, written) * "There is: " *
            join(map(_path_text ∘ _shown_path, Iterators.take(Iterators.flatten(paths), 20)), ", ")
    )
)
@noinline function _throw_tie(a, b, path)
    path = _path_text(path)
    throw(
        ArgumentError(
            "`$path` is set twice, by `$(_line_text(a...))` and by " *
                "`$(_line_text(b...))`. Keep one, or write `$path` itself"
        )
    )
end
_line_text(path, x::Real) = "$(_path_text(path)) = $x"
_line_text(path, x) = "$(_path_text(path)) ~ $x"
# Values that a model uses inside and that nobody chooses, such as the scaled
# effects of a group. A type says so with a method of `model_priors`.
function _inner_names(obj)
    rows = estimated_rows(obj)
    generic = which(model_priors, Tuple{Any})
    which(model_priors, Tuple{typeof(obj)}) === generic || return model_priors(obj)
    return [row.name for row in rows if row.prior === nothing]
end
@noinline _throw_inner(path) = throw(
    ArgumentError(
        "`$(_path_text(path))` is part of the model and not a choice: another " *
            "prior for it would change what the parameters around it mean"
    )
)

# The rows of a fit: those with a prior, without the values that are known.
function _build(obj, rows, settings, defaults, shared)
    free = NamedTuple[]
    values, is_free, where_free = Float64[], Bool[], Dict{Tuple{Int, Int}, Int}()
    middles = Dict(at => group.middle[k] for group in shared if group.middle !== nothing for (k, at) in enumerate(group.at))
    for (r, (row, setting)) in enumerate(zip(rows, settings))
        unknown = [!(s isa Real) for s in setting]
        at = [
            s isa Real ? float(s) : get(middles, (r, i), float(v))
                for (i, (s, v)) in enumerate(zip(setting, _as_vec(row.value)))
        ]
        for i in eachindex(setting)
            unknown[i] && (where_free[(r, i)] = count(is_free) + count(view(unknown, 1:i)))
        end
        append!(values, at)
        append!(is_free, unknown)
        any(unknown) && push!(free, _free_row(row, setting, at, unknown))
    end
    held = all(is_free) ? nothing : _HeldValues(Symbol[], values, findall(is_free))
    joint = map(Tuple(shared)) do group
        whole = length(group.at) == count(is_free)
        whole || for (r, i) in group.at
            rows[r].prior === nothing && !(obj isa Union{Distributions.Distribution, _Number}) && _throw_scored(rows[r])
        end
        _JointPrior{whole}(group.law, Symbol.(group.names), [where_free[at] for at in group.at])
    end
    return Uncertain(obj, (; rows, settings, defaults, shared), map(identity, free), held, joint)
end
@noinline _throw_scored(row) = throw(
    ArgumentError(
        "`$(row.name)` has no prior of its own, as the model scores it with " *
            "other parameters, so a joint prior has to be over all of them"
    )
)
_as_vec(v::Real) = [v]
_as_vec(v) = vec(v)
_own_prior(s) = s
_own_prior(::_Shared) = nothing
function _free_row(row, setting, at, unknown)
    laws = map(_own_prior, setting)
    row.value isa Real && return merge(row, (; value = at[1], prior = laws[1]))
    whole, given = all(unknown), laws[unknown]
    prior = if allequal(given) && first(given) isa Union{Nothing, Distributions.UnivariateDistribution}
        first(given)
    else
        # A value that has its prior with others is flat here.
        given = [law === nothing ? SupportFlat(row.support...) : law for law in given]
        whole ? reshape(given, size(row.value)) : given
    end
    value = whole ? reshape(at, size(row.value)) : at[unknown]
    row = merge(row, (; value, prior))
    (whole || _labels_of(row) === nothing) && return row
    return merge(row, (; labels = vec(collect(row.labels))[unknown]))
end

# --- Plain numbers ------------------------------------------------------------

# A number with a prior, such as the seeds of an outbreak.
struct _Number
    value::Float64
end
parameter_rows(n::_Number) = [(; name = :value, n.value, prior = nothing, support = nothing)]
estimated_rows(n::_Number) = parameter_rows(n)
model_priors(::_Number) = Symbol[]
reconstruct_rows(::_Number, x::AbstractVector) = x[1]
_is_law(::Real) = true
value_paths(::_Number, row) = [()]
named_rows(n::_Number) = [(; only(parameter_rows(n))..., prior = n.value)]
_set(x::Real, changes) = _set(_Number(x), changes)
_all_uncertain(x::Real) = throw(ArgumentError("a plain number has no default prior; write `uncertain($x, law)`"))
_priors(x::Real) = _priors(_Number(x))
uncertain(x::Real, law::Distributions.UnivariateDistribution) = _set(_Number(x), Tuple{Tuple, Any}[((), law)])

# --- Named tuples of parts ----------------------------------------------------

const _Parts = NamedTuple{<:Any, <:Tuple{Any, Vararg}}
_prefixed(name, row) = merge(row, (; name = row.name === :value ? name : Symbol(name, ".", row.name)))
# In a model a bare distribution is known.
_part_rows(::Distributions.UnivariateDistribution) = ()
_part_rows(part) = _has_rows(part) ? estimated_rows(part) : ()
_has_rows(part) = part isa _Parts || hasmethod(parameter_rows, Tuple{typeof(part)}) &&
    which(parameter_rows, Tuple{typeof(part)}) !== which(parameter_rows, Tuple{Any})
estimated_rows(m::_Parts) = map(identity, NamedTuple[_prefixed(k, row) for (k, part) in pairs(m) for row in _part_rows(part)])
parameter_rows(m::_Parts) = estimated_rows(m)

# --- Reading ------------------------------------------------------------------

struct Priors
    entries::Vector{Pair{Tuple, Any}}
    defaults::Vector{Bool}
    joint::Vector{Pair{Any, Any}}
    # Where this is in the whole, and what was changed by `set`.
    at::Tuple
    changes::Vector{Any}
end
priors(x) = _priors(x)
function _priors(obj)
    rows, settings, defaults = _settings(obj)
    base = obj isa Uncertain ? obj.obj : obj
    entries, marks = Pair{Tuple, Any}[], Bool[]
    inner = _inner_names(base)
    for (row, setting, default) in zip(rows, settings, defaults)
        row.name in inner && continue
        paths = map(_shown_path, value_paths(base, row))
        if length(setting) > 1 && _labels_of(row) === nothing && paths[1][end] isa Level && allequal(setting)
            whole = (paths[1][1:(end - 1)]..., paths[1][end].name)
            push!(entries, whole => (setting[1], length(setting))); push!(marks, all(default))
            continue
        end
        for (path, s, mark) in zip(paths, setting, default)
            s isa _Shared && continue
            push!(entries, path => s); push!(marks, mark)
        end
    end
    joint = obj isa Uncertain ? Pair{Any, Any}[g.names => g.law for g in obj.seen.shared] : Pair{Any, Any}[]
    return Priors(entries, marks, joint, (), [])
end
function _priors(m::_Parts)
    parts = [k => _part_priors(part) for (k, part) in pairs(m)]
    return Priors(
        reduce(vcat, [[(k, path...) => s for (path, s) in getfield(p, :entries)] for (k, p) in parts]; init = Pair{Tuple, Any}[]),
        reduce(vcat, [getfield(p, :defaults) for (_, p) in parts]; init = Bool[]),
        reduce(vcat, [getfield(p, :joint) for (_, p) in parts]; init = Pair{Any, Any}[]), (), []
    )
end
_part_priors(part) = part isa Union{Real, Distributions.Distribution} || _has_rows(part) ? _priors(part) :
    Priors([], [], [], (), [])

function Base.show(io::IO, ::MIME"text/plain", p::Priors)
    lines = map(getfield(p, :entries), getfield(p, :defaults)) do (path, setting), default
        value, n = setting isa Tuple ? setting : (setting, 1)
        note = [default ? ["default"] : String[]; n > 1 ? ["$n values"] : String[]]
        text = _path_text(path) * (value isa Real ? " = $value" : value === nothing ? "" : " ~ $value")
        isempty(note) ? text : "$text    # $(join(note, ", "))"
    end
    append!(lines, ["($(join(names, ", "))) ~ $law" for (names, law) in getfield(p, :joint)])
    return print(io, isempty(lines) ? "no priors" : join(lines, "\n"))
end
Base.show(io::IO, p::Priors) = print(io, "priors of ", length(getfield(p, :entries)), " parameters")
Base.propertynames(p::Priors) = unique([_step_name(path[1]) for (path, _) in getfield(p, :entries)])
_step_name(s) = s
_step_name(s::Level) = s.name
Base.getproperty(p::Priors, name::Symbol) = p[name]
function Base.getindex(p::Priors, step)
    at, entries = getfield(p, :at), getfield(p, :entries)
    found = filter(eachindex(entries)) do i
        path = entries[i][1]
        step isa Union{Symbol, Level, Cell, Call} && !isempty(path) && (_step_means(step, path[1]) || path[1] == step)
    end
    isempty(found) && throw(ArgumentError("there is no `$step` here. There is: $(join([_path_text(e[1]) for e in entries], ", "))"))
    if length(found) == 1 && length(entries[found[1]][1]) == 1
        setting = entries[found[1]][2]
        return setting isa Tuple ? setting[1] : setting
    end
    return Priors([entries[i][1][2:end] => entries[i][2] for i in found], getfield(p, :defaults)[found], [], (at..., step), [])
end

# The change that `set(priors(x), path, y)` asks for.
_changed(p::Priors, step, x) = Priors(
    getfield(p, :entries), getfield(p, :defaults), getfield(p, :joint), getfield(p, :at),
    [getfield(p, :changes); _new_changes((getfield(p, :at)..., step), x)]
)
_new_changes(path, x) = [path => x]
_changes_of(p::Priors) = getfield(p, :changes)
_new_changes(path, x::Priors) = getfield(x, :changes)

# --- The macro ----------------------------------------------------------------

macro uncertain(x, block)
    lines = filter(l -> !(l isa LineNumberNode), block.args)
    return esc(:($uncertain($x, $(map(_line, lines)...))))
end
macro uncertain(call)
    call isa Expr && call.head === :call || error("@uncertain takes a call, or an object and a block")
    args = [_is_given(a) ? _line(a) : a for a in call.args[2:end]]
    return esc(Expr(:call, uncertain, call.args[1], args...))
end
_is_given(a) = a isa Expr && (a.head === :kw || a.head === :(=) || _is_tilde(a))
_is_tilde(ex) = ex isa Expr && ex.head === :call && length(ex.args) == 3 && ex.args[1] === :~
function _line(ex)
    _is_tilde(ex) && return :($(_written(ex.args[2])) => $(ex.args[3]))
    ex isa Expr && ex.head in (:(=), :kw) || error("@uncertain: write `name ~ prior` or `name = value`, not `$ex`")
    value = ex.args[2]
    # `log(x) = 0` is read as a function, whose body is a block.
    value isa Expr && value.head === :block && (value = last(value.args))
    return :($(_written(ex.args[1])) => $value)
end
_written(ex) = ex isa Expr && ex.head === :tuple ? :([$(map(QuoteNode, ex.args)...)]) : :(($(_steps(ex)...),))
_steps(ex) = Any[_step(ex)]
_steps(ex::Expr) = ex.head === :. ? [_steps(ex.args[1]); _steps(ex.args[2])] : Any[_step(ex)]
_steps(ex::QuoteNode) = _steps(ex.value)
_step(name::Symbol) = QuoteNode(name)
function _step(ex::Expr)
    ex.head === :ref && return :($Level($(QuoteNode(ex.args[1])), $(ex.args[2])))
    ex.head === :call && ex.args[1] === :& && return :($Cell(Any[$(_factors(ex)...)]))
    return string(ex)
end
_factors(ex) = ex isa Expr && ex.head === :call && ex.args[1] === :& ? [_factors(ex.args[2]); _factors(ex.args[3])] : Any[_step(ex)]

# --- A model of several parts -------------------------------------------------

# A named tuple of parts with where the values of each are in the flat vector.
struct _Model{P <: NamedTuple, A <: NamedTuple}
    parts::P
    at::A
end
function _Model(parts::_Parts)
    n = 0
    at = map(parts) do part
        k = sum(_row_length, _part_rows(part); init = 0)
        k == 0 && return nothing
        n += k
        (n - k + 1):n
    end
    return _Model(parts, at)
end
estimated_rows(m::_Model) = estimated_rows(m.parts)
parameter_rows(m::_Model) = estimated_rows(m.parts)
_settled(part, ::Nothing, x) = part
_settled(part, at, x) = reconstruct_rows(part, x[at])
_scored(m::_Model) = _Model(map(_scored, m.parts), m.at)
reconstruct_rows(m::_Model, x::AbstractVector) =
    map((part, at) -> _settled(part, at, x), m.parts, m.at)
extra_prior_state(m::_Model) = map((part, at) -> at === nothing ? nothing : extra_prior_state(part), m.parts, m.at)
extra_logprior(m::_Model, law, x, state) = _sum_parts(values(m.parts), values(m.at), values(law), values(state), x)
_sum_parts(::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, x) = 0.0
_sum_parts(parts, at, law, state, x) = _part_extra(first(parts), first(at), first(law), first(state), x) +
    _sum_parts(Base.tail(parts), Base.tail(at), Base.tail(law), Base.tail(state), x)
_part_extra(part, ::Nothing, law, state, x) = 0.0
_part_extra(part, at, law, state, x) = extra_logprior(part, law, x[at], state)
_is_law(::NamedTuple) = true
to_logdensity(m::_Parts, data; kwargs...) = to_logdensity(_Model(m), data; kwargs...)
to_wren(m::_Parts, data; kwargs...) = to_wren(_Model(m), data; kwargs...)
to_turing(m::_Parts, data; kwargs...) = to_turing(_Model(m), data; kwargs...)
_all_uncertain(m::_Parts) = map(uncertain, m)
function _set(m::_Parts, changes)
    foreach(((path, _),) -> path[1] in keys(m) || throw(ArgumentError("there is no `$(path[1])` in the model. There is: $(join(keys(m), ", "))")), changes)
    return NamedTuple{keys(m)}(
        map(keys(m), values(m)) do k, part
            own = [(path[2:end], x) for (path, x) in changes if path[1] === k]
            isempty(own) ? part : _set(part, Tuple{Tuple, Any}[own...])
        end
    )
end
