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

# Where each value of a row is, by the paths a user writes, and the broader names
# that reach it. A package whose rows hold several terms adds a method.
value_paths(obj, row) = _own_paths(row)
broad_names(obj, row) = ()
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
    _joint_logprior(u.joint, x) +
    extra_logprior(u.obj, law, _with_held(u.held, x), state)
_kind(u::Uncertain) = _kind(u.obj)
_check_records(u::Uncertain, data::AbstractVector) = _check_records(u.obj, data)
_prepare_default_loglik_data(u::Uncertain, data) =
    _prepare_default_loglik_data(u.obj, data)
_concrete_field_candidates(::Type{<:Uncertain{O}}, rows) where {O} =
    _concrete_field_candidates(O, rows)
Base.show(io::IO, u::Uncertain) = print(io, u.obj)

# The rows an object can estimate, and the settings it starts with. A number is
# known, a distribution is a prior and `nothing` is scored by `extra_logprior`.
function _settings(obj)
    rows = collect(estimated_rows(obj))
    settings = map(rows) do row
        row.prior isa AbstractArray && return Vector{Any}(vec(row.prior))
        Vector{Any}(fill(row.prior, _row_length(row)))
    end
    return rows, settings, [fill(true, length(s)) for s in settings]
end
# The numbers of a plain distribution are known until they are given a prior.
function _settings(d::Distributions.UnivariateDistribution)
    rows = collect(parameter_rows(d))
    return rows, [Any[row.value] for row in rows], [[false] for _ in rows]
end
_settings(u::Uncertain) =
    u.seen.rows, map(copy, u.seen.settings), map(copy, u.seen.defaults)

function uncertain(obj, given...; named...)
    changes = _changes(given, named)
    return isempty(changes) ? _all_uncertain(obj) : _set(obj, changes)
end
# Nothing named: every value has the default for its range.
function _all_uncertain(obj)
    rows, settings, defaults = _settings(obj)
    for (row, setting, default) in zip(rows, settings, defaults), i in eachindex(setting)
        setting[i] isa Real || continue
        setting[i], default[i] = default_prior(row), true
    end
    return _build(obj, rows, settings, defaults, ())
end
# A family, with a prior or a number for each of its parameters.
function _set(D::Type{<:Distributions.Distribution}, changes)
    names = collect(param_names(D()))
    start = map(names) do name
        i = findlast(((path, _),) -> path == (name,), changes)
        i === nothing && throw(ArgumentError("`$(nameof(D))` needs a value or a prior for `$name`"))
        _starting_value(last(changes[i]))
    end
    return _set(D(start...), changes)
end
_starting_value(x::Real) = float(x)
_starting_value(d::Distributions.UnivariateDistribution) =
    (m = Distributions.mean(d); isfinite(m) ? m : Distributions.median(d))

# `path => setting` for each thing given. A named tuple is a group of paths.
_changes(given, named) = Tuple{Tuple, Any}[
    reduce(vcat, map(_one_change, collect(Any, given)); init = []);
    reduce(vcat, map(_one_change, collect(pairs(named))); init = [])
]
_one_change((path, x)::Pair) = x isa NamedTuple ?
    [((_path(path)..., inner...), y) for (key, value) in pairs(x) for (inner, y) in _one_change(key => value)] :
    [(_path(path), x)]
_one_change((names, law)::Pair{<:AbstractVector}) = [((_Together(names),), law)]
_one_change(law::Distributions.Distribution) = [((_Together(parameter_names(law)),), law)]
struct _Together
    names::Vector{Any}
end
Base.show(io::IO, t::_Together) = print(io, "(", join(t.names, ", "), ")")

function _set(obj, changes)
    rows, settings, defaults = _settings(obj)
    base = obj isa Uncertain ? obj.obj : obj
    joints = filter(((path, _),) -> path[1] isa _Together, changes)
    single = filter(((path, _),) -> !(path[1] isa _Together), changes)
    paths = [value_paths(base, row) for row in rows]
    broad = [broad_names(base, row) for row in rows]
    reach = map(single) do (written, _)
        [
            (r, i) for r in eachindex(rows) for i in eachindex(paths[r])
                if _means(written, paths[r][i]) || length(written) == 1 && any(((name, at),) -> name === written[1] && i in at, broad[r])
        ]
    end
    for ((written, _), found) in zip(single, reach)
        isempty(found) && _throw_no_path(base, written, paths)
    end
    # The widest first, so that the most specific is written last.
    order = sortperm(reach; by = length, rev = true)
    from = Dict{Tuple{Int, Int}, Int}()
    for k in order, at in reach[k]
        other = get(from, at, k)
        other != k && length(reach[other]) == length(reach[k]) &&
            _throw_tie(single[other][1], single[k][1], paths[at[1]][at[2]])
        from[at] = k
        settings[at[1]][at[2]] = single[k][2]
        defaults[at[1]][at[2]] = false
    end
    return _build(base, rows, settings, defaults, joints)
end
@noinline _throw_no_path(obj, written, paths) = throw(
    ArgumentError(
        "there is no `$(_path_text(written))` in $(_kind(obj)). There is: " *
            join(map(_path_text, Iterators.take(Iterators.flatten(paths), 20)), ", ")
    )
)
@noinline function _throw_tie(a, b, path)
    a, b, path = map(_path_text, (a, b, path))
    a == b && throw(ArgumentError("`$a` is given twice"))
    throw(
        ArgumentError(
            "`$a` and `$b` both set `$path`, and neither is more specific. " *
                "Write `$path` too"
        )
    )
end

# The rows of a fit: those with a prior, without the values that are known.
function _build(obj, rows, settings, defaults, joints)
    free = NamedTuple[]
    values, is_free = Float64[], Bool[]
    for (row, setting) in zip(rows, settings)
        unknown = [!(s isa Real) for s in setting]
        at = [s isa Real ? float(s) : float(v) for (s, v) in zip(setting, _as_vec(row.value))]
        append!(values, at)
        append!(is_free, unknown)
        any(unknown) && push!(free, _free_row(row, setting, at, unknown))
    end
    held = all(is_free) ? nothing : _HeldValues(Symbol[], values, findall(is_free))
    free = map(identity, free)
    seen = (; rows, settings, defaults)
    isempty(joints) && return Uncertain(obj, seen, free, held, ())
    laws = [_named_law(law, path[1]) for (path, law) in joints]
    covered = map(row -> any(l -> row.name in parameter_names(l), laws) ? merge(row, (; prior = nothing)) : row, free)
    return Uncertain(obj, seen, map(identity, covered), held, _locate(covered, laws))
end
_as_vec(v::Real) = [v]
_as_vec(v) = vec(v)
function _free_row(row, setting, at, unknown)
    row.value isa Real && return merge(row, (; value = at[1], prior = setting[1]))
    whole = all(unknown)
    one = allequal(setting[unknown]) && first(setting) isa Union{Nothing, Distributions.UnivariateDistribution}
    prior = one ? setting[findfirst(unknown)] : whole ? reshape(map(identity, setting), size(row.value)) : map(identity, setting[unknown])
    value = whole ? reshape(at, size(row.value)) : at[unknown]
    row = merge(row, (; value, prior))
    (whole || _labels_of(row) === nothing) && return row
    return merge(row, (; labels = vec(collect(row.labels))[unknown]))
end

# A law with the names that the user gave it.
struct _NamedLaw{D} <: Distributions.ContinuousMultivariateDistribution
    law::D
    names::Vector{Symbol}
end
Base.length(d::_NamedLaw) = length(d.law)
Distributions._logpdf(d::_NamedLaw, x::AbstractVector{<:Real}) = Distributions.logpdf(d.law, x)
parameter_names(d::_NamedLaw) = d.names
_named_law(law, together) = parameter_names(law) == together.names ? law :
    _NamedLaw(law, [Symbol(_path_text(_path(n))) for n in together.names])

# --- Named tuples of parts ----------------------------------------------------

const _Parts = NamedTuple{<:Any, <:Tuple{Any, Vararg}}
_prefixed(name, row) = merge(row, (; name = Symbol(name, ".", row.name)))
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
    for (row, setting, default) in zip(rows, settings, defaults)
        paths = value_paths(base, row)
        if length(setting) > 1 && _labels_of(row) === nothing && paths[1][end] isa Level && allequal(setting)
            whole = (paths[1][1:(end - 1)]..., paths[1][end].name)
            push!(entries, whole => (setting[1], length(setting))); push!(marks, all(default))
            continue
        end
        append!(entries, [p => s for (p, s) in zip(paths, setting)]); append!(marks, default)
    end
    joint = obj isa Uncertain ? Pair{Any, Any}[j.names => j.law for j in obj.joint] : Pair{Any, Any}[]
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
_part_priors(part) = part isa Distributions.Distribution || _has_rows(part) ? _priors(part) :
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
_all_uncertain(m::_Parts) = map(uncertain, m)
function _set(m::_Parts, changes)
    foreach(((path, _),) -> path[1] in keys(m) || throw(ArgumentError("there is no `$(path[1])` in the model. There is: $(join(keys(m), ", "))")), changes)
    return NamedTuple{keys(m)}(
        map(keys(m), values(m)) do k, part
            own = [path[2:end] => x for (path, x) in changes if path[1] === k]
            isempty(own) ? part : uncertain(part, own...)
        end
    )
end
