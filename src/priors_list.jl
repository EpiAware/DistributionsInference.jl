# Reading the priors and known values of an object.

@doc "

The unknowns of an object with their priors, and its known values.

[`priors`](@ref) makes one, and it prints a line for each value.
`p.place.σ` and `p.age[\"Old\"]` give one setting, a distribution or a number.

# Fields
- `entries`: the path and setting of each value, and how many values it is.
- `joint`: the joint priors with their names.
- `at`: the path of this within the whole, as `(:place,)` for `p.place`.
- `changes`: what Accessors has set, as pairs for [`uncertain`](@ref).
"
struct Priors
    entries::Vector{Any}
    joint::Vector{Any}
    at::Tuple
    changes::Vector{Any}
end
_entries(p::Priors) = getfield(p, :entries)

@doc "

List the unknowns of an object with their priors, and its known values.

`priors(obj)` only reads.
It prints a line for each value, `name ~ prior` for an unknown and
`name = value` for a known one, and each line can go into the block of
[`@uncertain`](@ref).
A prior of many different numbers prints as how many values it has instead.
A prior that nobody chose is marked as a default, and something that still has
to be given is marked as well.
Values that a model uses inside, such as the scaled effects of a group, are left
out.

`priors(obj).place.σ` is one setting.
With Accessors, `@set priors(obj).place.σ = law` gives a copy of `obj` with
another, as [`uncertain`](@ref) does.

# Arguments
- `obj`: a fittable object, or a named tuple of the parts of a model.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: priors, uncertain

delay = uncertain(LogNormal, :mu => Normal(1.5, 0.5); sigma = 0.4)
priors((; delay, seed = 10.0))

# output

delay.mu ~ Normal(1.5, 0.5)
delay.sigma = 0.4
seed = 10.0
```

# See also
- [`uncertain`](@ref): changes them.
"
function priors(obj)
    given, base = _given(obj), _unwrapped(obj)
    entries, inner = [], _inner_names(base, given.rows)
    for (row, settings, defaults) in
        zip(given.rows, given.settings, given.defaults)
        row.name in inner && continue
        paths = map(_shown_path, value_paths(base, row))
        n = length(settings)
        if n > 1 && allequal(settings) && _is_unnamed(row, paths)
            entry = _entry(_row_path(row), settings[1], all(defaults), n)
            push!(entries, entry)
            continue
        end
        for (path, setting, default) in zip(paths, settings, defaults)
            setting isa _Shared && continue
            push!(entries, _entry(path, setting, default))
        end
    end
    joint = [(; group.names, group.law) for group in given.shared]
    return Priors(entries, joint, (), [])
end
_entry(path, setting, default, n = 1) = (; path, setting, default, n)
# Whether the values of an array are only told apart by where they are.
_is_unnamed(row, paths) =
    _labels_of(row) === nothing && last(paths[1]) isa Level
priors(x::Real) = Priors([_entry((), x, false)], [], (), [])
function priors(parts::_Parts)
    listed = [
        _part_path(name, part) => _part_priors(part)
            for (name, part) in pairs(parts)
    ]
    entries = [
        merge(entry, (; path = (outer..., entry.path...)))
            for (outer, own) in listed for entry in _entries(own)
    ]
    joint = [
        merge(
            group, (; names = map(n -> _path_text((outer..., n)), group.names))
        )
            for (outer, own) in listed for group in getfield(own, :joint)
    ]
    return Priors(entries, joint, (), [])
end
_part_priors(part::Union{Real, Distributions.UnivariateDistribution}) =
    priors(part)
_part_priors(part) = _has_rows(part) ? priors(part) : Priors([], [], (), [])

function Base.show(io::IO, ::MIME"text/plain", p::Priors)
    lines = map(_entry_text, _entries(p))
    for (; names, law) in getfield(p, :joint)
        push!(lines, "($(join(names, ", "))) ~ $(_law_text(law))")
    end
    return print(io, isempty(lines) ? "no priors" : join(lines, "\n"))
end
function Base.show(io::IO, mime::MIME"text/plain", u::UncertainModel)
    print(io, u, " with\n")
    return show(io, mime, priors(u))
end
function _entry_text((; path, setting, default, n))
    notes = String[]
    default && push!(notes, "default")
    n > 1 && push!(notes, "$n values")
    setting === missing && push!(notes, "not given")
    text = setting === nothing || setting === missing ? _path_text(path) :
        _line_text(path, setting)
    return isempty(notes) ? text : "$text    # $(join(notes, ", "))"
end
function Base.show(io::IO, p::Priors)
    n = length(_entries(p)) +
        sum(group -> length(group.names), getfield(p, :joint); init = 0)
    return print(io, "priors of ", n, " value(s)")
end

Base.propertynames(p::Priors) =
    unique(_step_name(first(entry.path)) for entry in _entries(p))
_step_name(step) = step
_step_name(step::Level) = step.name
Base.getproperty(p::Priors, name::Symbol) = p[name]
# Within `p.age`, a level is given on its own.
function Base.getindex(p::Priors, step)
    entries, at = _entries(p), getfield(p, :at)
    name = isempty(at) ? nothing : last(at)
    named = any(e -> _step_means(name, first(e.path)), entries)
    named && (step = Level(name, step))
    found = filter(entry -> _starts_with(entry, step), entries)
    isempty(found) && throw(
        ArgumentError(
            "there is no `$(_path_text((at..., step)))`. There is: " *
                join((_path_text(entry.path) for entry in entries), ", ")
        )
    )
    entry = first(found)
    length(found) == 1 && length(entry.path) == 1 &&
        !(step isa Symbol && first(entry.path) isa Level) &&
        return entry.setting
    # A name on its own keeps the levels under it, to be asked for next.
    inside = [
        first(entry.path) isa Level && step isa Symbol ? entry :
            merge(entry, (; path = Base.tail(entry.path))) for entry in found
    ]
    named && (at = Base.front(at))
    return Priors(inside, [], (at..., step), [])
end
_starts_with(entry, step) = !isempty(entry.path) &&
    (isequal(step, first(entry.path)) || _step_means(step, first(entry.path)))

# What `set(priors(obj), path, setting)` asks for, as pairs for `uncertain`.
function _changed(p::Priors, step, setting)
    at = getfield(p, :at)
    new = setting isa Priors ? _changes_of(setting) : [(at..., step) => setting]
    return Priors(_entries(p), getfield(p, :joint), at, [_changes_of(p); new])
end
_changes_of(p::Priors) = getfield(p, :changes)
