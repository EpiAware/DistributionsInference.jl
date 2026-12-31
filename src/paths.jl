# The names by which a user points at a value: `place.σ`, `age["Old"]`,
# `age["Old"] & sex["M"]` and `log(x)`. A path is a tuple of steps, and a step
# is a `Symbol`, a `Level`, a `Cell` or, for a call, its text.

@doc "

One level of a term, as `age[\"Old\"]` in a path.

# Fields
- `name`: the term.
- `level`: the level, compared with `isequal`.
"
struct Level
    name::Symbol
    level::Any
end

@doc "

An interaction of terms, as `age[\"Old\"] & sex[\"M\"]` in a path.

# Fields
- `parts`: its terms, each a `Symbol`, a [`Level`](@ref) or the text of a call.
  Their order does not matter.
"
struct Cell
    parts::Vector{Any}
end
const _Step = Union{Symbol, Level, Cell}

Base.show(io::IO, s::Level) = print(io, s.name, "[", repr(s.level), "]")
Base.show(io::IO, s::Cell) = join(io, s.parts, " & ")
_path_text(path) = join(path, ".")

# The path for what a pair has on its left. In a tuple, what is not a name is a
# level of the name before it, as in `(:age, \"Old\")`.
_path(step::Union{_Step, String}) = (step,)
function _path(steps::Tuple)
    path = Any[]
    for step in steps
        if step isa _Step || step isa String && isempty(path)
            push!(path, step)
        else
            path[end] = Level(path[end], step)
        end
    end
    return Tuple(path)
end

# Whether what a user wrote means a value: each step the same, or a term without
# its level.
_means(written::Tuple, path::Tuple) = length(written) == length(path) &&
    all(splat(_step_means), zip(written, path)) ||
    any(_has_call, written) && any(_has_call, path) &&
    _path_text(written) == _path_text(path)
# `place.log(x)` is written as one text, since only the names of an object tell
# whether its dot is part of the call, as in `Base.log(x)`.
_has_call(step) = step isa String
_has_call(step::Cell) = any(_has_call, step.parts)
_step_means(a, b) = isequal(a, b)
_step_means(a::Symbol, b::Level) = a === b.name
_step_means(a::Level, b::Level) =
    a.name === b.name && isequal(a.level, b.level)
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

@doc "

The path of each value of a row, as a user writes it.

`value_paths(obj, row)` returns a vector with an entry for each value of `row`,
one of the [`named_rows`](@ref) of `obj`.
An entry is a tuple of names, [`Level`](@ref)s and [`Cell`](@ref)s, or a vector
of such tuples for a value that has several, with the one to print first.
The default splits the name of the row at its dots, and takes a level from its
`labels` for each value of an array, unless they are `together`.
Add a method where one row holds several terms.

# Arguments
- `obj`: the fittable object.
- `row`: one of its rows.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: value_paths

row = (name = Symbol(\"place.effect\"), value = zeros(2), prior = Normal(),
    support = (-Inf, Inf), labels = [\"North\", \"South\"])
value_paths(nothing, row)

# output

2-element Vector{Tuple{Symbol, InferenceAdapters.Level}}:
 (:place, effect[\"North\"])
 (:place, effect[\"South\"])
```
"
function value_paths(obj, row)
    path = _row_path(row)
    # Values with one prior between them have one name between them too.
    row.value isa AbstractArray && !_is_together_row(row) || return [path]
    labels = something(_labels_of(row), CartesianIndices(row.value))
    return [
        (Base.front(path)..., Level(last(path), _index(label)))
            for label in vec(collect(labels))
    ]
end
_row_path(row) = Tuple(Symbol.(split(string(row.name), ".")))
_index(label) = label
_index(i::CartesianIndex{1}) = i[1]
_all_paths(entry::Tuple) = (entry,)
_all_paths(entry) = entry
_shown_path(entry) = first(_all_paths(entry))
# The code for a path.
function _as_written(path)
    any(step -> step isa String, path) && return repr(_path_text(path))
    steps = mapreduce(_step_code_of, vcat, path; init = String[])
    return length(steps) == 1 ? only(steps) : "($(join(steps, ", ")))"
end
_step_code_of(step) = [repr(step)]
# A `Symbol` after a name is another name, and not a level.
_step_code_of(step::Level) = step.level isa Symbol ? [_whole_code(step)] :
    [repr(step.name), repr(step.level)]
_step_code_of(step::Cell) =
    ["Cell([$(join(map(_whole_code, step.parts), ", "))])"]
_whole_code(step) = repr(step)
_whole_code(step::Level) = "Level($(repr(step.name)), $(repr(step.level)))"

@doc "

A distribution that a line of [`@uncertain`](@ref) gives with `=`.

`onset = Gamma(2.0, 1.0)` is `(:onset,) => Known(Gamma(2.0, 1.0))` and
`onset ~ Gamma(2.0, 1.0)` is `(:onset,) => Gamma(2.0, 1.0)`.
A type with places for whole distributions needs to tell the two apart in its
method of [`uncertain`](@ref); for a parameter the first is an error.

# Fields
- `value`: the distribution.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, uncertain

struct Pathway end
InferenceAdapters.uncertain(::Pathway, lines::Pair...) = lines
@uncertain Pathway() begin
    onset = Gamma(2.0, 1.0)
    share ~ Beta(3.0, 7.0)
end

# output

((:onset,) => Gamma(2.0, 1.0), (:share,) => Beta(3.0, 7.0))
```
"
struct Known{D}
    value::D
end
Base.show(io::IO, x::Known) = show(io, x.value)
_known(x) = Known(x)
_known(x::Union{Real, AbstractArray{<:Real}}) = x
_known(x::NamedTuple) = map(_known, x)

@doc "

What to add to the error for a path that an object does not have, or that
cannot be set.

`path_hint(obj, path)` returns a sentence, or `\"\"` for none.
Add a method to say why, such as that the other levels of a term are compared
with the one that was asked for.

# Arguments
- `obj`: the fittable object.
- `path`: the path that was not found.

# Examples
```jldoctest
using InferenceAdapters, Distributions

InferenceAdapters.path_hint(Gamma(2.0, 1.0), (:shape,))

# output

\"\"
```
"
path_hint(obj, path) = ""
