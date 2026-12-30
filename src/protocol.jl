# The fit protocol: the public surface a fittable object implements so the
# log-density engine (`engine.jl`) can assemble and evaluate a posterior over
# its estimated parameters. A row whose `prior` is not `nothing` is estimated;
# the engine's flat vector spans exactly those rows, in `parameter_rows` order.
#
# A downstream package opts in by extending `parameter_rows`/`reconstruct_rows`
# on its own type; InferenceAdapters need not be loaded at that end.

@doc "

The parameter rows of a fittable object.

`parameter_rows(obj)` returns an iterable of rows, one per parameter of `obj`,
each a `NamedTuple` with fields:

- `name`: a `Symbol` identifying the parameter (a dotted path for a nested
  parameter, e.g. `Symbol(\"onset.shape\")`).
- `value`: the parameter's current value, a number or an array of any shape.
- `prior`: the attached prior if the parameter is estimated, or `nothing` if it
  is fixed at `value`. A number takes a univariate distribution. An array takes
  a univariate one too, as the prior of every element, an array of them with one
  for each element, or one distribution over the whole array, of the same size,
  such as an `MvNormal`. One of a type of your own needs a method of
  [`prior_limits`](@ref).
- `support`: the `(lower, upper)` bounds of the parameter's admissible domain,
  or of every element of an array. It is `nothing` when they are not known.
  An estimated value outside them scores `-Inf`.

An array takes one entry of the flat vector per element, in column-major
order.

A row can also have `labels`, an array that says what each element of `value`
is, such as the names of coefficients.
A fitted law keeps them, and [`uncertain`](@ref) refuses to give it to a row
with other labels, or with the same ones in another order.
Give them where the same name can stand for other things in another object.

Where your type picks a prior itself, and the user did not choose it, add
`default = true` to the row.
[`priors`](@ref) then marks it as a default, and otherwise shows it as chosen.

A parameter estimated under an object-dependent prior (e.g. a hierarchical
population term whose log-density depends on other reconstructed parameters,
not on `value` alone) also carries `prior = nothing` at the row level — the
same as a fixed parameter — and is scored instead through
[`extra_logprior`](@ref). A type with such rows must give its own
[`estimated_rows`](@ref) method, because the default treats `prior === nothing`
as fixed.

Every fittable object implements this with its own method;
[`estimated_rows`](@ref) and [`to_logdensity`](@ref) are built on it. A bare
`AbstractVector` of already-built rows is its own `parameter_rows`, so a literal
row list can stand in for a fittable object without a wrapping type.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using InferenceAdapters, Distributions

rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
        support = (0.0, Inf)),
    (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf))]
parameter_rows(rows) === rows

# output

true
```

One prior for every element of an array, and a prior for each:

```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: logdensity, to_logdensity

score(prior) = logdensity(
    to_logdensity(
        [(name = :effects, value = zeros(2), prior = prior,
            support = (-Inf, Inf))], nothing; loglik = (law, data) -> 0.0
    ), [0.5, -0.5]
)
each = [Normal(0, 1), Normal(0, 2)]
round.((score(Normal(0, 1)), score(each)); digits = 3)

# output

(-2.088, -2.687)
```

# See also
- [`estimated_rows`](@ref): the subset with an attached prior.
- [`reconstruct_rows`](@ref): the companion hook, flat vector -> concrete
  object.
"
function parameter_rows(obj)
    inner = _inner(obj)
    inner === nothing || return parameter_rows(inner)
    return _is_family(obj) ? _family_rows(obj) : _throw_no_rows(obj)
end

function _maker_text(T)
    names = isstructtype(T) ? join(fieldnames(T), ", ") : "a, b"
    return "(; $names) -> $(nameof(T))($names)"
end
@noinline function _throw_no_rows(obj)
    obj isa Type && !(obj <: Distributions.Distribution) && throw(
        ArgumentError(
            "`$(nameof(obj))` is not a distribution. Give a function that " *
                "makes one from named arguments, as in " *
                "`$(_maker_text(obj))`"
        )
    )
    obj isa Type && throw(
        ArgumentError(
            "give a distribution and not its type: `$(nameof(obj))` needs " *
                "its parameters, as in `Gamma(2.0, 1.0)`"
        )
    )
    empty = _not_given(obj)
    isempty(empty) || throw(
        ArgumentError(
            "$(_kind(obj)) has no value yet for " *
                "$(join(empty, ", ", " and ")). Give each with `@uncertain`"
        )
    )
    throw(
        ArgumentError(
            "no `parameter_rows` method for $(_kind(obj)); implement the " *
                "fit protocol's `parameter_rows(obj)` for this type"
        )
    )
end

parameter_rows(rows::AbstractVector{<:NamedTuple}) = rows

# The law a wrapper holds when every parameter of the wrapper belongs to that
# law, such as a truncation or a censoring window, and `nothing` for any other
# object. The rows and the extra prior of a wrapper are those of this law, so a
# new wrapper adds a method here and one of `reconstruct_rows`.
_inner(::Any) = nothing

# Whether a law still has parameters with no value, as an `uncertain` one.
_is_unresolved(::Any) = false

@doc "

The estimated rows of a fittable object: those with a non-`nothing` `prior`.

`estimated_rows(obj)` filters [`parameter_rows`](@ref)`(obj)` to the rows whose
`prior` field is set, in the same order. These are the free parameters the
engine estimates; a fixed row (`prior === nothing`) is excluded.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using InferenceAdapters, Distributions

rows = [(name = :shape, value = 2.0, prior = LogNormal(0.0, 0.2),
        support = (0.0, Inf)),
    (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf))]
length(InferenceAdapters.estimated_rows(rows))

# output

1
```

# See also
- [`parameter_rows`](@ref): the full row inventory this filters.
"
function estimated_rows(obj)
    inner = _inner(obj)
    inner === nothing || return estimated_rows(inner)
    # Not `filter` on a copy of the rows: there Enzyme reverse can lose the
    # derivative of a number inside a prior, without an error.
    return [row for row in parameter_rows(obj) if row.prior !== nothing]
end

# The length of the flat vector of `obj`: one entry for each estimated number
# and for each element of an estimated array.
# `ComposedDistributions.flat_dimension` counts its own layout, which may differ
# from this one.
# A convolution counts its components for every score, where building rows would
# be slow and stop Enzyme, so the types it often holds have their own methods.
function _flat_length(obj)
    inner = _inner(obj)
    inner === nothing || return _flat_length(inner)
    _is_standard(typeof(obj)) && return _n_estimable(obj)
    return sum(_row_length, estimated_rows(obj); init = 0)
end

# A law of Distributions itself, whose rows cannot be a method of the user's.
@generated function _is_standard(::Type{D}) where {D}
    return D <: Distributions.UnivariateDistribution &&
        parentmodule(D) === Distributions
end

_row_size(row) = row.value isa AbstractArray ? size(row.value) : ()
_row_length(row) = prod(_row_size(row))

# Where each row sits in the flat vector: an index for a number, a range for an
# array.
function _row_slots(rows)
    slots = Union{Int, UnitRange{Int}}[]
    n = 0
    for row in rows
        len = _row_length(row)
        push!(slots, row.value isa AbstractArray ? ((n + 1):(n + len)) : n + 1)
        n += len
    end
    return slots
end

# One row's value read from the flat vector, in the row's own shape, and
# written back to it.
_read_slot(x, i::Int, ::Tuple{}) = x[i]
_read_slot(x, r::UnitRange, ::Tuple{Int}) = x[r]
_read_slot(x, r::UnitRange, dims::Dims) = reshape(x[r], dims)
_write_slot!(x, i::Int, value) = (x[i] = value; x)
_write_slot!(x, r::UnitRange, value) = copyto!(x, first(r), value, 1, length(r))

# The flat vector of a collection of row values: a number or an array for each.
# It is made at its final size and filled, as `vcat` has no gradient under
# ReverseDiff or Enzyme for some mixes of numbers and arrays, and none under
# Mooncake for many numbers.
function _flatten(values)
    isempty(values) && return Float64[]
    T = mapreduce(v -> _number_type(typeof(v)), promote_type, values)
    flat = Vector{T}(undef, sum(length, values))
    n = 0
    for value in values
        n = _fill_row!(flat, n, value)
    end
    return flat
end
_flatten(::Tuple{}) = Float64[]

# Each row of a tuple has a line of its own, so that the types of the rows are
# known. A recursion over them takes minutes to compile for a hundred rows.
@generated function _flatten(values::Tuple)
    rows = 1:fieldcount(values)
    numbers = [:(_number_type($V)) for V in unique(fieldtypes(values))]
    sizes = [:(length(values[$i])) for i in rows]
    fills = [:(n = _fill_row!(flat, n, values[$i])) for i in rows]
    return quote
        flat = _new_vector(promote_type($(numbers...)), +($(sizes...)))
        n = 0
        $(fills...)
        return flat
    end
end

# Enzyme forward can crash Julia where the compiler knows the length of a new
# array, as the garbage collector then sees its shadow before that is set up.
# This can go when Enzyme sets the shadow up first.
@noinline _new_vector(::Type{T}, n) where {T} = Vector{T}(undef, n)

_number_type(::Type{T}) where {T <: Real} = T
_number_type(::Type{A}) where {A <: AbstractArray} = eltype(A)

@inline _fill_row!(flat, n, value::Real) = (flat[n + 1] = value; n + 1)
@inline function _fill_row!(flat, n, value::AbstractArray)
    for (i, v) in enumerate(value)
        flat[n + i] = v
    end
    return n + length(value)
end

@doc "

Reconstruct a concrete fittable object from an estimated flat parameter
vector.

`reconstruct_rows(obj, x)` returns a new object of the same kind as `obj` with
each estimated parameter (an [`estimated_rows`](@ref)`(obj)` row, in
[`parameter_rows`](@ref) order) taken from `x`, and every fixed parameter held
at its value in `obj`. `x` has one entry for each estimated number and for each
element of an estimated array. It is empty when `obj` estimates nothing, in
which case `reconstruct_rows(obj, x) == obj`.

This is the companion hook every fittable object implements with its own
method, alongside [`parameter_rows`](@ref). An object with no method here is
rebuilt if it is a univariate law whose parameter ranges are known.
The engine's [`logdensity`](@ref) calls it once per evaluation to score the
observations against the object collapsed at `x`.

An estimated field's type must stay generic (e.g. `shape::S`, not
`shape::Float64`): a gradient-based sampler threads a tracer number (a
`ForwardDiff.Dual`, a `ReverseDiff.TrackedReal`, ...) through `x`, and a
concrete field rejects it with an opaque `MethodError` from inside `obj`'s own
constructor. Both call sites (`logdensity` and the `DynamicPPL` extension's
turing model) guard this ahead of time with a named `ArgumentError` instead.
A `Union`-typed field (e.g. `Union{Float64, Missing}`) passes that guard but
cannot hold a tracer either.

# Arguments
- `obj`: the fittable object whose structure is rebuilt.
- `x`: an estimated flat vector with one entry per estimated value.

# Examples
```jldoctest
using InferenceAdapters, Distributions

struct DemoLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::DemoLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(d::DemoLeaf, x::AbstractVector)
    return DemoLeaf(x[1], d.scale)
end

rebuilt = InferenceAdapters.reconstruct_rows(DemoLeaf(2.0, 1.0), [3.5])
(rebuilt.shape, rebuilt.scale)

# output

(3.5, 1.0)
```

# See also
- [`parameter_rows`](@ref): the row inventory whose order fixes `x`'s layout.
- [`to_logdensity`](@ref): the engine assembler built on
  `reconstruct_rows`.
"
function reconstruct_rows(obj, x::AbstractVector)
    _is_family(obj) && return _rebuild_family(obj, x)
    return _throw_no_reconstruct(obj)
end

# What a fit gives back. A model that is a function comes back as that model.
_with_numbers(obj, x) = reconstruct_rows(obj, x)

@noinline function _throw_no_reconstruct(obj)
    throw(
        ArgumentError(
            "no `reconstruct_rows` method for $(_kind(obj)); implement the " *
                "fit protocol's `reconstruct_rows(obj, x::AbstractVector)` " *
                "for this type"
        )
    )
end

# A row vector is its own minimal fittable object: the estimated rows take their
# values from `x`, in row order, and the fixed rows are unchanged.
function reconstruct_rows(
        rows::AbstractVector{<:NamedTuple}, x::AbstractVector
    )
    estimated = findall(row -> row.prior !== nothing, rows)
    n = sum(i -> _row_length(rows[i]), estimated; init = 0)
    length(x) == n || throw(
        DimensionMismatch(
            "flat vector has length $(length(x)) but $(length(rows)) row(s) " *
                "carry $n estimated parameter(s)"
        )
    )
    n == 0 && return collect(rows)
    slot = Dict(zip(estimated, _row_slots(rows[estimated])))
    T = float(eltype(x))
    return map(eachindex(rows)) do i
        row = rows[i]
        value = haskey(slot, i) ? _read_slot(x, slot[i], _row_size(row)) :
            row.value
        return merge(row, (; value = _with_eltype(T, value)))
    end
end

_with_eltype(::Type{T}, value::Real) where {T} = convert(T, value)
_with_eltype(::Type{T}, value::AbstractArray) where {T} =
    convert(AbstractArray{T}, value)

# The concrete-field-under-AD guard, run just before `reconstruct_rows` at
# both call sites so a concretely-typed estimated field fails legibly rather
# than as an opaque `MethodError` from inside the AD backend.

# A structured tracer type (a `ForwardDiff.Dual`, a `ReverseDiff.TrackedReal`,
# ...) is recognised by having fields of its own, so no AD package is
# hardcoded here. A plain scalar converts into any concrete `Real` field
# regardless, so it never trips the guard.
_is_plain_scalar(::Type{T}) where {T} = isconcretetype(T) && fieldcount(T) == 0

@noinline function _throw_concrete_field_error(objtype, name, declared, xi_type)
    throw(
        ArgumentError(
            "reconstruct_rows(::$objtype, x) would assign estimated " *
                "parameter " *
                "`$name` into a field concretely typed $declared, which " *
                "cannot hold a value of type $xi_type; leave the field " *
                "generically typed (e.g. `$name::S`) so gradient dual " *
                "numbers can flow through it"
        )
    )
end

@doc "

The estimated rows whose own struct field is concretely typed, precomputed
once.

`_concrete_field_candidates(objtype, rows)` walks the estimated `rows`
[`to_logdensity`](@ref) already derived at construction and keeps
the `(index, name, declared_type)` triples the concrete-field-under-AD guard
 must check: `index` into the estimated flat vector, `name` the row's
own struct field, `declared_type` that field's concrete type. A row with a
dotted `name` (a nested structure this generic check does not introspect) or
a non-concrete declared type is dropped, so a properly generic object gets an
empty list and [`logdensity`](@ref)'s per-evaluation guard is a single
`isempty` check.
"
function _concrete_field_candidates(objtype, rows)
    wrapper = objtype.name.wrapper
    out = Tuple{Int, Symbol, DataType}[]
    for (slot, row) in zip(_row_slots(rows), rows)
        name = row.name
        hasfield(objtype, name) || continue
        declared = fieldtype(wrapper, name)
        isconcretetype(declared) || continue
        push!(out, (first(slot), name, declared))
    end
    return out
end

# A row vector stores its parameters in the rows, so a row named after one of
# `Vector`'s own fields (`:size`, `:ref`) must not match it.
function _concrete_field_candidates(::Type{<:AbstractVector}, rows)
    return Tuple{Int, Symbol, DataType}[]
end

# Checked per element of `x`, not `x`'s container `eltype`: the `DynamicPPL`
# turing model threads values through an abstractly-typed `Vector{Real}`, so
# only each element's own runtime type distinguishes a `Float64` draw from a
# `Dual` one.
function _check_generic_fields(objtype, candidates, x::AbstractVector)
    isempty(candidates) && return nothing
    for (i, name, declared) in candidates
        xi_type = typeof(x[i])
        _is_plain_scalar(xi_type) && continue
        xi_type <: declared ||
            _throw_concrete_field_error(objtype, name, declared, xi_type)
    end
    return nothing
end

@doc "

Structure-dependent state [`extra_logprior`](@ref) needs, computed once.

`extra_prior_state(obj)` runs once, when [`to_logdensity`](@ref)
assembles a [`FitLogDensity`](@ref), and the result is threaded into every
[`extra_logprior`](@ref) call for that `obj`. The default returns `nothing`,
which suits most fittable objects since [`extra_logprior`](@ref)'s default is
a constant `0.0`.

Override this alongside [`extra_logprior`](@ref) when computing the extra term
needs a walk of `obj`'s own structure (e.g. finding which rows carry an
object-dependent prior). That walk depends only on `obj`, never on the flat
vector, so paying it here turns a per-evaluation cost into a one-off.

# Arguments
- `obj`: the template fittable object.

# Examples
```jldoctest
using InferenceAdapters

struct ToyLeaf
    shape::Float64
    scale::Float64
end

InferenceAdapters.extra_prior_state(ToyLeaf(2.0, 1.0)) === nothing

# output

true
```

# See also
- [`extra_logprior`](@ref): consumes this state.
- [`to_logdensity`](@ref): computes it once, at construction.
"
function extra_prior_state(obj)
    inner = _inner(obj)
    return inner === nothing ? nothing : extra_prior_state(inner)
end

@doc "

Additional log-prior mass that depends on the reconstructed object.

`extra_logprior(obj, reconstructed, x, state)` is the neutral extension point
for a prior term that cannot be scored per-row against `x` alone — a
hierarchical population term is the motivating case, where a pooled member's
log-density depends on the (reconstructed) population hyperparameters, not
just on its own flat coordinate. The default returns `0.0`: most fittable
objects need no such term, since an ordinary per-parameter prior is already
scored from [`parameter_rows`](@ref)`(obj)`'s `prior` column in the engine's
[`logdensity`](@ref). A type with an object-dependent prior overrides this
with its own method and gives the corresponding row(s) `prior = nothing` (see
[`parameter_rows`](@ref)).

# Arguments
- `obj`: the template fittable object.
- `reconstructed`: `obj` rebuilt at `x` (i.e. [`reconstruct_rows`](@ref)`(obj,
  x)`), the object the extra term is scored against.
- `x`: the estimated flat parameter vector `reconstructed` was built from.
- `state`: [`extra_prior_state`](@ref)`(obj)`, computed once at construction.

# Examples
```jldoctest
using InferenceAdapters, Distributions

struct PooledPair
    a::Float64
    b::Float64
    mu::Float64
end

function InferenceAdapters.parameter_rows(p::PooledPair)
    return [(name = :mu, value = p.mu, prior = Normal(0.0, 1.0),
            support = (-Inf, Inf)),
        (name = :a, value = p.a, prior = nothing, support = (-Inf, Inf)),
        (name = :b, value = p.b, prior = nothing, support = (-Inf, Inf))]
end

function InferenceAdapters.reconstruct_rows(
        p::PooledPair, x::AbstractVector
    )
    return PooledPair(p.a, p.b, x[1])
end

# a and b share the population Normal(mu, 1): an object-dependent prior,
# scored here rather than per row.
function InferenceAdapters.extra_logprior(p::PooledPair, r, x, ::Any)
    return logpdf(Normal(r.mu, 1.0), r.a) + logpdf(Normal(r.mu, 1.0), r.b)
end

round(InferenceAdapters.extra_logprior(
    PooledPair(0.2, -0.1, 0.0), PooledPair(0.2, -0.1, 0.5), [0.5], nothing);
    digits = 6)

# output

-2.062877
```

# See also
- [`logdensity`](@ref): adds this term after the per-row priors.
- [`parameter_rows`](@ref): the row schema this keeps to four fields.
- [`extra_prior_state`](@ref): precomputed once, threaded in as `state`.
"
function extra_logprior(obj, reconstructed, x, state)
    inner = _inner(obj)
    inner === nothing && return 0.0
    return extra_logprior(inner, _inner(reconstructed), x, state)
end

@doc "

The estimated parameters whose prior is part of the model.

`model_priors(obj)` returns their names, as a vector of `Symbol`s.
The effects of a group and the steps of a random walk are such parameters: their
prior says how they vary, and the likelihood alone cannot place them.
[`to_logdensity`](@ref) refuses to leave the priors out for an object with any.
[`priors`](@ref) does not list them and [`uncertain`](@ref) does not change
them, unless their row has `default = false`, which says that the user chose the
prior.

An object which has not said is taken as having none, so a type with such
parameters needs a method of its own.
The exception is a type with a method of [`extra_logprior`](@ref).
Its answer is the estimated rows with no prior of their own, or all of them if
each has one, because that term may be part of the model.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: model_priors

# Daily changes with a spread that is fitted.
struct Walk
    spread::Float64
    steps::Vector{Float64}
end
InferenceAdapters.parameter_rows(w::Walk) = [
    (name = :spread, value = w.spread, prior = LogNormal(-1.0, 1.0),
        support = (0.0, Inf)),
    (name = :steps, value = w.steps, prior = Normal(), support = (-Inf, Inf)),
]
InferenceAdapters.model_priors(::Walk) = [:steps]

model_priors(Walk(0.1, zeros(7))), model_priors(Gamma(2.0, 1.0))

# output

([:steps], Symbol[])
```

# See also
- [`parameter_rows`](@ref): the rows these names belong to.
- [`extra_logprior`](@ref): a prior that depends on other parameters.
"
function model_priors(obj)
    inner = _inner(obj)
    inner === nothing || return model_priors(inner)
    _has_extra_logprior(obj) || return Symbol[]
    rows = estimated_rows(obj)
    bare = [row.name for row in rows if row.prior === nothing]
    return isempty(bare) ? [row.name for row in rows] : bare
end

function _has_extra_logprior(obj)
    default = which(extra_logprior, NTuple{4, Any})
    found = methods(extra_logprior, Tuple{typeof(obj), Any, Any, Any})
    return any(!=(default), found)
end

# The tag a component carries when it is shared across positions of a larger
# distribution (a `ComposedDistributions.Shared` leaf), or `nothing` for an
# ordinary component. A convolution's codec reads it so that every occurrence of
# one tag is a single parameter set. `src/composed.jl` adds the `Shared`
# method.
_share_tag(::Any) = nothing
