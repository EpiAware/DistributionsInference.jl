# InferenceAdapters x ConvolvedDistributions: the fit protocol
# (`parameter_rows`/`reconstruct_rows`) for a plain `Convolved` (a sum of
# independent components), `Difference` (`X - Y`) and `Compound` (a sum of a
# random number of terms).
#
# The components' own rows are the convolution's rows. Each component's row
# names are prefixed by its position so that two components of the same family
# stay distinct: `c1`, `c2`, ... for a `Convolved`, `x`, `y` for a
# `Difference`, and `count`, `summand` for a `Compound` (for example `c1.alpha`
# and `c2.lambda`). A component that is
# itself a convolution nests the prefixes (`c1.x.mu`). `reconstruct_rows` slices
# the flat vector back into the components, rebuilds each, and builds the
# convolution again with the same solver method.
#
# A component that carries a share tag (a `ComposedDistributions.Shared` leaf)
# is one parameter set wherever the tag occurs, across every nesting level:
# its rows are named by the tag (`inc.mu`) and reported once, at the first
# occurrence, and `reconstruct_rows` builds it once and puts the same law back
# in every position. `convolved(gt, difference(inc, inc))` with
# `inc = shared(:inc, LogNormal(...))` therefore estimates the generation time
# and one incubation period.
#
# A component that has no `parameter_rows` method is an error that names the
# component.
module InferenceAdaptersConvolvedDistributionsExt

using ConvolvedDistributions: ConvolvedDistributions, Compound, Convolved,
    Difference, compound, convolved, difference
using InferenceAdapters: InferenceAdapters, _kind, _share_tag
import InferenceAdapters: _flat_length, _is_law, _one_pass,
    estimated_rows, extra_logprior, extra_prior_state, model_priors,
    parameter_rows, reconstruct_rows

# An uncertain delay is a layer around its template. Its unknown parameters move
# the delay and not the chance of an event.
ConvolvedDistributions.get_dist(d::InferenceAdapters.Uncertain) = d.template
ConvolvedDistributions.density_breaks(d::InferenceAdapters.Uncertain) =
    ConvolvedDistributions.density_breaks(d.template)
ConvolvedDistributions.occurrence_probability(d::InferenceAdapters.Uncertain) =
    ConvolvedDistributions.occurrence_probability(d.template)

const _Convolution = Union{Convolved, Difference, Compound}

InferenceAdapters._has_own_rows(::_Convolution) = false
_one_pass(::Union{Convolved, Compound}) = true

# The `(key, component)` pairs of a convolution, in order (row naming only).
function _children(d::Convolved)
    return [(Symbol(:c, i), c) for (i, c) in enumerate(d.components)]
end
_children(d::Difference) = [(:x, d.x), (:y, d.y)]
_children(d::Compound) = [(:count, d.count), (:summand, d.summand)]

# Build the convolution again from rebuilt components, with the same solver.
_assemble(d::Convolved, parts::Tuple) = convolved(parts; method = d.method)
function _assemble(d::Difference, parts::Tuple)
    return difference(parts[1], parts[2]; method = d.method)
end
function _assemble(d::Compound, parts::Tuple)
    return compound(parts[1], parts[2]; method = d.method)
end

_join(::Nothing, key::Symbol) = key
_join(path::Symbol, key::Symbol) = Symbol(path, ".", key)

function _named_rows(prefix::Symbol, rows)
    return [
        merge(row, (; name = Symbol(prefix, ".", row.name))) for row in rows
    ]
end

# `rows_of` is `parameter_rows` or `estimated_rows`: a component decides which
# of its own rows are estimated, since a pooled parameter has no prior of its
# own.
function _collect!(rows, seen, rows_of, d::_Convolution, path)
    for (key, component) in _children(d)
        _collect!(rows, seen, rows_of, component, _join(path, key))
    end
    return rows
end

function _collect!(rows, seen, rows_of, leaf, path)
    tag = _share_tag(leaf)
    if tag === nothing
        append!(rows, _named_rows(path, rows_of(leaf)))
    elseif haskey(seen, tag)
        _same_law(seen[tag], leaf) || _throw_shared_tag(tag)
    else
        seen[tag] = leaf
        append!(rows, _named_rows(tag, rows_of(leaf)))
    end
    return rows
end

function _rows(rows_of, d::_Convolution)
    return _collect!(NamedTuple[], Dict{Symbol, Any}(), rows_of, d, nothing)
end
parameter_rows(d::_Convolution) = _rows(parameter_rows, d)
estimated_rows(d::_Convolution) = _rows(estimated_rows, d)
InferenceAdapters.named_rows(d::_Convolution) =
    _rows(InferenceAdapters._named_rows_of_part, d)
function model_priors(d::_Convolution)
    named(part) = [(; name) for name in model_priors(part)]
    return Symbol[row.name for row in _rows(named, d)]
end

# One tag is one parameter set, so every component that carries it has to be the
# same law.
function _same_law(a, b)
    return a === b || (
        typeof(a) === typeof(b) &&
            collect(parameter_rows(a)) == collect(parameter_rows(b))
    )
end

@noinline function _throw_shared_tag(tag)
    throw(
        ArgumentError(
            "the shared tag `$tag` is on two different distributions; use " *
                "one tag for each"
        )
    )
end

_components(d::Convolved) = d.components
_components(d::Difference) = (d.x, d.y)
_components(d::Compound) = (d.count, d.summand)

# Every component that is not itself a convolution, in the order `_collect!`
# visits them.
_leaves(d::_Convolution) = _leaves(_components(d))
_leaves(::Tuple{}) = ()
function _leaves(components::Tuple)
    return (_leaves(first(components))..., _leaves(Base.tail(components))...)
end
_leaves(leaf) = (leaf,)

# The slice of the flat vector each leaf takes, as its offset, its length and
# whether it is the first with its share tag. A repeated tag takes the slice of
# its first occurrence, so the same law is rebuilt in every position. This runs
# for every score, so it works on tuples of integers and builds no rows.
_plan(d::_Convolution) = _plan(_leaves(d))
function _plan(leaves::Tuple{Vararg{Any, N}}) where {N}
    counts = map(_flat_length, leaves)
    tags = map(_share_tag, leaves)
    owners = ntuple(k -> _owner(tags, k), Val(N))
    return ntuple(Val(N)) do k
        offset = 0
        for j in 1:(owners[k] - 1)
            owners[j] == j && (offset += counts[j])
        end
        (offset, counts[k], owners[k] == k)
    end
end
function _owner(tags, k)
    tags[k] === nothing && return k
    for j in 1:(k - 1)
        tags[j] === tags[k] && return j
    end
    return k
end

_flat_length(d::_Convolution) = _planned_length(_plan(d))
function _planned_length(plan)
    n = 0
    for (_, count, is_first) in plan
        is_first && (n += count)
    end
    return n
end

function _rebuild(d::_Convolution, x, plan, k)
    parts, k = _rebuild_all(_components(d), x, plan, k)
    return _assemble(d, parts), k
end

_rebuild_all(::Tuple{}, x, plan, k) = ((), k)
function _rebuild_all(components::Tuple, x, plan, k)
    first_part, k = _rebuild(first(components), x, plan, k)
    rest, k = _rebuild_all(Base.tail(components), x, plan, k)
    return ((first_part, rest...), k)
end

function _rebuild(leaf, x, plan, k)
    offset, n, _ = plan[k]
    return reconstruct_rows(leaf, view(x, (offset + 1):(offset + n))), k + 1
end

function reconstruct_rows(d::_Convolution, x::AbstractVector)
    plan = _plan(d)
    expected = _planned_length(plan)
    expected == length(x) || throw(
        DimensionMismatch(
            "flat vector has length $(length(x)) but $(_kind(d)) " *
                "estimates $expected parameter(s)"
        )
    )
    rebuilt, _ = _rebuild(d, x, plan, 1)
    return rebuilt
end

_is_law(d::_Convolution) = all(_is_law, _leaves(d))

# The extra prior of each component, scored on its own slice of the flat vector.
# A repeated share tag is one parameter set, so it is scored once.
extra_prior_state(d::_Convolution) = map(extra_prior_state, _leaves(d))
function extra_logprior(
        d::_Convolution, reconstructed, x::AbstractVector, states
    )
    return _extra_sum(_leaves(d), _leaves(reconstructed), x, states, _plan(d))
end

_extra_sum(::Tuple{}, rebuilt, x, states, plan) = zero(float(eltype(x)))
function _extra_sum(leaves, rebuilt, x, states, plan)
    rest = _extra_sum(
        Base.tail(leaves), Base.tail(rebuilt), x, Base.tail(states),
        Base.tail(plan)
    )
    offset, n, is_first = first(plan)
    is_first || return rest
    slice = view(x, (offset + 1):(offset + n))
    return rest + extra_logprior(
        first(leaves), first(rebuilt), slice, first(states)
    )
end

end # module InferenceAdaptersConvolvedDistributionsExt
