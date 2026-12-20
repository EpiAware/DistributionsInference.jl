# DistributionsInference x ConvolvedDistributions: the fit protocol
# (`parameter_rows`/`reconstruct_rows`) for a plain `Convolved` (a sum of
# independent components) and `Difference` (`X - Y`).
#
# The components' own rows are the convolution's rows. Each component's row
# names are prefixed by its position so that two components of the same family
# stay distinct: `c1`, `c2`, ... for a `Convolved`, and `x`, `y` for a
# `Difference` (for example `c1.alpha` and `c2.lambda`). A component that is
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
module DistributionsInferenceConvolvedDistributionsExt

using ConvolvedDistributions: ConvolvedDistributions, Convolved, Difference,
    convolved, difference
using DistributionsInference: DistributionsInference, estimated_rows, _share_tag
import DistributionsInference: parameter_rows, reconstruct_rows

const _Convolution = Union{Convolved, Difference}

# The `(key, component)` pairs of a convolution, in order (row naming only).
function _children(d::Convolved)
    return [(Symbol(:c, i), c) for (i, c) in enumerate(d.components)]
end
_children(d::Difference) = [(:x, d.x), (:y, d.y)]

# Build the convolution again from rebuilt components, with the same solver.
_assemble(d::Convolved, parts::Tuple) = convolved(parts; method = d.method)
function _assemble(d::Difference, parts::Tuple)
    return difference(parts[1], parts[2]; method = d.method)
end

_join(::Nothing, key::Symbol) = key
_join(path::Symbol, key::Symbol) = Symbol(path, ".", key)

function _named_rows(prefix::Symbol, component)
    return [
        merge(row, (; name = Symbol(prefix, ".", row.name)))
            for row in parameter_rows(component)
    ]
end

function _collect!(rows, seen, d::_Convolution, path)
    for (key, component) in _children(d)
        _collect!(rows, seen, component, _join(path, key))
    end
    return rows
end

function _collect!(rows, seen, leaf, path)
    tag = _share_tag(leaf)
    if tag === nothing
        append!(rows, _named_rows(path, leaf))
    elseif !(tag in seen)
        push!(seen, tag)
        append!(rows, _named_rows(tag, leaf))
    end
    return rows
end

function parameter_rows(d::_Convolution)
    return _collect!(NamedTuple[], Symbol[], d, nothing)
end

# Walk in the same order as `_collect!`, taking each leaf's slice of `x` the
# first time it is seen and reusing the rebuilt law for a repeated tag. The
# walk threads its state (the position in `x`, and the laws rebuilt so far
# keyed by tag in a `NamedTuple`) through tuples, never a `Vector` of mixed
# components or a `Dict`, so it stays type stable and the AD backends that
# reject a union (Enzyme) can differentiate `reconstruct_rows`.
_components(d::Convolved) = d.components
_components(d::Difference) = (d.x, d.y)

function _rebuild(d::_Convolution, x, pos, memo)
    parts, pos, memo = _rebuild_all(_components(d), x, pos, memo)
    return _assemble(d, parts), pos, memo
end

_rebuild_all(::Tuple{}, x, pos, memo) = ((), pos, memo)
function _rebuild_all(components::Tuple, x, pos, memo)
    first_part, pos, memo = _rebuild(first(components), x, pos, memo)
    rest, pos, memo = _rebuild_all(Base.tail(components), x, pos, memo)
    return ((first_part, rest...), pos, memo)
end

function _rebuild(leaf, x, pos, memo)
    return _rebuild_leaf(Val(_share_tag(leaf)), leaf, x, pos, memo)
end

function _take(leaf, x, pos)
    n = length(estimated_rows(leaf))
    return reconstruct_rows(leaf, view(x, (pos + 1):(pos + n))), pos + n
end

function _rebuild_leaf(::Val{nothing}, leaf, x, pos, memo)
    rebuilt, pos = _take(leaf, x, pos)
    return (rebuilt, pos, memo)
end

function _rebuild_leaf(::Val{tag}, leaf, x, pos, memo) where {tag}
    if tag in keys(memo)
        return (getfield(memo, tag), pos, memo)
    end
    rebuilt, pos = _take(leaf, x, pos)
    return (rebuilt, pos, merge(memo, NamedTuple{(tag,)}((rebuilt,))))
end

function reconstruct_rows(d::_Convolution, x::AbstractVector)
    expected = length(estimated_rows(d))
    expected == length(x) || throw(
        DimensionMismatch(
            "flat vector has length $(length(x)) but $(nameof(typeof(d))) " *
                "estimates $expected parameter(s)"
        )
    )
    rebuilt, _, _ = _rebuild(d, x, 0, (;))
    return rebuilt
end

end # module DistributionsInferenceConvolvedDistributionsExt
