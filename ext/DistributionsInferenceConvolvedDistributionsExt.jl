# DistributionsInference x ConvolvedDistributions: the fit protocol
# (`parameter_rows`/`reconstruct`) for a plain `Convolved` (a sum of
# independent components) and `Difference` (`X - Y`).
#
# The components' own rows are the convolution's rows. Each component's row
# names are prefixed by its position so that two components of the same family
# stay distinct: `c1`, `c2`, ... for a `Convolved`, and `x`, `y` for a
# `Difference` (for example `c1.alpha` and `c2.lambda`). A component that is
# itself a convolution nests the prefixes (`c1.x.mu`). `reconstruct` slices the
# flat vector back into the components, rebuilds each, and builds the
# convolution again with the same solver method.
#
# A component that carries a share tag (a `ComposedDistributions.Shared` leaf)
# is one parameter set wherever the tag occurs, across every nesting level:
# its rows are named by the tag (`inc.mu`) and reported once, at the first
# occurrence, and `reconstruct` builds it once and puts the same law back in
# every position. `convolved(gt, difference(inc, inc))` with
# `inc = shared(:inc, LogNormal(...))` therefore estimates the generation time
# and one incubation period.
#
# A component that has no `parameter_rows` method is an error that names the
# component.
module DistributionsInferenceConvolvedDistributionsExt

using ConvolvedDistributions: ConvolvedDistributions, Convolved, Difference,
    convolved, difference
using DistributionsInference: DistributionsInference, estimated_rows, _share_tag
import DistributionsInference: parameter_rows, reconstruct

const _Convolution = Union{Convolved, Difference}

# The `(key, component)` pairs of a convolution, in order.
function _children(d::Convolved)
    return [(Symbol(:c, i), c) for (i, c) in enumerate(d.components)]
end
_children(d::Difference) = [(:x, d.x), (:y, d.y)]

# Build the convolution again from rebuilt components, with the same solver.
_assemble(d::Convolved, parts) = convolved(Tuple(parts); method = d.method)
_assemble(d::Difference, parts) = difference(parts[1], parts[2]; method = d.method)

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
# first time it is seen and reusing the rebuilt law for a repeated tag.
function _rebuild(d::_Convolution, x, pos, memo)
    parts = [_rebuild(component, x, pos, memo) for (_, component) in _children(d)]
    return _assemble(d, parts)
end

function _rebuild(leaf, x, pos, memo)
    tag = _share_tag(leaf)
    tag !== nothing && haskey(memo, tag) && return memo[tag]
    n = length(estimated_rows(leaf))
    rebuilt = reconstruct(leaf, view(x, (pos[] + 1):(pos[] + n)))
    pos[] += n
    tag === nothing || (memo[tag] = rebuilt)
    return rebuilt
end

function reconstruct(d::_Convolution, x::AbstractVector)
    expected = length(estimated_rows(d))
    expected == length(x) || throw(
        DimensionMismatch(
            "flat vector has length $(length(x)) but $(nameof(typeof(d))) " *
                "estimates $expected parameter(s)"
        )
    )
    return _rebuild(d, x, Ref(0), Dict{Symbol, Any}())
end

end # module DistributionsInferenceConvolvedDistributionsExt
