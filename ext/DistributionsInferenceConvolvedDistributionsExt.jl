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
#
# Each row of a component is a number: a component with an array row is refused
# for its length. Counting the elements would build the rows, priors included,
# inside the differentiated call, which Enzyme rejects.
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
    elseif haskey(seen, tag)
        _same_law(seen[tag], leaf) || _throw_shared_tag(tag)
    else
        seen[tag] = leaf
        append!(rows, _named_rows(tag, leaf))
    end
    return rows
end

function parameter_rows(d::_Convolution)
    return _collect!(NamedTuple[], Dict{Symbol, Any}(), d, nothing)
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

# The slice of `x` each leaf takes, in the order `_collect!` visits them, as
# `(offset, count)` pairs. A repeated share tag takes the slice of its first
# occurrence, so the same law is rebuilt in every position. Only integers are
# computed here, so the walk below threads a single position through its
# recursion and every step infers a concrete type, which the AD backends that
# reject a union (Enzyme) need to differentiate `reconstruct_rows`.
function _plan(d::_Convolution)
    plan = Tuple{Int, Int}[]
    tags = Symbol[]
    offsets = Int[]
    _plan!(plan, tags, offsets, d, 0)
    return plan
end

function _plan!(plan, tags, offsets, d::_Convolution, pos)
    for (_, component) in _children(d)
        pos = _plan!(plan, tags, offsets, component, pos)
    end
    return pos
end

function _plan!(plan, tags, offsets, leaf, pos)
    n = length(estimated_rows(leaf))
    tag = _share_tag(leaf)
    seen = tag === nothing ? nothing : findfirst(==(tag), tags)
    if seen !== nothing
        push!(plan, (offsets[seen], n))
        return pos
    end
    tag === nothing || (push!(tags, tag); push!(offsets, pos))
    push!(plan, (pos, n))
    return pos + n
end

_components(d::Convolved) = d.components
_components(d::Difference) = (d.x, d.y)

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
    offset, n = plan[k]
    return reconstruct_rows(leaf, view(x, (offset + 1):(offset + n))), k + 1
end

function reconstruct_rows(d::_Convolution, x::AbstractVector)
    expected = length(estimated_rows(d))
    expected == length(x) || throw(
        DimensionMismatch(
            "flat vector has length $(length(x)) but $(nameof(typeof(d))) " *
                "estimates $expected parameter(s)"
        )
    )
    rebuilt, _ = _rebuild(d, x, _plan(d), 1)
    return rebuilt
end

end # module DistributionsInferenceConvolvedDistributionsExt
