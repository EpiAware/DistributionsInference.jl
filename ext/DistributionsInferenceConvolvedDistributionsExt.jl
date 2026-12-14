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
# Rows carry each component's priors, so a component with no default prior of
# its own is fixed. A component that has no `parameter_rows` method is an
# error that names the component.
module DistributionsInferenceConvolvedDistributionsExt

using ConvolvedDistributions: ConvolvedDistributions, Convolved, Difference,
    convolved, difference
using DistributionsInference: DistributionsInference, estimated_rows
import DistributionsInference: parameter_rows, reconstruct

function _prefixed_rows(prefix::Symbol, component)
    rows = parameter_rows(component)
    return [
        merge(row, (; name = Symbol(prefix, ".", row.name)))
            for row in rows
    ]
end

# The number of estimated rows a component contributes to a flat vector.
_nestimated(component) = length(estimated_rows(component))

# Split the flat estimated vector `x` over the components, in order.
function _slices(components, x::AbstractVector)
    counts = map(_nestimated, components)
    sum(counts) == length(x) || throw(
        DimensionMismatch(
            "flat vector has length $(length(x)) but the components " *
                "estimate $(sum(counts)) parameter(s)"
        )
    )
    stops = cumsum(counts)
    return ntuple(
        i -> view(x, (stops[i] - counts[i] + 1):stops[i]), length(components)
    )
end

function parameter_rows(d::Convolved)
    comps = d.components
    return reduce(
        vcat,
        [_prefixed_rows(Symbol(:c, i), comps[i]) for i in eachindex(comps)]
    )
end

function reconstruct(d::Convolved, x::AbstractVector)
    comps = d.components
    parts = _slices(comps, x)
    rebuilt = ntuple(i -> reconstruct(comps[i], parts[i]), length(comps))
    return convolved(rebuilt; method = d.method)
end

function parameter_rows(d::Difference)
    return vcat(_prefixed_rows(:x, d.x), _prefixed_rows(:y, d.y))
end

function reconstruct(d::Difference, x::AbstractVector)
    parts = _slices((d.x, d.y), x)
    return difference(reconstruct(d.x, parts[1]), reconstruct(d.y, parts[2]); method = d.method)
end

end # module DistributionsInferenceConvolvedDistributionsExt
