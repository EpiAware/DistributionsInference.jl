# DistributionsInference × ModifiedDistributions: the fit protocol
# (`parameter_rows`/`reconstruct`) for a STANDALONE modifier distribution
# (`affine(Gamma(...))`, `thin(...)`, `weight(...)`, `gate(...)`, ...), not as a
# leaf inside a composed tree, which the ComposedDistributions extension
# already covers (it drives CD's codec, which peels a modifier leaf through
# CD's own leaf-protocol hooks in `ModifiedDistributionsComposedDistributionsExt`).
#
# A modifier delegates to the law it wraps. The wrapped (native) law's rows are
# the modifier's rows, so the native parameters are estimated under their
# default priors exactly as for the bare family, and `reconstruct` rebuilds the
# native law from the flat vector and wraps it again in the same layers. The
# parameters a layer adds itself (a thinning factor) are reported as FIXED
# rows after the native ones: a thinning probability is not identified by the
# observed event times alone, and nothing here attaches a prior to it.
#
# This extension cannot reach Composed's peel-through machinery, because it
# weakdeps ModifiedDistributions alone, so it walks the layers itself with
# ModifiedDistributions' public accessors and rebuilds them with its public
# constructors.
module DistributionsInferenceModifiedDistributionsExt

using DistributionsInference: DistributionsInference
using ModifiedDistributions: ModifiedDistributions, AbstractModifiedDistribution,
    Affine, Modified, Transformed, Weighted,
    affine, get_dist, get_effect, get_factor, get_link, get_scale,
    get_shift, get_weight, modify, thin, thin_factors, thin_layer_key, weight
import DistributionsInference: parameter_rows, reconstruct

# The innermost non-modifier distribution, peeled with `get_dist`.
function _native(d)
    native = d
    while native isa AbstractModifiedDistribution
        native = get_dist(native)
    end
    return native
end

# Rebuild `d`'s modifier layers, outermost last, around a new native law.
_rewrap(d, inner) = inner
_rewrap(d::Affine, inner) = affine(
    _rewrap(get_dist(d), inner); scale = get_scale(d), shift = get_shift(d)
)
_rewrap(d::Weighted, inner) = weight(_rewrap(get_dist(d), inner), get_weight(d))
function _rewrap(d::Transformed, inner)
    factor = get_factor(d)
    factor === nothing && return inner
    return thin(_rewrap(get_dist(d), inner), factor)
end
_rewrap(d::Modified, inner) = modify(
    _rewrap(get_dist(d), inner), get_effect(d); link = get_link(d)
)

# The rows a layer adds itself (currently the thinning factors, outermost
# first), named by `ModifiedDistributions.thin_layer_key` (`:thin` for one
# layer, `:thin_1` outermost, `:thin_2`, ... for several), the same keys the
# composed-tree table uses. Every one is fixed.
function _extra_rows(d)
    factors = thin_factors(d)
    n = length(factors)
    return [
        (
            name = thin_layer_key(i, n), value = factors[i], prior = nothing,
            support = (0.0, 1.0),
        ) for i in 1:n
    ]
end

# `parameter_rows`: the native law's rows (estimated under their default
# priors), then each layer's own fixed rows.
function parameter_rows(d::AbstractModifiedDistribution)
    return vcat(collect(parameter_rows(_native(d))), _extra_rows(d))
end

# `reconstruct`: the flat vector spans the native law's estimated rows, so it is
# handed to the native law and the layers are put back around the result.
function reconstruct(d::AbstractModifiedDistribution, x::AbstractVector)
    return _rewrap(d, reconstruct(_native(d), x))
end

end # module DistributionsInferenceModifiedDistributionsExt
