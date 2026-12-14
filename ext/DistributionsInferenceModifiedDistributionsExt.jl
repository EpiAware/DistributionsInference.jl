# DistributionsInference × ModifiedDistributions: the fit protocol
# (`parameter_rows`/`reconstruct`) for a STANDALONE modifier distribution
# (`affine(Gamma(...))`, `thin(...)`, ...) — not as a leaf inside a composed
# tree, which the ComposedDistributions extension already covers
# transitively (that extension drives CD's codec, which peels a modifier leaf
# through CD's OWN leaf-protocol hooks in
# `ModifiedDistributionsComposedDistributionsExt`).
#
# This extension cannot reach that peel-through machinery: it weakdeps
# ModifiedDistributions alone (triggered by `using ModifiedDistributions`
# without ComposedDistributions), so it walks the modifier layers itself via
# ModifiedDistributions' own public `get_dist`/`thin_factors` accessors, and
# reads the native leaf's rows from the core package's distribution rows (the
# same names ComposedDistributions reports; this extension cannot depend on CD,
# because the dependency edge between the packages is one-directional).
#
# Every row this reports is FIXED (`prior = nothing`): a bare
# `Distributions.jl` leaf carries no prior anywhere, so there is nothing here
# to mark estimated on the object itself, and `flat_dimension` is always `0`.
# That is not a stand-in for a missing feature — it is the complete, correct
# scope. `with_priors(obj; priors, default)` (`src/priors.jl`) is the
# generic "attach a prior" path for ANY `parameter_rows`-implementing object:
# it returns a full row set with priors filled, directly usable as a fittable
# object via the bare-row-vector identity, paired with a caller-supplied
# `loglik` that rebuilds a concrete distribution from the row values (the
# exact pattern DI's own core test suite demonstrates for a bare `Gamma`).
# `parameter_rows` below is what makes that path available to a standalone
# modifier; no bespoke "make this Affine estimated" mechanism is needed.
module DistributionsInferenceModifiedDistributionsExt

using DistributionsInference: DistributionsInference
using ModifiedDistributions: ModifiedDistributions, AbstractModifiedDistribution,
    get_dist, thin_factors, thin_layer_key
import DistributionsInference: parameter_rows, reconstruct

# Peel the modifier layers via `get_dist` to the innermost non-modifier
# distribution, and report the modifier-owned extra parameters (currently the
# thinning factors, `thin_factors`, outermost first). Repeated thin layers are
# named by `ModifiedDistributions.thin_layer_key` (`:thin` for one layer,
# `:thin_1` outermost, `:thin_2`, ... for several), the same keys the
# composed-tree table uses. Returns `(native, extra_rows)`.
function _peel_and_collect_extras(d)
    native = d
    while native isa AbstractModifiedDistribution
        native = get_dist(native)
    end
    factors = thin_factors(d)
    n = length(factors)
    extras = [
        (
            name = thin_layer_key(i, n), value = factors[i], prior = nothing,
            support = (0.0, 1.0),
        ) for i in 1:n
    ]
    return native, extras
end

# `parameter_rows`: the peeled native leaf's own parameters, then each layer's
# extra parameter, in encounter order. Every row is FIXED (`prior = nothing`) —
# see this file's header note.
function parameter_rows(d::AbstractModifiedDistribution)
    native, extras = _peel_and_collect_extras(d)
    return vcat(collect(DistributionsInference._distribution_rows(native)), extras)
end

# `reconstruct`: every row is fixed (see `parameter_rows`), so
# `flat_dimension(d)` is always `0` and the only valid call is the identity
# round-trip at the empty vector, mirroring the fixed-object case of every
# other fit-protocol implementation in this repository (e.g. `ToyGammaLeaf`).
function reconstruct(d::AbstractModifiedDistribution, x::AbstractVector)
    isempty(x) || throw(
        DimensionMismatch(
            "$(typeof(d)) has 0 estimated parameters (parameter_rows reports " *
                "every row fixed); got a flat vector of length $(length(x))"
        )
    )
    return d
end

end # module DistributionsInferenceModifiedDistributionsExt
