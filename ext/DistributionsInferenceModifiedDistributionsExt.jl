# DistributionsInference × ModifiedDistributions: the fit protocol
# (`parameter_rows`/`reconstruct`) for a STANDALONE modifier distribution
# (`affine(Gamma(...))`, `thin(...)`, ...) — not as a leaf inside a composed
# tree, which DI#5's ComposedDistributions extension already covers
# transitively (that extension drives CD's codec, which peels a modifier leaf
# through CD's OWN leaf-protocol hooks in
# `ModifiedDistributionsComposedDistributionsExt`).
#
# This extension cannot reach that peel-through machinery: it weakdeps
# ModifiedDistributions alone (triggered by `using ModifiedDistributions`
# without ComposedDistributions), so it walks the modifier layers itself via
# ModifiedDistributions' own public `get_dist`/`get_op`/`get_factor` accessors,
# with its own native-parameter-name derivation (mirrors ComposedDistributions'
# `param_names`, ported by hand — this extension cannot depend on CD, see
# ComposedDistributions#185's one-directional dependency edge).
#
# Every row this reports is FIXED (`prior = nothing`): a bare
# `Distributions.jl` leaf carries no prior anywhere, so there is nothing here
# to mark estimated on the object itself, and `flat_dimension` is always `0`.
# That is not a stand-in for a missing feature — it is the complete, correct
# scope. Following the pattern shipped in DistributionsInference#23,
# `with_priors(obj; priors, default)` (`src/priors.jl`) is the
# generic "attach a prior" path for ANY `parameter_rows`-implementing object:
# it returns a full row set with priors filled, directly usable as a fittable
# object via the bare-row-vector identity, paired with a caller-supplied
# `loglik` that rebuilds a concrete distribution from the row values (the
# exact pattern DI's own core test suite demonstrates for a bare `Gamma`).
# `parameter_rows` below is what makes that path available to a standalone
# modifier; no bespoke "make this Affine estimated" mechanism is needed.
module DistributionsInferenceModifiedDistributionsExt

using Distributions: Distributions
using ModifiedDistributions: ModifiedDistributions, AbstractModifiedDistribution,
    Transformed, ThinOp, get_dist, get_op, get_factor, thin_layer_key
import DistributionsInference: parameter_rows, reconstruct

# Greek to Latin spelling for field names, so a family's own field names read
# as ASCII parameter names (`Gamma`'s `α, θ` -> `:alpha, :theta`).
const _GREEK_TO_LATIN = Dict{Char, String}(
    'α' => "alpha", 'β' => "beta", 'γ' => "gamma", 'δ' => "delta",
    'ε' => "epsilon", 'ζ' => "zeta", 'η' => "eta", 'θ' => "theta",
    'ι' => "iota", 'κ' => "kappa", 'λ' => "lambda", 'μ' => "mu",
    'ν' => "nu", 'ξ' => "xi", 'ο' => "omicron", 'π' => "pi",
    'ρ' => "rho", 'σ' => "sigma", 'ς' => "sigma", 'τ' => "tau",
    'υ' => "upsilon", 'φ' => "phi", 'χ' => "chi", 'ψ' => "psi",
    'ω' => "omega",
    'Α' => "Alpha", 'Β' => "Beta", 'Γ' => "Gamma", 'Δ' => "Delta",
    'Ε' => "Epsilon", 'Ζ' => "Zeta", 'Η' => "Eta", 'Θ' => "Theta",
    'Ι' => "Iota", 'Κ' => "Kappa", 'Λ' => "Lambda", 'Μ' => "Mu",
    'Ν' => "Nu", 'Ξ' => "Xi", 'Ο' => "Omicron", 'Π' => "Pi",
    'Ρ' => "Rho", 'Σ' => "Sigma", 'Τ' => "Tau", 'Υ' => "Upsilon",
    'Φ' => "Phi", 'Χ' => "Chi", 'Ψ' => "Psi", 'Ω' => "Omega"
)

function _transliterate_fieldname(s::Symbol)
    str = String(s)
    isascii(str) && return s
    return Symbol(join(get(_GREEK_TO_LATIN, c, string(c)) for c in str))
end

# The native parameter names of a peeled (non-modifier) leaf, matched
# positionally to `Distributions.params`. Derived from the leaf's own type in
# the same way as ComposedDistributions' `param_names` (the first `N`
# transliterated fieldnames), so a standalone modifier reports the same names
# as the same leaf inside a composed tree. Falls back to positional
# `:param_i` names when the fields do not line up 1:1 with `params`.
@generated function _native_param_names(::Type{D}, ::Type{P}) where {D, P}
    n = fieldcount(P)
    positional = ntuple(i -> Symbol(:param_, i), n)
    fns = fieldnames(D)
    (n == 0 || length(fns) < n) && return :($positional)
    for i in 1:n
        fieldtype(D, i) === fieldtype(P, i) || return :($positional)
    end
    names = ntuple(i -> _transliterate_fieldname(fns[i]), n)
    return length(unique(names)) == n ? :($names) : :($positional)
end

# Walk down through nested modifier layers via `get_dist`, collecting each
# layer's own modifier-owned extra parameter row along the way (currently only
# a `Transformed` carrying a `ThinOp`'s thinning factor, mirroring
# ModifiedDistributionsComposedDistributionsExt's `extra_leaf_params`), until
# reaching the innermost non-modifier distribution. Returns `(native,
# extra_rows)`, `extra_rows` in outer-to-inner encounter order. Repeated thin
# layers are named by `ModifiedDistributions.thin_layer_key` (`:thin` for one
# layer, `:thin_1` outermost, `:thin_2`, ... for several), the same keys the
# composed-tree table uses.
function _peel_and_collect_extras(d)
    factors = Any[]
    node = d
    while node isa AbstractModifiedDistribution
        if node isa Transformed
            op = get_op(node)
            op isa ThinOp && push!(factors, get_factor(op))
        end
        node = get_dist(node)
    end
    factors = identity.(factors)
    n = length(factors)
    extras = [
        (
            name = thin_layer_key(i, n), value = factors[i], prior = nothing,
            support = (0.0, 1.0),
        ) for i in 1:n
    ]
    return node, extras
end

# `parameter_rows`: the peeled native leaf's own parameters (support the whole
# leaf's `(minimum, maximum)`, mirroring ComposedDistributions' leaf rows),
# then each layer's extra parameter, in encounter order. Every row is FIXED
# (`prior = nothing`) — see this file's header note.
function parameter_rows(d::AbstractModifiedDistribution)
    native, extras = _peel_and_collect_extras(d)
    vals = Distributions.params(native)
    names = _native_param_names(typeof(native), typeof(vals))
    sup = (Distributions.minimum(native), Distributions.maximum(native))
    native_rows = [
        (name = names[i], value = vals[i], prior = nothing, support = sup)
            for i in eachindex(vals)
    ]
    return vcat(native_rows, extras)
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
