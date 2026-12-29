# InferenceAdapters x ReparameterisedDistributions: the fit protocol
# (`parameter_rows`/`reconstruct_rows`) for a distribution built by
# `reparameterise`.
#
# The parameters are the alternative ones the wrapper reports (`mean` and
# `dispersion` for a negative binomial, `mean` and `sd` for a gamma), so a
# prior and a readback are on those and not on the native parameters they
# imply. Each row's support comes from `parameter_support`, so no family is
# listed here, and `reconstruct_rows` rebuilds the wrapper through
# `reparameterise` with the same parameter names.
module InferenceAdaptersReparameterisedDistributionsExt

using ReparameterisedDistributions: ReparameterisedDistributions,
    Reparameterised, parameter_support, reparameterise
using InferenceAdapters: InferenceAdapters, _kind
import InferenceAdapters: _has_own_rows, _is_family, _is_plain,
    parameter_rows, reconstruct_rows

_is_plain(::Reparameterised) = true
_is_family(::Reparameterised) = false
_has_own_rows(::Reparameterised) = false

function parameter_rows(d::Reparameterised{D, names, N}) where {D, names, N}
    supports = parameter_support(D, Val(names))
    return ntuple(Val(N)) do i
        row = (
            name = names[i], value = d.vals[i], prior = nothing,
            support = supports[i],
        )
        merge(row, (; prior = InferenceAdapters.default_prior(row)))
    end
end

function reconstruct_rows(
        d::Reparameterised{D, names, N}, x::AbstractVector
    ) where {D, names, N}
    length(x) == N || throw(
        DimensionMismatch(
            "$(_kind(d)) has $N estimated parameters, got " *
                "a flat vector " *
                "of length $(length(x))"
        )
    )
    # Unchecked, so a sampler or optimiser proposal outside the parameters'
    # domain scores as a non-finite log-density instead of throwing.
    vals = NamedTuple{names}(ntuple(i -> x[i], Val(N)))
    return reparameterise(D; check_args = false, vals...)
end

end # module InferenceAdaptersReparameterisedDistributionsExt
