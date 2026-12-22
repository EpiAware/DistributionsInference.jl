# DistributionsInference x CensoredDistributions: the fit protocol for a
# STANDALONE censored delay (`primary_censored`, `interval_censored` and the
# double-censored composition of the two), not as a leaf inside a composed tree,
# which the composed-distribution code already covers.
#
# A censoring wrapper delegates to the delay it censors: the delay's rows are
# the wrapper's rows (the primary event and the interval boundaries are fixed
# structure and report no rows), and `reconstruct_rows` rebuilds the delay from
# the flat vector and censors it again in the same way. Nested wrappers
# (`interval_censored(primary_censored(...))`, and a truncation around either)
# resolve by recursion.
module DistributionsInferenceCensoredDistributionsExt

using CensoredDistributions: IntervalCensored, PrimaryCensored, get_dist
using Distributions: Truncated, truncated
import DistributionsInference: parameter_rows, reconstruct_rows

const _Censored = Union{IntervalCensored, PrimaryCensored}

parameter_rows(d::_Censored) = parameter_rows(get_dist(d))
parameter_rows(d::Truncated{<:_Censored}) = parameter_rows(d.untruncated)
function reconstruct_rows(d::Truncated{<:_Censored}, x::AbstractVector)
    return truncated(
        reconstruct_rows(d.untruncated, x); lower = d.lower, upper = d.upper
    )
end

end # module DistributionsInferenceCensoredDistributionsExt
