# DistributionsInference x CensoredDistributions: the fit protocol for a
# STANDALONE censored delay (`primary_censored`, `interval_censored` and the
# double-censored composition of the two), not as a leaf inside a composed tree,
# which the composed-distribution code already covers.
#
# A censoring wrapper is fitted through the delay it censors: the delay's rows
# are the wrapper's rows (the primary event and the interval boundaries are
# fixed structure and report no rows), and `reconstruct_rows` rebuilds the delay
# from the flat vector and censors it again in the same way. Nested wrappers,
# and a truncation at any depth, resolve by recursion.
module DistributionsInferenceCensoredDistributionsExt

using CensoredDistributions: IntervalCensored, PrimaryCensored, get_dist
using ComposedDistributions: from_table, node_attributes
import DistributionsInference: _inner, _one_pass, reconstruct_rows

const _Censored = Union{IntervalCensored, PrimaryCensored}

_inner(d::_Censored) = get_dist(d)
# Neighbouring intervals share a bound, which is costly to find only when the
# primary event is censored too.
_one_pass(::IntervalCensored{<:PrimaryCensored}) = true
function reconstruct_rows(d::_Censored, x::AbstractVector)
    return from_table(
        typeof(d), reconstruct_rows(get_dist(d), x), node_attributes(d)
    )
end

end # module DistributionsInferenceCensoredDistributionsExt
