# DistributionsInference x CensoredDistributions: the fit protocol for a
# STANDALONE censored delay (`primary_censored`, `interval_censored` and the
# double-censored composition of the two), not as a leaf inside a composed tree,
# which the ComposedDistributions extension already covers.
#
# A censoring wrapper delegates to the delay it censors: the delay's rows are
# the wrapper's rows (the primary event and the interval boundaries are fixed
# structure and report no rows), and `reconstruct` rebuilds the delay from the
# flat vector and censors it again in the same way. Nested wrappers
# (`interval_censored(primary_censored(...))`, and a truncation around either)
# resolve by recursion.
module DistributionsInferenceCensoredDistributionsExt

using CensoredDistributions: CensoredDistributions, IntervalCensored,
    PrimaryCensored, get_dist, get_primary_event, interval_censored,
    interval_width, primary_censored, solver_method
using Distributions: Distributions
import DistributionsInference: parameter_rows, reconstruct

# The interval specification a wrapper was built with: the width of regular
# intervals, or the boundary vector of arbitrary ones.
_boundaries(d::IntervalCensored{<:Any, <:Real}) = interval_width(d)
function _boundaries(d::IntervalCensored{<:Any, <:AbstractVector})
    return Distributions.support(d)
end

parameter_rows(d::IntervalCensored) = parameter_rows(get_dist(d))

function reconstruct(d::IntervalCensored, x::AbstractVector)
    return interval_censored(reconstruct(get_dist(d), x), _boundaries(d))
end

parameter_rows(d::PrimaryCensored) = parameter_rows(get_dist(d))

function reconstruct(d::PrimaryCensored, x::AbstractVector)
    return primary_censored(
        reconstruct(get_dist(d), x), get_primary_event(d);
        method = solver_method(d),
    )
end

end # module DistributionsInferenceCensoredDistributionsExt
