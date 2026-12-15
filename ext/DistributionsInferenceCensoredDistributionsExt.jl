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
    PrimaryCensored, boundaries, get_dist, get_primary_event,
    interval_censored, primary_censored, solver_method
import DistributionsInference: parameter_rows, reconstruct

parameter_rows(d::IntervalCensored) = parameter_rows(get_dist(d))

function reconstruct(d::IntervalCensored, x::AbstractVector)
    return interval_censored(reconstruct(get_dist(d), x), boundaries(d))
end

parameter_rows(d::PrimaryCensored) = parameter_rows(get_dist(d))

function reconstruct(d::PrimaryCensored, x::AbstractVector)
    return primary_censored(
        reconstruct(get_dist(d), x), get_primary_event(d);
        method = solver_method(d),
    )
end

end # module DistributionsInferenceCensoredDistributionsExt
