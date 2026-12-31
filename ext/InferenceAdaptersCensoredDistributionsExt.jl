# InferenceAdapters x CensoredDistributions: the fit protocol for a
# STANDALONE censored delay (`primary_censored`, `interval_censored` and the
# double-censored composition of the two), not as a leaf inside a composed tree,
# which the composed-distribution code already covers.
#
# A censoring wrapper is fitted through the delay it censors: the delay's rows
# are the wrapper's rows (the primary event and the interval boundaries are
# fixed structure and report no rows), and `reconstruct_rows` rebuilds the delay
# from the flat vector and censors it again in the same way. Nested wrappers,
# and a truncation at any depth, resolve by recursion.
module InferenceAdaptersCensoredDistributionsExt

using CensoredDistributions: IntervalCensored, PrimaryCensored, get_dist,
    interval_censored, primary_censored
import InferenceAdapters: _inner, _is_unresolved, _one_pass, reconstruct_rows

const _Censored = Union{IntervalCensored, PrimaryCensored}

_inner(d::_Censored) = get_dist(d)
# Neighbouring intervals share a bound, which is costly to find only when the
# primary event is censored too.
_one_pass(::IntervalCensored{<:PrimaryCensored}) = true
function reconstruct_rows(d::IntervalCensored, x::AbstractVector)
    return interval_censored(reconstruct_rows(get_dist(d), x), d.boundaries)
end
function reconstruct_rows(d::PrimaryCensored, x::AbstractVector)
    _is_unresolved(d.primary_event) && _throw_event(d.primary_event)
    delay = reconstruct_rows(get_dist(d), x)
    return primary_censored(delay, d.primary_event; method = d.method)
end

@noinline _throw_event(event) = throw(
    ArgumentError(
        "the primary event $event has parameters to estimate, and only those " *
            "of the delay are fitted; keep the primary event fixed"
    )
)

end # module InferenceAdaptersCensoredDistributionsExt
