# DistributionsInference x ReverseDiff: a check on every score a tape gives. A
# compiled tape is recorded once and used at other points, where it repeats the
# branches of the recording: the end of a parameter's range, the support of a
# law, or the steps of a method that depends on the parameters.
module DistributionsInferenceReverseDiffExt

using DistributionsInference: DistributionsInference, FitLogDensity,
    UnconstrainedLogDensity, _flatten, _on_an_end, _out_of_range, _score,
    _score_law, estimated_rows, template, to_unconstrained
using EpiAwareADTools: primal
using ReverseDiff: ReverseDiff, TrackedReal, track, value

const _TrackedVector = AbstractVector{<:TrackedReal}

# One score on a tape. `score` works it out from plain numbers, `start` gives a
# point that has a score, and `plain` is the score at the current point.
mutable struct _Check{F, S}
    const score::F
    const start::S
    plain::Float64
end

function _checked(score, x::_TrackedVector, start)
    return last(_checked_pair(y -> (nothing, score(y)), x, start))
end

# The same for a `scored` that returns a pair whose second part is the score.
# The first part is built from the point the tape is given, so it takes part in
# the gradient.
function _checked_pair(scored::F, x::_TrackedVector, start) where {F}
    check = _Check(last ∘ scored, start, NaN)
    entered = track(_enter, x, check)
    first_part, score = scored(entered)
    return first_part, track(_leave, score, entered, check)
end

# Where the score is `-Inf` the operations of the law may not exist, so the tape
# is given a point where they do. The gradient there is zero.
function _enter end
ReverseDiff.@grad function _enter(x, check)
    values = value(x)
    check.plain = primal(check.score(values))
    entered = check.plain == -Inf ? _start(check, values) : copy(values)
    back(Δ) = (check.plain == -Inf ? zero(Δ) : Δ, nothing)
    return entered, back
end

function _start(check, values)
    start = check.start()
    start === nothing || check.score(start) == -Inf || return start
    return copy(values)
end

function _leave end
ReverseDiff.@grad function _leave(score, entered, check)
    plain = check.plain
    isfinite(plain) && !isapprox(
        primal(value(score)), plain; rtol = 1.0e-6, atol = 1.0e-6
    ) && _throw_stale_tape(primal(value(score)), plain)
    function back(Δ)
        return (
            check.plain == -Inf ? zero(Δ) : Δ, zero(value(entered)), nothing,
        )
    end
    return oftype(value(score), plain), back
end

@noinline function _throw_stale_tape(taped, plain)
    throw(
        ArgumentError(
            "a compiled ReverseDiff tape gives a log density of $taped where " *
                "it is $plain, because the steps to work it out differ from " *
                "those at the point the tape was recorded at; use " *
                "`AutoReverseDiff(compile = false)` or another backend"
        )
    )
end

_start_values(obj) = float(_flatten([row.value for row in estimated_rows(obj)]))
_start_point(prob) = _start_values(template(prob))
# A value on the end of its range has no unconstrained image.
function _start_point(prob::UnconstrainedLogDensity)
    (; bounds) = prob.prob
    values = _start_values(template(prob))
    outside = _out_of_range(bounds, values) || _on_an_end(bounds, values)
    return outside ? nothing : to_unconstrained(prob, values)
end

function DistributionsInference.logdensity(
        prob::FitLogDensity, x::_TrackedVector
    )
    return _checked(y -> _score(prob, y), x, () -> _start_point(prob))
end
function DistributionsInference.logdensity(
        prob::UnconstrainedLogDensity, z::_TrackedVector
    )
    return _checked(y -> _score(prob, y), z, () -> _start_point(prob))
end

# Where the parameters give no law, this is the law at the start values, so that
# a tape recorded there holds what a larger model does with the law.
function DistributionsInference._checked_score_law(
        template, scored_data, loglik, bounds, extra_state, concrete_fields,
        x::_TrackedVector
    )
    return _checked_pair(x, () -> _start_values(template)) do y
        _score_law(
            template, scored_data, loglik, bounds, extra_state,
            concrete_fields, y
        )
    end
end

end # module DistributionsInferenceReverseDiffExt
