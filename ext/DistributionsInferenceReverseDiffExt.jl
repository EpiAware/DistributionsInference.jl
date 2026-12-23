# DistributionsInference x ReverseDiff: the range checks of a score as recorded
# operations. A compiled tape is recorded once and used at other points, and a
# plain branch would keep the side it was recorded on.
module DistributionsInferenceReverseDiffExt

using DistributionsInference: DistributionsInference
using DistributionsInference: FitLogDensity, _on_an_end
import DistributionsInference: _add_logjac, _into_range, _out_of_range,
    _rounded_to_end, _score_at_end, logdensity
using ReverseDiff: ReverseDiff, TrackedReal, track, value

const _TrackedVector = AbstractVector{<:TrackedReal}

# The recorded operations below give the same answer.
_out_of_range(bounds, ::_TrackedVector) = false
_rounded_to_end(bounds, ::_TrackedVector) = false

_within(range, value) = !(value < range[1] || value > range[2])
_within(bounds, x::AbstractVector) = all(splat(_within), zip(bounds, x))

# A value outside its range is replaced by one well inside it, so that every
# operation recorded after this one has a value.
function _nearby(range, value)
    lower, upper = range
    return _within(range, value) ? value : oftype(value, _middle(range...))
end
function _middle(lower, upper)
    isfinite(lower) || return upper - 1
    isfinite(upper) || return lower + 1
    return (lower + upper) / 2
end

# A replay keeps the pullback of the recording, so each one below reads the
# values its arguments have when it is called. Every array takes an array of
# derivatives, and a `Ref` around the ranges keeps them out of that.
_into_range(bounds, x::_TrackedVector) = track(_into_range, Ref(bounds), x)
ReverseDiff.@grad function _into_range(bounds, x)
    back(Δ) = (nothing, Δ .* _within.(bounds[], value(x)))
    return _nearby.(bounds[], value(x)), back
end

function _score_at_end(score, bounds, x::_TrackedVector)
    return track(_score_at_end, score, Ref(bounds), x)
end
ReverseDiff.@grad function _score_at_end(score, bounds, x)
    function checked()
        _within(bounds[], value(x)) || return oftype(value(score), -Inf)
        return _score_at_end(value(score), bounds[], value(x))
    end
    back(Δ) = (checked() == -Inf ? zero(Δ) : Δ, nothing, zero(value(x)))
    return checked(), back
end

function _add_logjac(score, logjac, bounds, x::_TrackedVector)
    return track(_add_logjac, score, logjac, Ref(bounds), x)
end
ReverseDiff.@grad function _add_logjac(score, logjac, bounds, x)
    function checked()
        values = value(x)
        _rounded_to_end(bounds[], values) && return oftype(value(score), -Inf)
        return _add_logjac(value(score), value(logjac), bounds[], values)
    end
    function back(Δ)
        partial = checked() == -Inf ? zero(Δ) : Δ
        return (partial, partial, nothing, zero(value(x)))
    end
    return checked(), back
end

# One score on a tape. `passes` counts the times it was worked out: one while it
# is recorded, and more once it is replayed.
mutable struct _Pass
    const no_law_where_recorded::Bool
    passes::Int
    ruled_out::Bool
end
_at_recorded_end(pass) = pass.no_law_where_recorded && pass.passes == 1

# At the end of a range where no law exists, the operations of the law are not
# those it has inside. A tape recorded there takes them from a value inside, and
# scores the end itself as `-Inf`. A point that scores `-Inf` has a zero
# gradient, also where the derivatives of the law are not numbers.
function logdensity(prob::FitLogDensity, x::_TrackedVector)
    plain = value(x)
    no_law = _on_an_end(prob.bounds, plain) && logdensity(prob, plain) == -Inf
    pass = _Pass(no_law, 0, false)
    score = invoke(
        logdensity, Tuple{FitLogDensity, AbstractVector}, prob,
        track(_enter, Ref(prob.bounds), x, pass)
    )
    return track(_leave, score, pass)
end

function _enter end
ReverseDiff.@grad function _enter(bounds, x, pass)
    pass.passes += 1
    back(Δ) = (nothing, pass.ruled_out ? zero(Δ) : Δ, nothing)
    entered = _at_recorded_end(pass) ? _off_end.(bounds[], value(x)) :
        value(x)
    return entered, back
end
function _off_end(range, value)
    return value in range ? oftype(value, _middle(range...)) : value
end

function _leave end
ReverseDiff.@grad function _leave(score, pass)
    left() = _at_recorded_end(pass) ? oftype(value(score), -Inf) : value(score)
    function back(Δ)
        pass.ruled_out = left() == -Inf
        return (pass.ruled_out ? zero(Δ) : Δ, nothing)
    end
    return left(), back
end

end # module DistributionsInferenceReverseDiffExt
