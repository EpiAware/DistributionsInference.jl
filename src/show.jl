# A template with priors and a log density print as the call that builds them,
# on one line.

function Base.show(io::IO, w::WithPriors)
    chosen = [
        row.name => row.prior for (row, own) in
            zip(w.rows, parameter_rows(w.obj)) if row.prior != own.prior &&
            !any(joint -> row.name in joint.names, w.joint)
    ]
    # A name with a dot is not a keyword.
    is_keyword((name, _)) = Base.isidentifier(name)
    print(io, "with_priors(", w.obj)
    foreach(joint -> print(io, ", ", _joint_text(joint)), w.joint)
    for (name, prior) in Iterators.filter(!is_keyword, chosen)
        print(io, ", ", repr(name), " => ", prior)
    end
    separator = "; "
    for (name, prior) in Iterators.filter(is_keyword, chosen)
        print(io, separator, name, " = ", prior)
        separator = ", "
    end
    return print(io, ")")
end

Base.show(io::IO, prob::FitLogDensity) = _show_problem(io, prob, false)
Base.show(io::IO, prob::UnconstrainedLogDensity) =
    _show_problem(io, prob.prob, true)

function Base.show(io::IO, law::ParameterDistribution)
    names = join(parameter_names(law), ", ")
    return print(io, "joint law of ($names) from $(law.ndraws) draws")
end
Base.show(io::IO, ::MIME"text/plain", law::ParameterDistribution) =
    show(io, law)
# The law, with the name that its parameters are under.
function _joint_text((; law, names))
    outer = chopsuffix(
        string(first(names)), string(first(parameter_names(law)))
    )
    return isempty(outer) ? "$law" : "$(repr(Symbol(chop(outer)))) => $law"
end

# The records are counted and not listed.
_data_text(data::AbstractArray) = _count(length(data), "record")
_data_text(data::NamedTuple{<:Any, <:Tuple{Vararg{AbstractVector}}}) =
    _count(isempty(data) ? 0 : length(first(data)), "row")
_data_text(data::Union{Nothing, Number}) = repr(data)
_data_text(data) = applicable(size, data, 1) ?
    _count(size(data, 1), "row") : string(nameof(typeof(data)))
_count(n, unit) = n == 1 ? "[1 $unit]" : "[$n $(unit)s]"

function _show_problem(io, prob, unconstrained)
    print(io, "to_logdensity(", prob.obj, ", ", _data_text(prob.data))
    separator = "; "
    if prob.loglik !== _default_loglik
        print(io, separator, "loglik = ", prob.loglik)
        separator = ", "
    end
    if unconstrained
        print(io, separator, "unconstrained = true")
        separator = ", "
    end
    prob.priors || print(io, separator, "priors = false")
    return print(io, ")")
end

# At the prompt the parameters follow, each with its prior. One that equals the
# default for its row is marked, whoever chose it.
Base.show(io::IO, ::MIME"text/plain", prob::FitLogDensity) =
    _show_parameters(io, prob, prob)
Base.show(io::IO, ::MIME"text/plain", prob::UnconstrainedLogDensity) =
    _show_parameters(io, prob, prob.prob)

function _show_parameters(io, shown, prob)
    show(io, shown)
    joints = prob.priors ? _joints(prob.obj) : ()
    covered = reduce(
        vcat, [joint.names for joint in joints]; init = Symbol[]
    )
    rows = [
        "$(row.name)$(_size_text(row)) $(_prior_text(row, prob))"
            for row in estimated_rows(prob.obj) if !(row.name in covered)
    ]
    together = [
        "($(join(names, ", "))) ~ $(_source_text(law))"
            for (; law, names) in joints
    ]
    rows = [together; rows]
    height, width = displaysize(io)
    # As many lines as an array would take.
    fits = !get(io, :limit, false) || length(rows) <= height - 6
    n = fits ? length(rows) : max(height - 7, 1)
    for row in first(rows, n)
        print(io, "\n", _one_line(io, "  $row", width))
    end
    return fits ? nothing : print(io, "\n  ⋮ ($(length(rows) - n) more)")
end

_joints(obj) = ()
_joints(w::WithPriors) = (w.joint..., _joints(w.obj)...)
_source_text(law) = "$law"
_source_text(law::ParameterDistribution) =
    "joint prior from $(law.ndraws) draws"

_size_text(row) =
    row.value isa AbstractArray ? " ($(join(size(row.value), "×")))" : ""

function _prior_text(row, (; priors))
    if !priors || row.prior === nothing
        range = "in ($(join(row.support, ", ")))"
        return priors ? "$range, with no prior of its own" : range
    end
    return "~ $(row.prior)" * (_is_default(row) ? "  (default)" : "")
end
_is_default(row) = row.support !== nothing && row.prior == default_prior(row)

function _one_line(io, text, width)
    line = replace(text, r"\s*\n\s*" => " ")
    get(io, :limit, false) && textwidth(line) > width || return line
    return first(line, width - 1) * "…"
end
