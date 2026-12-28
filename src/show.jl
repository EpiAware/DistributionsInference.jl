# A template with priors and a log density print as the call that builds them,
# on one line.

function Base.show(io::IO, w::WithPriors)
    chosen = [
        row.name => row.prior for (row, own) in
            zip(w.rows, parameter_rows(w.obj)) if row.prior != own.prior
    ]
    # A name with a dot is not a keyword.
    is_keyword((name, _)) = Base.isidentifier(name)
    print(io, "with_priors(", w.obj)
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
