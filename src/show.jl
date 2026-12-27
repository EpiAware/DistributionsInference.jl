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
function _show_problem(io, prob, unconstrained)
    print(io, "to_logdensity(", prob.obj, ", ")
    data = prob.data
    if data isa AbstractArray
        n = length(data)
        print(io, "[", n, n == 1 ? " record]" : " records]")
    else
        print(io, data)
    end
    separator = "; "
    if prob.loglik !== _default_loglik
        print(io, separator, "loglik = ", prob.loglik)
        separator = ", "
    end
    unconstrained && print(io, separator, "unconstrained = true")
    return print(io, ")")
end
