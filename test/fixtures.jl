# Objects shared by the test files. A leaf is a `Gamma` whose shape is estimated
# and whose scale is fixed.

@testmodule Fits begin
    using DistributionsInference, Distributions
    using DistributionsInference: _flat_length, estimated_rows, from_inference,
        logdensity, reconstruct_rows, to_chain, to_constrained, to_logdensity,
        to_parameter_distribution, to_parameters, to_turing, to_unconstrained,
        to_wren
    using FlexiChains: FlexiChain, Parameter, ParameterOrExtra
    using LogDensityProblems: LogDensityProblems
    using Statistics: mean, median

    row(name, value, prior = nothing, support = (0.0, Inf)) =
        (; name, value, prior, support)
    names_of(rows) = [r.name for r in rows]
    values_of(rows) = [r.value for r in rows]

    abstract type ShapeLeaf end
    Distributions.logpdf(d::ShapeLeaf, y::Real) =
        logpdf(Gamma(d.shape, d.scale), y)
    DistributionsInference.parameter_rows(d::ShapeLeaf) =
        [row(:shape, d.shape, d.prior), row(:scale, d.scale)]
    function DistributionsInference.reconstruct_rows(
            d::ShapeLeaf, x::AbstractVector
        )
        n = _flat_length(d)
        length(x) == n ||
            throw(DimensionMismatch("$n estimated, got $(length(x))"))
        return rebuild(d, n == 0 ? d.shape : x[1])
    end

    # Rebuilds itself, so it is not a `Distribution`.
    struct Leaf{S <: Real, P} <: ShapeLeaf
        shape::S
        scale::Float64
        prior::P
    end
    rebuild(d::Leaf, shape) = Leaf(shape, d.scale, d.prior)

    # Rebuilds a `Gamma`.
    struct GammaLeaf{S <: Real, P} <: ShapeLeaf
        shape::S
        scale::Float64
        prior::P
    end
    rebuild(d::GammaLeaf, shape) = Gamma(shape, d.scale)

    # Its estimated field cannot hold the number type of a gradient.
    struct ConcreteLeaf{P} <: ShapeLeaf
        shape::Float64
        scale::Float64
        prior::P
    end
    rebuild(d::ConcreteLeaf, shape) = ConcreteLeaf(shape, d.scale, d.prior)

    # Its estimated shape has no prior of its own: `extra_logprior` scores it.
    struct NoPriorLeaf{S <: Real} <: ShapeLeaf
        shape::S
        scale::Float64
        prior::Nothing
    end
    NoPriorLeaf(shape, scale) = NoPriorLeaf(shape, scale, nothing)
    rebuild(d::NoPriorLeaf, shape) = NoPriorLeaf(shape, d.scale)
    DistributionsInference.estimated_rows(d::NoPriorLeaf) =
        parameter_rows(d)[1:1]
    DistributionsInference.extra_logprior(::NoPriorLeaf, d, x, ::Any) =
        -0.5 * d.shape^2

    # Both parameters are estimated, under dotted names.
    struct TwoParamLeaf{S <: Real, C <: Real}
        shape::S
        scale::C
    end
    Distributions.logpdf(d::TwoParamLeaf, y::Real) =
        logpdf(Gamma(d.shape, d.scale), y)
    DistributionsInference.parameter_rows(d::TwoParamLeaf) = [
        row(Symbol("leaf.shape"), d.shape, LogNormal(log(2.0), 0.2)),
        row(Symbol("leaf.scale"), d.scale, LogNormal(0.0, 0.2)),
    ]
    DistributionsInference.reconstruct_rows(
        ::TwoParamLeaf, x::AbstractVector
    ) = TwoParamLeaf(x[1], x[2])

    shape_prior = LogNormal(log(2.0), 0.2)
    leaf = Leaf(2.0, 1.0, shape_prior)
    gamma_leaf = GammaLeaf(2.0, 1.0, shape_prior)
    fixed_leaf = Leaf(2.0, 1.0, nothing)
    two_leaf = TwoParamLeaf(2.0, 1.0)
    data = [1.5, 2.0, 3.2, 2.8, 1.9, 4.1, 2.5, 3.0]
    no_data(obj, data) = 0.0

    # The log density of `data` for a shape and a scale.
    loglik(shape, scale, y = data) = sum(logpdf.(Gamma(shape, scale), y))

    # A chain of the draws given for each name. A matrix has a column per chain.
    function chain_of(pairs::Pair...; key = Symbol)
        draws = Dict{ParameterOrExtra{<:key}, Matrix}(
            Parameter(name) => values[:, :] for (name, values) in pairs
        )
        niters, nchains = size(first(values(draws)))
        return FlexiChain{key}(niters, nchains, draws)
    end
    empty_chain(niters; key = Symbol) = FlexiChain{key}(
        niters, 1, Dict{ParameterOrExtra{<:key}, Matrix}()
    )

    central_difference(f, x::Real; h = 1.0e-6) = (f(x + h) - f(x - h)) / 2h

    # Run `script` in a new session, where only what it loads is loaded.
    function run_alone(script)
        out = IOBuffer()
        cmd = `$(Base.julia_cmd()) --project=$(Base.active_project())
               --startup-file=no -e $script`
        ok = success(pipeline(cmd; stdout = out, stderr = out))
        ok || println(String(take!(out)))
        return ok
    end

    export _flat_length, estimated_rows, from_inference, logdensity,
        reconstruct_rows, to_chain, to_constrained, to_logdensity,
        to_parameter_distribution, to_parameters, to_turing, to_unconstrained,
        to_wren
    export LogDensityProblems, mean, median
    # Every item needs a law or two.
    for name in names(Distributions)
        @eval export $name
    end
    export Leaf, GammaLeaf, ConcreteLeaf, NoPriorLeaf, TwoParamLeaf
    export row, names_of, values_of, shape_prior, leaf, gamma_leaf,
        fixed_leaf, two_leaf, data, no_data, loglik, chain_of, empty_chain,
        central_difference, run_alone
end

# A maximum a posteriori fit through the public functions.
@testsnippet OptimFit begin
    using Bijectors, Optim, LogDensityProblems
    using DistributionsInference: DistributionsInference as DI

    function optim_fit(
            template, data; method = LBFGS(), options = Optim.Options()
        )
        prob = DI.to_logdensity(template, data; unconstrained = true)
        score(z) = -LogDensityProblems.logdensity(prob, z)
        start = DI.to_unconstrained(prob)
        result = Optim.optimize(score, start, method, options)
        return DI.from_inference(prob, Optim.minimizer(result))
    end
end
