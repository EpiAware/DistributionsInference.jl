@testmodule ArrayRowFixture begin
    using DistributionsInference, Distributions, LinearAlgebra

    # A random walk with a scalar row and a vector row.
    struct WalkFit{S <: Real, V <: AbstractVector}
        sigma::S
        z::V
    end
    function DistributionsInference.parameter_rows(d::WalkFit)
        return [
            (
                name = :sigma, value = d.sigma, prior = LogNormal(-1.0, 0.5),
                support = (0.0, Inf),
            ),
            (
                name = :z, value = d.z, prior = MvNormal(zeros(length(d.z)), I),
                support = (-Inf, Inf),
            ),
        ]
    end
    function DistributionsInference.reconstruct_rows(
            d::WalkFit, x::AbstractVector
        )
        return WalkFit(x[1], x[2:end])
    end
    function walk_loglik(d, y)
        return sum(logpdf.(Poisson.(exp.(cumsum(d.sigma .* d.z))), y))
    end

    # Rows with a matrix that has its own prior per element, a fixed vector,
    # and a number after them.
    priors = [LogNormal(0.0, 0.3) Beta(2, 2); LogNormal(0.2, 0.1) Gamma(2, 1)]
    rows = [
        (
            name = :A, value = [1.0 0.5; 1.0 2.0],
            prior = product_distribution(priors), support = (0.0, Inf),
        ),
        (name = :b, value = [1.0, 2.0], prior = nothing, support = (0.0, Inf)),
        (name = :c, value = 0.5, prior = Beta(2, 3), support = (0.0, 1.0)),
    ]
    none(obj, data) = 0.0

    export WalkFit, walk_loglik, priors, rows, none
end

@testitem "array rows: the log density and the flat layout" setup = [
    ArrayRowFixture,
] begin
    using DistributionsInference, Distributions, LogDensityProblems
    using DistributionsInference: flat_dimension, logdensity, reconstruct_rows,
        to_logdensity

    walk, y = WalkFit(0.3, zeros(3)), [1, 2, 4]
    @test flat_dimension(walk) == 4
    prob = to_logdensity(walk, y; loglik = walk_loglik)
    @test LogDensityProblems.dimension(prob) == 4
    x = [0.4, 0.3, -0.2, 0.7]
    @test logdensity(prob, x) ≈ logpdf(LogNormal(-1.0, 0.5), 0.4) +
        sum(logpdf.(Normal(), x[2:4])) + walk_loglik(WalkFit(0.4, x[2:4]), y)
    @test_throws DimensionMismatch logdensity(prob, x[1:2])

    @test flat_dimension(rows) == 5
    x = [1.1, 0.9, 0.3, 1.7, 0.6]
    A = [1.1 0.3; 0.9 1.7]
    prob = to_logdensity(rows, nothing; loglik = none)
    @test logdensity(prob, x) ≈ sum(logpdf.(priors, A)) +
        logpdf(Beta(2, 3), 0.6)
    @test logdensity(prob, [-1.0; x[2:5]]) == -Inf
    rebuilt = reconstruct_rows(rows, x)
    @test [row.value for row in rebuilt] == [A, [1.0, 2.0], 0.6]
    @test_throws DimensionMismatch reconstruct_rows(rows, x[1:3])
end

@testitem "array rows: the unconstrained scale" setup = [
    ArrayRowFixture,
] begin
    using DistributionsInference, Distributions, Bijectors, ForwardDiff
    using LinearAlgebra: logabsdet
    using DistributionsInference: logdensity, to_constrained, to_logdensity,
        to_unconstrained

    prob = to_logdensity(rows, nothing; loglik = none)
    x = [1.1, 0.9, 0.3, 1.7, 0.6]
    z = to_unconstrained(prob, x)
    @test z ≈ [log(1.1), log(0.9), log(0.3 / 0.7), log(1.7), log(0.6 / 0.4)]
    back, logjac = to_constrained(prob, z)
    @test back ≈ x
    J = ForwardDiff.jacobian(z -> first(to_constrained(prob, z)), z)
    @test logjac ≈ first(logabsdet(J))
    # The start point is the value each row was built with.
    @test first(to_constrained(prob, to_unconstrained(prob))) ≈
        [1.0, 1.0, 0.5, 2.0, 0.5]
    # So far out that one element rounds onto the edge of its support.
    far = to_logdensity(
        rows, nothing; loglik = none, unconstrained = true
    )
    @test logdensity(far, [0.0, 0.0, 800.0, 0.0, 0.0]) == -Inf

    # The entries of a simplex are not free to vary one by one.
    simplex = [
        (
            name = :p, value = fill(1 / 3, 3), prior = Dirichlet(3, 1.0),
            support = (0.0, 1.0),
        ),
    ]
    prob = to_logdensity(simplex, nothing; loglik = none)
    @test_throws "Dirichlet" to_constrained(prob, zeros(3))
    @test_throws "Dirichlet" to_unconstrained(prob)
end

@testitem "array rows: the prior must have the size of the value" begin
    using DistributionsInference, Distributions
    using DistributionsInference: to_logdensity

    row(prior) = [(name = :w, value = ones(2), prior, support = (0.0, Inf))]
    for prior in (
            LogNormal(), product_distribution(fill(LogNormal(), 3)),
            product_distribution(fill(LogNormal(), 1, 2)),
        )
        @test_throws "the prior of :w has size" to_logdensity(
            row(prior), nothing
        )
    end
    # A default prior is given to each element.
    filled = only(with_priors(row(nothing)))
    positive = truncated(Normal(1.0, 1.0); lower = 0)
    @test logpdf(filled.prior, [0.5, 2.0]) ≈ logpdf(positive, 0.5) +
        logpdf(positive, 2.0)
end

@testitem "array rows: a prior scored by extra_logprior" begin
    using DistributionsInference, Distributions, Bijectors
    using DistributionsInference: to_logdensity
    using DistributionsInference: DistributionsInference as DI

    # The steps of the walk are scored as a whole, at the estimated scale.
    struct CentredWalk{S <: Real, V <: AbstractVector}
        sigma::S
        x::V
    end
    DI.parameter_rows(d::CentredWalk) = [
        (
            name = :sigma, value = d.sigma, prior = LogNormal(),
            support = (0.0, Inf),
        ),
        (name = :x, value = d.x, prior = nothing, support = (0.0, Inf)),
    ]
    DI.estimated_rows(d::CentredWalk) = parameter_rows(d)
    DI.reconstruct_rows(d::CentredWalk, x::AbstractVector) =
        CentredWalk(x[1], x[2:end])
    DI.extra_logprior(::CentredWalk, d, x, state) =
        sum(logpdf.(LogNormal(0.0, d.sigma), d.x))

    prob = to_logdensity(
        CentredWalk(1.0, ones(2)), nothing; loglik = (d, data) -> 0.0
    )
    @test DI.logdensity(prob, [0.5, 1.2, 0.8]) ≈ logpdf(LogNormal(), 0.5) +
        sum(logpdf.(LogNormal(0.0, 0.5), [1.2, 0.8]))
    @test first(DI.to_constrained(prob, zeros(3))) ≈ ones(3)
end

@testitem "array rows: draws read back as arrays" setup = [
    ArrayRowFixture,
] begin
    using DistributionsInference, Distributions, Bijectors, Random, Statistics
    using DistributionsInference: from_inference, to_chain,
        to_parameter_distribution, to_parameters

    rng = Xoshiro(1)
    draws = rand(rng, 5, 40)
    chain = to_chain(rows, draws; nchains = 2)
    params = to_parameters(rows, chain)
    @test keys(params) == (:A, :c)
    @test params.A[3] == reshape(draws[1:4, 3], 2, 2)
    @test params.c == draws[5, :]
    fitted = from_inference(rows, chain, mean)
    @test fitted[1].value ≈ reshape(mean(draws[1:4, :]; dims = 2), 2, 2)
    @test fitted[2].value == [1.0, 2.0]
    each = from_inference(rows, chain; each = true)
    @test each[7][1].value == reshape(draws[1:4, 7], 2, 2)

    gaussian = to_parameter_distribution(rows, chain)
    @test mean(gaussian)[1] ≈ mean(log.(draws[1, :]))
    @test mean(gaussian)[5] ≈ mean(log.(draws[5, :] ./ (1 .- draws[5, :])))
end

@testitem "array rows: a concretely typed array field is refused under AD" begin
    using DistributionsInference, Distributions, ForwardDiff
    using DistributionsInference: to_logdensity
    using DistributionsInference: DistributionsInference as DI

    struct ConcreteArrayFit
        z::Vector{Float64}
    end
    DI.parameter_rows(d::ConcreteArrayFit) = [
        (
            name = :z, value = d.z, prior = MvNormal(zeros(2), [1.0, 1.0]),
            support = (-Inf, Inf),
        ),
    ]
    DI.reconstruct_rows(::ConcreteArrayFit, x::AbstractVector) =
        ConcreteArrayFit(x)
    prob = to_logdensity(
        ConcreteArrayFit(zeros(2)), nothing; loglik = (d, data) -> 0.0
    )
    @test DI.logdensity(prob, zeros(2)) ≈ -log(2pi)
    @test_throws ArgumentError ForwardDiff.gradient(
        x -> DI.logdensity(prob, x), zeros(2)
    )
end

@testitem "array rows: a Turing model has one site per row" setup = [
    ArrayRowFixture,
] begin
    using DistributionsInference, Distributions, DynamicPPL, Turing, Random
    using DistributionsInference: to_parameters
    using DistributionsInference: from_inference, logdensity, to_logdensity,
        to_turing
    using FlexiChains: FlexiChain

    walk, y = WalkFit(0.3, zeros(3)), [1, 2, 4]
    model = to_turing(walk, y; loglik = walk_loglik)
    prob = to_logdensity(walk, y; loglik = walk_loglik)
    z = [0.3, -0.2, 0.7]
    given = DynamicPPL.condition(
        model, @varname(d.sigma) => 0.4, @varname(d.z) => z
    )
    @test DynamicPPL.logjoint(given, DynamicPPL.VarInfo(given)) ≈
        logdensity(prob, [0.4; z])

    chain = sample(
        Xoshiro(1), model, NUTS(), 20;
        chain_type = FlexiChain{VarName}, progress = false
    )
    params = to_parameters(walk, chain)
    @test keys(params) == (:sigma, :z)
    @test all(z -> length(z) == 3, params.z)
    @test from_inference(walk, chain, mean).z ≈ mean(params.z)
end

@testitem "array rows: a Wren model" setup = [ArrayRowFixture] begin
    using DistributionsInference, Distributions, Wren, ForwardDiff, Random
    using DistributionsInference: to_parameters
    using DistributionsInference: from_inference, logdensity, to_logdensity,
        to_wren

    walk, y = WalkFit(0.3, zeros(3)), [1, 2, 4]
    model = to_wren(walk, y; loglik = walk_loglik)
    prob = to_logdensity(walk, y; loglik = walk_loglik)
    z = [0.3, -0.2, 0.7]
    point = Wren.VarNamedTuple(Dict(Wren.@vn(θ) => (sigma = 0.4, z = z)))
    @test Wren.logjoint(model, point) ≈ logdensity(prob, [0.4; z])

    chain = Wren.nuts(
        Xoshiro(1), model, 20, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    params = to_parameters(walk, chain)
    @test all(z -> length(z) == 3, params.z)
    @test from_inference(walk, chain, mean).z ≈ mean(params.z)
end
