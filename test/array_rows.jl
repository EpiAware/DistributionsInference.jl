# Rows whose value is an array.

@testsnippet ArrayRows begin
    using LinearAlgebra: I

    # A random walk with a number and a vector.
    struct WalkFit{S <: Real, V <: AbstractVector}
        sigma::S
        z::V
    end
    InferenceAdapters.parameter_rows(d::WalkFit) = [
        row(:sigma, d.sigma, LogNormal(-1.0, 0.5)),
        row(:z, d.z, MvNormal(zeros(length(d.z)), I), (-Inf, Inf)),
    ]
    InferenceAdapters.reconstruct_rows(::WalkFit, x::AbstractVector) =
        WalkFit(x[1], x[2:end])
    walk_loglik(d, y) = sum(logpdf.(Poisson.(exp.(cumsum(d.sigma .* d.z))), y))
    walk, counts = WalkFit(0.3, zeros(3)), [1, 2, 4]
    walk_prob = to_logdensity(walk, counts; loglik = walk_loglik)
    walk_x = [0.4, 0.3, -0.2, 0.7]

    # A matrix with its own prior per element, a fixed vector, and a number.
    priors = [LogNormal(0.0, 0.3) Beta(2, 2); LogNormal(0.2, 0.1) Gamma(2, 1)]
    rows = [
        row(:A, [1.0 0.5; 1.0 2.0], product_distribution(priors)),
        row(:b, [1.0, 2.0]), row(:c, 0.5, Beta(2, 3), (0.0, 1.0)),
    ]
    rows_prob = to_logdensity(rows, nothing; loglik = no_data)
    rows_x = [1.1, 0.9, 0.3, 1.7, 0.6]
end

@testitem "array rows: the log density and the flat layout" setup = [
    Fits, ArrayRows,
] begin
    @test _flat_length(walk) == LogDensityProblems.dimension(walk_prob) == 4
    @test logdensity(walk_prob, walk_x) ≈ logpdf(LogNormal(-1.0, 0.5), 0.4) +
        sum(logpdf.(Normal(), walk_x[2:4])) +
        walk_loglik(WalkFit(0.4, walk_x[2:4]), counts)
    @test_throws DimensionMismatch logdensity(walk_prob, walk_x[1:2])

    A = [1.1 0.3; 0.9 1.7]
    @test _flat_length(rows) == 5
    @test logdensity(rows_prob, rows_x) ≈ sum(logpdf.(priors, A)) +
        logpdf(Beta(2, 3), 0.6)
    @test logdensity(rows_prob, [-1.0; rows_x[2:5]]) == -Inf
    @test values_of(reconstruct_rows(rows, rows_x)) == [A, [1.0, 2.0], 0.6]
    @test_throws DimensionMismatch reconstruct_rows(rows, rows_x[1:3])
end

@testitem "array rows: the unconstrained scale" setup = [
    Fits, ArrayRows,
] begin
    using Bijectors, ForwardDiff
    using LinearAlgebra: logabsdet

    z = to_unconstrained(rows_prob, rows_x)
    @test z ≈ [log(1.1), log(0.9), log(0.3 / 0.7), log(1.7), log(0.6 / 0.4)]
    back, logjac = to_constrained(rows_prob, z)
    @test back ≈ rows_x
    J = ForwardDiff.jacobian(z -> first(to_constrained(rows_prob, z)), z)
    @test logjac ≈ first(logabsdet(J))
    # The start point is the value each row was built with.
    @test first(to_constrained(rows_prob, to_unconstrained(rows_prob))) ≈
        [1.0, 1.0, 0.5, 2.0, 0.5]
    # So far out that one element rounds onto the edge of its support.
    far = to_logdensity(rows, nothing; loglik = no_data, unconstrained = true)
    @test logdensity(far, [0.0, 0.0, 800.0, 0.0, 0.0]) == -Inf

    # The entries of a simplex are not free to vary one by one.
    simplex = [row(:p, fill(1 / 3, 3), Dirichlet(3, 1.0), (0.0, 1.0))]
    prob = to_logdensity(simplex, nothing; loglik = no_data)
    @test_throws "Dirichlet" to_constrained(prob, zeros(3))
    @test_throws "Dirichlet" to_unconstrained(prob)
end

@testitem "array rows: the prior must have the size of the value" setup = [
    Fits,
] begin
    weights(prior) = [row(:w, ones(2), prior)]
    for prior in (
            product_distribution(fill(LogNormal(), 3)),
            product_distribution(fill(LogNormal(), 1, 2)),
        )
        @test_throws "the prior of :w has size" to_logdensity(
            weights(prior), nothing
        )
    end
    # A default prior is given to each element.
    filled = only(with_priors(weights(nothing)))
    positive = truncated(Normal(1.0, 1.0); lower = 0)
    @test logpdf(filled.prior, [0.5, 2.0]) ≈ sum(logpdf.(positive, [0.5, 2.0]))
end

@testitem "array rows: a prior scored by extra_logprior" setup = [
    Fits,
] begin
    using Bijectors

    # The steps of the walk are scored as a whole, at the estimated scale.
    struct CentredWalk{S <: Real, V <: AbstractVector}
        sigma::S
        x::V
    end
    InferenceAdapters.parameter_rows(d::CentredWalk) =
        [row(:sigma, d.sigma, LogNormal()), row(:x, d.x)]
    InferenceAdapters.estimated_rows(d::CentredWalk) = parameter_rows(d)
    InferenceAdapters.reconstruct_rows(::CentredWalk, x::AbstractVector) =
        CentredWalk(x[1], x[2:end])
    InferenceAdapters.extra_logprior(::CentredWalk, d, x, state) =
        sum(logpdf.(LogNormal(0.0, d.sigma), d.x))

    prob = to_logdensity(
        CentredWalk(1.0, ones(2)), nothing; loglik = no_data
    )
    @test logdensity(prob, [0.5, 1.2, 0.8]) ≈ logpdf(LogNormal(), 0.5) +
        sum(logpdf.(LogNormal(0.0, 0.5), [1.2, 0.8]))
    @test first(to_constrained(prob, zeros(3))) ≈ ones(3)
end

@testitem "array rows: draws read back as arrays" setup = [
    Fits, ArrayRows,
] begin
    using Bijectors, Random

    draws = rand(Xoshiro(1), 5, 40)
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

    law = to_parameter_distribution(rows, chain)
    @test InferenceAdapters.parameter_names(law) == [:A, :c]
    @test mean(law.normal)[1] ≈ mean(log.(draws[1, :]))
    @test mean(law.normal)[5] ≈
        mean(log.(draws[5, :] ./ (1 .- draws[5, :])))
end

@testitem "array rows: a concretely typed array field is refused under AD" setup =
    [Fits] begin
    using ForwardDiff

    struct ConcreteArrayFit
        z::Vector{Float64}
    end
    InferenceAdapters.parameter_rows(d::ConcreteArrayFit) =
        [row(:z, d.z, MvNormal(zeros(2), [1.0, 1.0]), (-Inf, Inf))]
    InferenceAdapters.reconstruct_rows(
        ::ConcreteArrayFit, x::AbstractVector
    ) = ConcreteArrayFit(x)
    prob = to_logdensity(
        ConcreteArrayFit(zeros(2)), nothing; loglik = no_data
    )
    @test logdensity(prob, zeros(2)) ≈ -log(2pi)
    @test_throws ArgumentError ForwardDiff.gradient(
        x -> logdensity(prob, x), zeros(2)
    )
end

@testitem "array rows: Turing and Wren models" setup = [
    Fits, ArrayRows,
] begin
    using DynamicPPL, ForwardDiff, Random, Turing
    using FlexiChains: FlexiChain
    using Wren: Wren

    expected, z = logdensity(walk_prob, walk_x), walk_x[2:4]
    model = to_turing(walk, counts; loglik = walk_loglik)
    given = DynamicPPL.condition(
        model, @varname(d.sigma) => walk_x[1], @varname(d.z) => z
    )
    @test DynamicPPL.logjoint(given, DynamicPPL.VarInfo(given)) ≈ expected
    turing_chain = sample(
        Xoshiro(1), model, NUTS(), 20;
        chain_type = FlexiChain{VarName}, progress = false
    )

    model = to_wren(walk, counts; loglik = walk_loglik)
    point = Wren.@vnt begin
        θ.sigma := walk_x[1]
        θ.z := z
    end
    @test Wren.logjoint(model, point) ≈ expected
    wren_chain = Wren.nuts(
        Xoshiro(1), model, 20, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )

    for chain in (turing_chain, wren_chain)
        params = to_parameters(walk, chain)
        @test keys(params) == (:sigma, :z)
        @test all(z -> length(z) == 3, params.z)
        @test from_inference(walk, chain, mean).z ≈ mean(params.z)
    end
end

@testitem "rows of any mix join to one vector" begin
    using InferenceAdapters: _flatten

    rows = (1, view([2.0, 3.0], :), 4.0f0, [5.0 7.0; 6.0 8.0])
    @test @inferred(_flatten(rows)) == 1.0:8.0
    @test _flatten(collect(Any, rows)) == 1.0:8.0
    @test @inferred(_flatten((1.0f0, 2.0f0))) isa Vector{Float32}
    @test @inferred(_flatten(ntuple(float, Val(40)))) == 1.0:40.0
    @test _flatten(()) == _flatten([]) == Float64[]
end

@testitem "one prior for every element of an array" setup = [Fits] begin
    using DynamicPPL, ForwardDiff, Wren

    laws = (LogNormal(), Uniform(0.0, 4.0), Normal())
    for size in ((3,), (2, 3)), law in laws
        one, each = map((law, product_distribution(fill(law, size)))) do prior
            [row(:A, ones(size), prior)]
        end
        x = 0.5 .+ (1:prod(size)) ./ 10
        prob, spelled = to_logdensity.((one, each), nothing; loglik = no_data)
        @test Base.size(only(prob.flat_priors)) == size
        @test logdensity(prob, x) ≈ logdensity(spelled, x)
        values = Wren.@vnt begin
            θ.A := reshape(x, size)
        end
        wren = to_wren(one, nothing; loglik = no_data)
        @test Wren.logjoint(wren, values) ≈ logdensity(prob, x)
        turing = to_turing(one, nothing; loglik = no_data)
        @test LogDensityProblems.logdensity(
            DynamicPPL.LogDensityFunction(turing), x
        ) ≈ logdensity(prob, x)
    end

    # Priors that are equal for now can depend on different numbers.
    function score(means)
        priors = product_distribution(LogNormal.(means, 1.0))
        rows = [row(:A, ones(2), priors)]
        prob = to_logdensity(rows, nothing; loglik = no_data)
        return logdensity(prob, [1.0, 2.0])
    end
    @test ForwardDiff.gradient(score, [0.3, 0.3]) ≈ log.([1.0, 2.0]) .- 0.3
end

@testitem "a row with no prior starts near its value" setup = [Fits] begin
    using DynamicPPL, Random, Wren
    using FlexiChains: FlexiChains

    # Every parameter is estimated, with or without a prior.
    struct Held{R}
        rows::R
    end
    InferenceAdapters.parameter_rows(d::Held) = d.rows
    InferenceAdapters.estimated_rows(d::Held) = d.rows
    InferenceAdapters.reconstruct_rows(d::Held, x::AbstractVector) =
        copy(x)

    series = 230 .* exp.(0.3 .* sin.((1:200) ./ 12))
    held = Held(
        [
            row(:series, series), row(:real, -40.0, nothing, (-Inf, Inf)),
            row(:share, 0.98, nothing, (0.0, 1.0)),
            row(:below, 2.5, nothing, (-Inf, 3.0)),
            row(:edge, 0.0), row(:own, 5.0, Normal(100.0, 1.0), (-Inf, Inf)),
        ]
    )
    Wren.@wren function outer(part)
        law = inner ~ part
        return law
    end
    @model function larger(part)
        law ~ to_submodel(part)
        return law
    end
    no_score(law, data) = 0.0
    wren = to_wren(held, nothing; loglik = no_score)
    turing = to_turing(held, nothing; loglik = no_score)
    simulated(model, rng) = Wren.simulate(model, rng).return_value
    draws = (
        rng -> simulated(wren, rng),
        rng -> simulated(outer(to_wren(held)), rng),
        rng -> turing(rng), rng -> larger(to_turing(held))(rng),
    )
    for draw in draws
        x, again = draw(Xoshiro(1)), draw(Xoshiro(2))
        @test x != again
        near, real, share, below, edge, own = x[1:200], x[201:205]...
        @test all(abs.(log.(near ./ series)) .< 0.5)
        @test maximum(abs, log.(near ./ series)) > 0.1
        @test abs(real + 40) < 0.5
        @test 0.96 < share < 0.99
        @test 2 < below < 3
        # There is no near on the edge of the support.
        @test edge > 0
        # A prior is drawn from.
        @test abs(own - 100) < 6
    end
end

@testitem "array rows: a prior of another package over the real line" setup =
    [Fits] begin
    using Bijectors, DynamicPPL, Random, Turing, Wren
    using InferenceAdapters: parameter_names

    # Heavy tails for the first value and normal ones for the rest. No package
    # that changes scales knows this type.
    struct Slopes <: ContinuousMultivariateDistribution
        n::Int
    end
    Base.length(d::Slopes) = d.n
    Distributions._logpdf(d::Slopes, x::AbstractVector{<:Real}) =
        logpdf(TDist(3), x[1]) + sum(logpdf.(Normal(), x[2:end]))
    Distributions._rand!(rng::AbstractRNG, d::Slopes, x::AbstractVector) =
        randn!(rng, x)
    InferenceAdapters.prior_limits(::Slopes) = (-Inf, Inf)
    rows(prior) = [
        row(:fixed, zeros(3), prior, (-Inf, Inf)),
        row(:s, 1.0, Exponential(1.0), (0.0, Inf)),
    ]
    score(rows, y) = sum(logpdf.(Normal(rows[1].value[1], rows[2].value), y))

    x, y = [0.1, 0.2, -0.3, 0.9], [0.3, 0.4]
    z = [x[1:3]; log(0.9)]
    wide = rows(Slopes(3))
    prob = to_logdensity(wide, y; loglik = score)
    expected = logpdf(Slopes(3), x[1:3]) + logpdf(Exponential(), 0.9) +
        sum(logpdf.(Normal(0.1, 0.9), y))
    @test logdensity(prob, x) ≈ expected
    back, logjac = to_constrained(prob, z)
    @test back ≈ x
    @test logjac ≈ log(0.9)
    @test to_unconstrained(prob, x) ≈ z

    model = to_turing(wide, y; loglik = score)
    linked = DynamicPPL.LogDensityFunction(
        model, DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll()
    )
    @test LogDensityProblems.logdensity(linked, z) ≈ expected + log(0.9)
    @test length(rand(Xoshiro(1), model)[@varname(d.fixed)]) == 3
    chain = Wren.nuts(
        Xoshiro(1), to_wren(wide, y; loglik = score), 20, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    @test length(to_parameters(wide, chain).fixed[1]) == 3

    # Each value is free, so the prior can be left out and a fit passed on.
    plain = to_logdensity(wide, y; loglik = score, priors = false)
    @test logdensity(plain, x) ≈ sum(logpdf.(Normal(0.1, 0.9), y))
    draws = [randn(Xoshiro(1), 3, 30); exp.(randn(Xoshiro(2), 1, 30))]
    @test parameter_names(to_parameter_distribution(wide, draws)) ==
        [:fixed, :s]

    # A row over the whole line can have a prior that is not.
    cut = truncated(Normal(); lower = 0.0)
    for prior in (cut, product_distribution([cut, Normal(), cut]))
        half = rows(prior)
        prob = to_logdensity(half, y; loglik = score)
        inside, logjac = to_constrained(prob, z)
        @test inside[1] > 0 && inside[3] > 0
        chain = Wren.nuts(
            Xoshiro(1), to_wren(half, y; loglik = score), 20, 1;
            adtype = Wren.AutoForwardDiff(), progress = false
        )
        @test all(b -> b[1] > 0 && b[3] > 0, to_parameters(half, chain).fixed)
        linked = DynamicPPL.LogDensityFunction(
            to_turing(half, y; loglik = score),
            DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll()
        )
        @test LogDensityProblems.logdensity(linked, z) ≈
            logdensity(prob, inside) + logjac
    end
end

@testitem "array rows: a prior of its own for each element" setup = [Fits] begin
    using Bijectors, DynamicPPL, Random, Turing, Wren

    heavy, half = 2.5 * TDist(3), truncated(Normal(); lower = 0.0)
    below, share = truncated(Normal(); upper = 1.0), Uniform(-1.0, 3.0)
    score(rows, y) = sum(logpdf.(Normal(sum(rows[1].value), rows[2].value), y))
    y = [0.3, 0.4]
    for priors in (
            [heavy, Normal(), Normal()], [heavy, half, Normal()],
            [heavy, share, below], [Normal(), Normal(0.0, 2.0)], [heavy],
            [heavy half; share Normal()],
        )
        rows(prior) = [
            row(:b, zeros(size(priors)), prior, (-Inf, Inf)),
            row(:s, 1.0, Exponential(1.0), (0.0, Inf)),
        ]
        # The array is the same as the product.
        for prior in (priors, product_distribution(priors))
            each = rows(prior)
            prob = to_logdensity(each, y; loglik = score)
            z = [0.2 .* (1:length(priors)); -0.1]
            x, logjac = to_constrained(prob, z)
            @test all(splat(insupport), zip(priors, x))
            @test to_unconstrained(prob, x) ≈ z
            expected = sum(splat(logpdf), zip(priors, x)) +
                logpdf(Exponential(), last(x)) +
                sum(logpdf.(Normal(sum(x[1:(end - 1)]), last(x)), y))
            @test logdensity(prob, x) ≈ expected

            linked = DynamicPPL.LogDensityFunction(
                to_turing(each, y; loglik = score),
                DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll()
            )
            @test LogDensityProblems.logdensity(linked, z) ≈ expected + logjac
            wren = Wren.VecModel(
                to_wren(each, y; loglik = score), Wren.AutoForwardDiff()
            )
            @test first(Wren.lp_and_grad(wren, z)) ≈ expected + logjac
            drawn = rand(Xoshiro(1), to_turing(each, y; loglik = score))
            @test size(drawn[@varname(d.b)]) == size(priors)
            chain = Wren.nuts(
                Xoshiro(1), to_wren(each, y; loglik = score), 10, 1;
                adtype = Wren.AutoForwardDiff(), progress = false
            )
            fitted = to_parameters(each, chain).b
            @test all(b -> all(splat(insupport), zip(priors, b)), fitted)
        end
    end

    fixed(prior) = [row(:b, zeros(2), prior, (-Inf, Inf))]
    @test_throws [":b", "size (3,)"] to_logdensity(
        fixed([heavy, half, half]), y; loglik = no_data
    )
    @test_throws [":b", "array", "MvNormal"] to_logdensity(
        fixed([heavy, MvNormal([1.0;;])]), y; loglik = no_data
    )
end

@testitem "array rows: a prior of another package with limits" setup =
    [Fits] begin
    using Bijectors, Random, Wren

    # A share for each place and a number over the line, scored together.
    struct Mixed <: ContinuousMultivariateDistribution end
    Base.length(::Mixed) = 3
    Distributions._logpdf(::Mixed, x::AbstractVector{<:Real}) =
        logpdf(Beta(2.0, 3.0), x[1]) + logpdf(Normal(), x[2]) +
        logpdf(Exponential(), x[3] - 1.0)
    Distributions._rand!(rng::AbstractRNG, ::Mixed, x::AbstractVector) =
        copyto!(x, [rand(rng), randn(rng), 1 + randexp(rng)])
    InferenceAdapters.prior_limits(::Mixed) =
        ([0.0, -Inf, 1.0], [1.0, Inf, Inf])
    prob = to_logdensity(
        [row(:m, [0.5, 0.0, 2.0], Mixed(), nothing)], data; loglik = no_data
    )
    z = [0.4, -0.7, 0.3]
    x, logjac = to_constrained(prob, z)
    @test x ≈ [1 / (1 + exp(-0.4)), -0.7, 1.0 + exp(0.3)]
    @test logjac ≈ log(x[1] * (1 - x[1])) + 0.3
    wren = Wren.VecModel(
        to_wren(prob.obj, data; loglik = no_data), Wren.AutoForwardDiff()
    )
    @test first(Wren.lp_and_grad(wren, z)) ≈ logpdf(Mixed(), x) + logjac

    struct Wrong <: ContinuousMultivariateDistribution end
    Base.length(::Wrong) = 3
    InferenceAdapters.prior_limits(::Wrong) = ([0.0, 0.0], Inf)
    @test_throws ["DimensionMismatch", "prior_limits"] to_logdensity(
        [row(:m, zeros(3), Wrong(), (0.0, Inf))], data; loglik = no_data
    )
end
