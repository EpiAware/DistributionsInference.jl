# A fitted result as one law over named parameters, and as the prior of another
# fit.

@testsnippet Fitted begin
    using Bijectors, Random
    using InferenceAdapters: parameter_names

    # Correlated draws of a shape and a scale.
    function correlated(n = 200)
        z = randn(Xoshiro(1), 2, n)
        return exp.(
            [0.7 .+ 0.1 .* z[1, :] 0.1 .- 0.08 .* z[1, :] .+
                0.05 .* z[2, :]]'
        )
    end
    law = to_parameter_distribution(Gamma(2.0, 1.0), correlated())
end

@testitem "a fitted law is on the scale of the parameters" setup = [
    Fits, Fitted,
] begin
    using Statistics: cor, std

    @test parameter_names(law) == [:alpha, :theta]
    @test length(law) == 2
    @test law.ndraws == 200

    # Both ranges are positive, so it is a multivariate log-normal.
    same = MvLogNormal(law.normal)
    for x in ([2.0, 1.1], [1.0, 3.0])
        @test logpdf(law, x) ≈ logpdf(same, x)
        @test insupport(law, x)
    end
    for x in ([-1.0, 1.0], [0.0, 1.0], [2.0, Inf])
        @test logpdf(law, x) == -Inf
        @test !insupport(law, x)
    end

    draws = rand(Xoshiro(2), law, 20_000)
    @test size(draws) == (2, 20_000)
    @test all(>(0), draws)
    observed = correlated()
    @test vec(mean(draws; dims = 2)) ≈ vec(mean(observed; dims = 2)) rtol =
        0.01
    @test vec(std(draws; dims = 2)) ≈ vec(std(observed; dims = 2)) rtol = 0.05
    @test cor(draws')[1, 2] ≈ cor(observed')[1, 2] atol = 0.05

    for summary in (mean, var, cov, std)
        @test_throws ["ArgumentError", "from draws"] summary(law)
    end
end

@testitem "a fitted law keeps each range, whatever the prior" setup = [
    Fits, Fitted,
] begin
    # A probability, a value with no range, one with an upper end and an array.
    rows = [
        row(:p, 0.3, Uniform(0.2, 0.4), (0.0, 1.0)),
        row(:m, 0.0, Normal(), (-Inf, Inf)),
        row(:u, -1.0, truncated(Normal(); upper = 2.0), (-Inf, 2.0)),
        row(:a, [1.0, 2.0], LogNormal(), (0.0, Inf)),
    ]
    prob = to_logdensity(rows, nothing; loglik = (law, data) -> 0.0)
    start = to_unconstrained(prob, [0.3, 0.0, -1.0, 1.0, 2.0])
    draws = reduce(
        hcat, [
            first(to_constrained(prob, start .+ 0.2 .* randn(Xoshiro(i), 5)))
                for i in 1:50
        ]
    )
    law = to_parameter_distribution(rows, draws)
    @test parameter_names(law) == [:p, :m, :u, :a]
    @test length(law) == 5

    # The change of scale written out by hand.
    x = [0.25, 0.4, -1.5, 0.7, 3.0]
    z = [log(0.25 / 0.75), 0.4, log(3.5), log(0.7), log(3.0)]
    slope = -log(0.25 * 0.75) - log(3.5) - log(0.7) - log(3.0)
    flip = [1.0, 1.0, sign(law.normal.μ[3]) * sign(log(3.0)), 1.0, 1.0]
    @test logpdf(law, x) ≈ logpdf(law.normal, flip .* z) + slope

    # A value past the prior of the first fit is still in range.
    @test isfinite(logpdf(law, [0.9, 0.4, -1.5, 0.7, 3.0]))
    inside = eachcol(rand(Xoshiro(3), law, 1000))
    @test all(d -> 0 < d[1] < 1 && d[3] < 2 && all(>(0), d[4:5]), inside)

    # Values tied together have no scale of their own each.
    tied = [row(:w, [0.4, 0.6], Dirichlet(2, 1.0), (0.0, 1.0))]
    @test_throws ["ArgumentError", "`w`", "Dirichlet"] begin
        to_parameter_distribution(tied, [0.4 0.5 0.3; 0.6 0.5 0.7])
    end
end

@testitem "a joint law is the prior of the parameters it names" setup = [
    Fits, Fitted,
] begin
    using DynamicPPL, Turing, Wren

    template = with_priors(Gamma(5.0, 5.0), law)
    prob = to_logdensity(template, data)
    x = [2.0, 1.1]
    expected = logpdf(law, x) + loglik(x...)
    @test logdensity(prob, x) ≈ expected
    # The model form scores the same.
    turing = DynamicPPL.LogDensityFunction(to_turing(template, data))
    @test LogDensityProblems.logdensity(turing, x) ≈ expected
    values = Wren.@vnt begin
        θ.alpha := x[1]
        θ.theta := x[2]
    end
    @test Wren.logjoint(to_wren(template, data), values) ≈ expected
    # It is left out with the other priors.
    plain = to_logdensity(template, data; priors = false)
    @test logdensity(plain, x) ≈ loglik(x...)

    # A fit starts in the middle of the law, not at the template.
    middle = exp.(law.normal.μ)
    @test values_of(estimated_rows(template)) ≈ middle
    @test params(from_inference(prob, x)) == (2.0, 1.1)

    # One parameter keeps a prior of its own.
    one = to_parameter_distribution(
        with_priors(Gamma(2.0, 1.0); theta = nothing), correlated()[1:1, :]
    )
    @test parameter_names(one) == [:alpha]
    mixed = with_priors(Gamma(2.0, 1.0), one; theta = LogNormal(0.0, 0.3))
    @test logdensity(to_logdensity(mixed, data), x) ≈
        logpdf(one, x[1:1]) + logpdf(LogNormal(0.0, 0.3), 1.1) + loglik(x...)
    # The other can be held.
    held = with_priors(Gamma(2.0, 1.0), one; theta = nothing)
    @test logdensity(to_logdensity(held, data), [2.0]) ≈
        logpdf(one, [2.0]) + loglik(2.0, 1.0)
end

@testitem "the order of the names is that of the law" setup = [
    Fits, Fitted,
] begin
    # The same names in the other order, and one with no middle to start from.
    struct Backwards <: ContinuousMultivariateDistribution end
    Base.length(::Backwards) = 2
    Distributions._logpdf(::Backwards, x::AbstractVector{<:Real}) =
        logpdf(Exponential(1.0), x[1]) + logpdf(Exponential(9.0), x[2])
    InferenceAdapters.parameter_names(::Backwards) = (:theta, :alpha)

    template = with_priors(Gamma(2.0, 1.0), Backwards())
    @test logdensity(to_logdensity(template, data), [3.0, 0.5]) ≈
        logpdf(Exponential(1.0), 0.5) + logpdf(Exponential(9.0), 3.0) +
        loglik(3.0, 0.5)
    @test values_of(estimated_rows(template)) == [2.0, 1.0]
end

@testitem "a joint law goes to one part of a tree" setup = [
    Fits, Fitted, Trees,
] begin
    free = uncertain(
        Gamma(2.0, 1.0); alpha = LogNormal(), theta = LogNormal(0.0, 0.5)
    )
    tree = sequential(:onset => free, :death => free)
    template = with_priors(tree, :death => law)
    @test names_of(estimated_rows(template)) ==
        names_of(estimated_rows(tree))
    record = [[1.0, 2.0]]
    x = [1.5, 0.8, 2.0, 1.1]
    own(x) = logpdf(LogNormal(), x[1]) + logpdf(LogNormal(0.0, 0.5), x[2])
    # Both have the same likelihood, so the priors are the difference.
    @test logdensity(to_logdensity(template, record), x) -
        logdensity(to_logdensity(tree, record), x) ≈
        logpdf(law, x[3:4]) - own(x[3:4])
    # A second law for the other part.
    both = with_priors(tree, :death => law, :onset => law)
    added = with_priors(template, :onset => law)
    @test logdensity(to_logdensity(both, record), x) ≈
        logdensity(to_logdensity(added, record), x)
    @test logdensity(to_logdensity(both, record), x) -
        logdensity(to_logdensity(template, record), x) ≈
        logpdf(law, x[1:2]) - own(x[1:2])
end

@testitem "a joint law covers parameters that are vectors, in groups" setup = [
    Fits, Fitted,
] begin
    # Coefficients, and a group with a spread and a value for each member.
    struct Terms
        n::Int
    end
    InferenceAdapters.parameter_rows(t::Terms) = [
        row(:fixed, zeros(2), MvNormal([1.0 0.2; 0.2 1.0]), (-Inf, Inf)),
        row(Symbol("place.σ"), 0.5, Exponential(1.0), (0.0, Inf)),
        row(
            Symbol("place.z"), zeros(t.n),
            product_distribution(fill(Normal(), t.n)), (-Inf, Inf)
        ),
        row(:noise, 1.0, Exponential(1.0), (0.0, Inf)),
    ]
    InferenceAdapters.reconstruct_rows(t::Terms, x::AbstractVector) =
        (; fixed = x[1:2], place = x[3] .* x[4:(3 + t.n)], noise = last(x))
    score(law, y) = sum(
        logpdf.(Normal.(sum(law.fixed) .+ law.place, law.noise), y)
    )

    y = [0.3, -0.2, 1.1]
    prob = to_logdensity(Terms(3), y; loglik = score)
    z = 0.2 .* randn(Xoshiro(4), 7, 60)
    draws = reduce(hcat, [first(to_constrained(prob, c)) for c in eachcol(z)])
    names = [:fixed, Symbol("place.σ"), Symbol("place.z"), :noise]

    # One law over all of them.
    all_of_them = to_parameter_distribution(Terms(3), draws)
    @test parameter_names(all_of_them) == names
    template = with_priors(Terms(3), all_of_them)
    next = to_logdensity(template, y; loglik = score)
    x = draws[:, 5]
    fitted = reconstruct_rows(Terms(3), x)
    @test logdensity(next, x) ≈ logpdf(all_of_them, x) + score(fitted, y)
    @test reduce(vcat, values_of(estimated_rows(template))) ≈
        first(to_constrained(prob, all_of_them.normal.μ))
    @test from_inference(next, x) == fitted

    # A law over some of them leaves the others with their own priors.
    struct Some <: ContinuousMultivariateDistribution end
    Base.length(::Some) = 4
    Distributions._logpdf(::Some, x::AbstractVector{<:Real}) =
        logpdf(MvNormal([1.0 0.0; 0.0 4.0]), x[2:3]) - x[1] - 2 * x[4]
    InferenceAdapters.parameter_names(::Some) =
        [:noise, :fixed, Symbol("place.σ")]
    some = with_priors(Terms(3), Some())
    @test logdensity(to_logdensity(some, y; loglik = score), x) ≈
        logpdf(Some(), x[[7, 1, 2, 3]]) + sum(logpdf.(Normal(), x[4:6])) +
        score(fitted, y)

    # One for a group of another size does not fit.
    @test_throws ["DimensionMismatch", "7", "8"] begin
        with_priors(Terms(4), all_of_them)
    end
end

@testitem "a joint law is refused where its values are other things" setup = [
    Fits, Fitted, Trees,
] begin
    # Coefficients, with the names of the columns they belong to.
    struct Columns
        labels::Union{Nothing, Vector{String}}
    end
    function InferenceAdapters.parameter_rows(c::Columns)
        fixed = row(:fixed, zeros(2), Normal(), (-Inf, Inf))
        c.labels === nothing || (fixed = (; fixed..., c.labels))
        return [fixed, row(:sigma, 1.0, Exponential(), (0.0, Inf))]
    end
    InferenceAdapters.reconstruct_rows(::Columns, x::AbstractVector) =
        (; fixed = x[1:2], sigma = x[3])

    a, b = Columns(["one", "a"]), Columns(["one", "b"])
    z = randn(Xoshiro(1), 3, 40)
    draws = [z[1:2, :]; exp.(z[3:3, :])]
    law = to_parameter_distribution(a, draws)
    template = with_priors(Columns(["one", "a"]), law)
    prob = to_logdensity(template, data; loglik = no_data)
    @test logdensity(prob, draws[:, 2]) ≈ logpdf(law, draws[:, 2])
    # The labels go with the rows through another set of priors.
    again = with_priors(a; sigma = LogNormal())
    @test to_parameter_distribution(again, draws).normal == law.normal
    @test with_priors(again, to_parameter_distribution(again, draws)) isa
        InferenceAdapters.WithPriors

    @test_throws ["ArgumentError", "`fixed`", "one, a", "one, b"] begin
        with_priors(b, law)
    end
    @test_throws ["one, a", "a, one"] with_priors(Columns(["a", "one"]), law)
    @test_throws ["one, a", "no labels"] with_priors(Columns(nothing), law)
    plain = to_parameter_distribution(Columns(nothing), draws)
    @test_throws ["no labels", "one, a"] with_priors(a, plain)
    # A law written by hand is taken by the names it was given.
    struct ByHand <: ContinuousMultivariateDistribution end
    Base.length(::ByHand) = 2
    Distributions._logpdf(::ByHand, x::AbstractVector{<:Real}) = -sum(abs2, x)
    InferenceAdapters.parameter_names(::ByHand) = [:fixed]
    @test with_priors(a, ByHand()) isa InferenceAdapters.WithPriors
end

@testitem "a tied parameter and a pooled group are one parameter each" setup = [
    Fits, Fitted, Trees,
] begin
    record = [[1.0, 2.0]]
    draws = exp.(0.7 .+ 0.1 .* randn(Xoshiro(1), 1, 50))
    rate = to_parameter_distribution(shared_tree, draws)
    @test length(rate) == 1
    template = with_priors(shared_tree, rate)
    @test _flat_length(template) == 1
    @test logdensity(to_logdensity(template, record), [2.5]) -
        logdensity(to_logdensity(shared_tree, record), [2.5]) ≈
        logpdf(rate, [2.5]) - logpdf(Trees.shape_prior, 2.5)

    # Two hyperparameters and three members, passed on together.
    rows = estimated_rows(noncentred_tree)
    prob = to_logdensity(noncentred_tree, [[1.0, 2.0, 1.5]])
    draws = reduce(
        hcat, [
            first(to_constrained(prob, 0.3 .* randn(Xoshiro(i), 5)))
                for i in 1:50
        ]
    )
    pooled = to_parameter_distribution(noncentred_tree, draws)
    @test parameter_names(pooled) == names_of(rows)
    template = with_priors(noncentred_tree, pooled)
    x = draws[:, 7]
    @test logdensity(to_logdensity(template, [[1.0, 2.0, 1.5]]), x) -
        logdensity(prob, x) ≈
        logpdf(pooled, x) - sum(logpdf.([r.prior for r in rows], x))

    # The members of a centred pool have no prior of their own, so the law has
    # to be the whole prior.
    draws = 0.2 .+ 0.1 .* rand(Xoshiro(1), 2, 50)
    centred = to_parameter_distribution(centred_tree, draws)
    x = [0.3, 0.6]
    record = [[0.4, 0.7], [0.6, 0.5]]
    template = with_priors(centred_tree, centred)
    likelihood = logdensity(to_logdensity(centred_tree, record), x) -
        sum(logpdf.(centred_pop, x))
    @test logdensity(to_logdensity(template, record), x) ≈
        logpdf(centred, x) + likelihood
    # One member is held, and the law is over the other.
    held = with_priors(centred_tree, Symbol("south.alpha") => nothing)
    alone = to_parameter_distribution(held, draws[1:1, :])
    for template in (
            with_priors(held, alone),
            with_priors(centred_tree, alone, Symbol("south.alpha") => nothing),
        )
        prob = to_logdensity(template, record)
        @test logdensity(prob, [0.3]) - logdensity(prob, [0.5]) ≈
            logpdf(alone, [0.3]) - logpdf(alone, [0.5]) +
            sum(y -> logpdf(Gamma(0.3, 1.0), y[1]), record) -
            sum(y -> logpdf(Gamma(0.5, 1.0), y[1]), record)
    end
    @test_throws ["ArgumentError", "no prior of its own", "all the"] begin
        with_priors(centred_tree, alone)
    end
end

@testitem "a joint law that does not fit the object is refused" setup = [
    Fits, Fitted, Trees,
] begin
    gamma = Gamma(2.0, 1.0)
    covered = with_priors(gamma, law)
    other = LogNormal()
    for (call, parts) in (
            (() -> with_priors(LogNormal(), law)) =>
                ["[:alpha, :theta]", "[:mu, :sigma]"],
            (() -> with_priors(gamma, :onset => law)) =>
                ["onset.alpha", "[:alpha, :theta]"],
            (() -> with_priors(with_priors(gamma; alpha = nothing), law)) =>
                [":alpha is held fixed", "[:theta]"],
            (() -> with_priors(gamma, law; alpha = other)) =>
                [":alpha has a joint prior"],
            (() -> with_priors(gamma, law; theta = nothing)) =>
                [":theta has a joint prior"],
            (() -> with_priors(gamma, law, law)) => [":alpha has a joint"],
            (() -> with_priors(covered, law)) => [":alpha has a joint prior"],
            (() -> with_priors(covered; alpha = other)) =>
                [":alpha has a joint prior"],
            (() -> with_priors(collect(parameter_rows(gamma)), law)) =>
                ["object"],
            (() -> with_priors(gamma, MvNormal([1.0 0.0; 0.0 1.0]))) =>
                ["by the name"],
        )
        @test_throws ["ArgumentError"; parts] call()
    end
end

@testitem "a joint prior is printed on one line" setup = [Fits, Fitted] begin
    text = "joint law of (alpha, theta) from 200 draws"
    @test sprint(show, law) == text
    template = with_priors(Gamma(2.0, 1.0), law)
    @test sprint(show, template) == "with_priors(Gamma(2.0, 1.0), $text)"
    prob = to_logdensity(template, data)
    shown = sprint(show, MIME"text/plain"(), prob)
    @test endswith(shown, "\n  (alpha, theta) ~ joint prior from 200 draws")
end

@testitem "a fit passed on agrees with the fit of both data sets" setup = [
    Fits, Fitted,
] begin
    using Statistics: std

    truth = LogNormal(1.3, 0.55)
    first_data, second_data = rand(Xoshiro(1), truth, 200),
        rand(Xoshiro(2), truth, 100)
    mus, sigmas = range(1.0, 1.6; length = 241), range(0.4, 0.75; length = 201)
    points = [[mu, sigma] for mu in mus for sigma in sigmas]

    # The posterior on a grid fine enough to have no error that matters.
    function posterior(template, data)
        prob = to_logdensity(template, data)
        scores = [logdensity(prob, x) for x in points]
        weights = exp.(scores .- maximum(scores))
        return weights ./ sum(weights)
    end
    function moments(weights, at)
        centre = sum(weights .* getindex.(points, at))
        spread = sum(weights .* (getindex.(points, at) .- centre) .^ 2)
        return centre, sqrt(spread)
    end

    template = LogNormal(1.0, 0.5)
    fitted = posterior(template, first_data)
    picked = rand(Xoshiro(3), Categorical(fitted), 4000)
    passed = to_parameter_distribution(template, reduce(hcat, points[picked]))
    @test parameter_names(passed) == [:mu, :sigma]

    next = posterior(with_priors(template, passed), second_data)
    both = posterior(template, [first_data; second_data])
    alone = posterior(template, second_data)
    for at in 1:2
        centre, spread = moments(next, at)
        wanted, wanted_spread = moments(both, at)
        @test centre ≈ wanted atol = 0.1 * wanted_spread
        @test spread ≈ wanted_spread rtol = 0.05
        # The first data set made a difference.
        @test moments(alone, at)[2] > 1.4 * wanted_spread
    end
end

@testitem "a law over a centred group is the whole prior" setup = [
    Fits, Fitted,
] begin
    # A mean for each place, around a shared one.
    struct Places
        n::Int
    end
    InferenceAdapters.parameter_rows(p::Places) = [
        row(:mean, 0.0, Normal(0.0, 2.0), (-Inf, Inf)),
        row(:spread, 1.0, Exponential(1.0), (0.0, Inf)),
        row(:level, zeros(p.n), nothing, (-Inf, Inf)),
    ]
    InferenceAdapters.estimated_rows(p::Places) = parameter_rows(p)
    InferenceAdapters.reconstruct_rows(::Places, x::AbstractVector) = x[3:end]
    InferenceAdapters.extra_logprior(::Places, level, x, ::Any) =
        sum(logpdf.(Normal(x[1], x[2]), level))
    score(level, y) = sum(logpdf.(Normal.(level, 0.5), y))

    first_data = [[0.3, 1.2, -0.4], [0.1, 1.5, -0.9]]
    second_data = [[0.5, 0.9, -0.2]]
    all_of(level, records) = sum(y -> score(level, y), records)
    problem(obj, records) = to_logdensity(obj, records; loglik = all_of)
    once = problem(Places(3), [first_data; second_data])

    # The first posterior as it is, so passing it on loses nothing.
    struct Posterior{P} <: ContinuousMultivariateDistribution
        prob::P
    end
    Base.length(::Posterior) = 5
    Distributions._logpdf(d::Posterior, x::AbstractVector{<:Real}) =
        logdensity(d.prob, x)
    InferenceAdapters.parameter_names(::Posterior) = [:mean, :spread, :level]
    exact = Posterior(problem(Places(3), first_data))
    in_turn = problem(with_priors(Places(3), exact), second_data)
    for x in ([0.2, 0.8, 0.4, 1.1, -0.5], [-1.0, 2.0, 0.0, 0.3, 0.1])
        @test logdensity(in_turn, x) ≈ logdensity(once, x)
    end

    # The mean and the spread alone leave the members to the group.
    struct Shared <: ContinuousMultivariateDistribution end
    Base.length(::Shared) = 2
    Distributions._logpdf(::Shared, x::AbstractVector{<:Real}) = -sum(abs2, x)
    InferenceAdapters.parameter_names(::Shared) = [:mean, :spread]
    part = problem(with_priors(Places(3), Shared()), second_data)
    x = [0.2, 0.8, 0.4, 1.1, -0.5]
    @test logdensity(part, x) ≈ -0.04 - 0.64 +
        sum(logpdf.(Normal(0.2, 0.8), x[3:5])) + all_of(x[3:5], second_data)
end

@testitem "a law of a partly centred group is for the same centred places" setup =
    [Fits, Fitted] begin
    # The centred places have a level, and the others a scaled distance.
    struct Partly
        centred::Vector{Symbol}
        others::Vector{Symbol}
    end
    InferenceAdapters.parameter_rows(p::Partly) = [
        row(:spread, 1.0, Exponential(1.0), (0.0, Inf)),
        (;
            row(:level, zeros(length(p.centred)), nothing, (-Inf, Inf))...,
            labels = p.centred,
        ),
        (;
            row(:z, zeros(length(p.others)), Normal(), (-Inf, Inf))...,
            labels = p.others,
        ),
    ]
    InferenceAdapters.estimated_rows(p::Partly) = parameter_rows(p)
    InferenceAdapters.reconstruct_rows(::Partly, x::AbstractVector) =
        (; level = x[2:3], z = x[4])
    InferenceAdapters.extra_logprior(::Partly, law, x, ::Any) =
        sum(logpdf.(Normal(0.0, x[1]), law.level))

    fitted = Partly([:north, :east], [:south])
    draws = randn(Xoshiro(1), 4, 40)
    draws[1, :] .= exp.(draws[1, :])
    law = to_parameter_distribution(fitted, draws)
    prob = to_logdensity(
        with_priors(Partly([:north, :east], [:south]), law), data;
        loglik = no_data
    )
    @test logdensity(prob, draws[:, 3]) ≈ logpdf(law, draws[:, 3])
    @test_throws ["`level`", "north, east", "north, south"] with_priors(
        Partly([:north, :south], [:east]), law
    )
end
