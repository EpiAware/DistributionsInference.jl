# `to_logdensity` and `logdensity`: the log posterior of the estimated
# parameters, and its `LogDensityProblems` interface.

@testitem "logdensity is the priors plus the likelihood" setup = [Fits] begin
    prob = to_logdensity(leaf, data)
    x = [2.5]
    expected = logpdf(shape_prior, 2.5) + loglik(2.5, 1.0)
    @test logdensity(prob, x) ≈ expected
    @test logdensity(prob, Float32[2.5]) ≈ expected rtol = 1.0e-5
    for x in (Float64[], [1.0, 2.0])
        @test_throws DimensionMismatch logdensity(prob, x)
    end

    @test LogDensityProblems.dimension(prob) == 1
    @test LogDensityProblems.capabilities(typeof(prob)) ==
        LogDensityProblems.LogDensityOrder{0}()
    @test LogDensityProblems.logdensity(prob, x) == logdensity(prob, x)

    # The verb refuses an object that estimates nothing, but the problem itself
    # is then the likelihood.
    fixed = InferenceAdapters.FitLogDensity(
        fixed_leaf, data, InferenceAdapters._default_loglik
    )
    @test LogDensityProblems.dimension(fixed) == 0
    @test LogDensityProblems.logdensity(fixed, Float64[]) ≈ loglik(2.0, 1.0)
end

@testitem "a likelihood of the user's own is given the data as they are" setup =
    [Fits] begin
    seen = Ref{Any}(nothing)
    double(obj, y) = (seen[] = y; 2 * sum(logpdf.(Ref(obj), y)))
    prob = to_logdensity(leaf, data; loglik = double)
    @test logdensity(prob, [2.5]) ≈
        logpdf(shape_prior, 2.5) + 2 * loglik(2.5, 1.0)
    @test seen[] === data
end

@testitem "the accessors return what the problem holds" setup = [Fits] begin
    using InferenceAdapters: flat_priors, observations, template

    prob = to_logdensity(leaf, data)
    @test template(prob) === leaf
    @test observations(prob) === data
    @test flat_priors(prob) == [shape_prior]
    @test prob.scored_data === data
end

@testitem "the parameters of a prior can be differentiated" setup = [Fits] begin
    using InferenceAdapters: uncertain
    using ForwardDiff

    # The number type of the prior is wider than that of the flat vector.
    x = [2.0, 1.5]
    rows(m) = [
        row(:shape, 2.0, LogNormal(m, 0.2)),
        row(:scale, 1.5, Gamma(2 + m, 0.5)),
    ]
    for rows in (m -> rows(m)[1:1], rows)
        n = length(rows(0.5))
        score(m) = logdensity(
            to_logdensity(rows(m), data; loglik = no_data), x[1:n]
        )
        reference(m) = sum(logpdf(r.prior, v) for (r, v) in zip(rows(m), x))
        @test ForwardDiff.derivative(score, 0.5) ≈
            ForwardDiff.derivative(reference, 0.5)
    end

    # The bound of a prior moves its density, one over the bound.
    function bounded(bound)
        d = uncertain(
            Gamma(2.0, 1.0), :alpha => Uniform(0.0, bound),
            :theta => Exponential()
        )
        return logdensity(to_logdensity(d, [1.0, 2.0]), [1.5, 1.0])
    end
    @test ForwardDiff.derivative(bounded, 3.5) ≈ -1 / 3.5
end

@testitem "priors of several types are scored at their own positions" setup =
    [Fits] begin
    using Bijectors: bijector, inverse, with_logabsdet_jacobian

    priors = [
        LogNormal(0.0, 1.0), Gamma(2.0, 1.0), LogNormal(0.5, 0.3),
        Normal(0.0, 2.0), Gamma(3.0, 0.5), Uniform(0.0, 4.0),
        LogNormal(-0.2, 0.8),
    ]
    rows = [
        row(Symbol(:p, i), 1.0, p, (-Inf, Inf)) for (i, p) in enumerate(priors)
    ]
    prob = to_logdensity(rows, data; loglik = no_data)
    slots = [group.slots for group in prob.grouped_priors]
    @test slots == [[1, 3, 7], [2, 5], [4], [6]]
    x = [1.2, 0.7, 2.1, -0.4, 1.5, 2.2, 0.9]
    @test @inferred(logdensity(prob, x)) ≈ sum(logpdf.(priors, x))

    z = [0.3, -0.5, 1.1, 0.2, -0.9, 0.4, 0.7]
    x, logjac = to_constrained(prob, z)
    each = with_logabsdet_jacobian.(inverse.(bijector.(priors)), z)
    @test x ≈ first.(each)
    @test logjac ≈ sum(last, each)
end

@testitem "rows given as they are can be fitted and read back" setup = [
    Fits,
] begin
    using ForwardDiff

    # `:size` is also a field of `Vector`, which must not be taken for the
    # parameter's own storage.
    rows = [row(name, 1.0, LogNormal(0.0, 0.5)) for name in (:mean, :size)]
    rebuilt = reconstruct_rows(rows, [1.5, 2.0])
    @test isconcretetype(eltype(rebuilt))
    @test values_of(rebuilt) == [1.5, 2.0]
    @test reconstruct_rows(rows, [1, 2]) == reconstruct_rows(rows, [1.0, 2.0])

    draws = [1.0 2.0 3.0; 4.0 5.0 6.0]
    @test values_of(from_inference(rows, draws, mean)) == [2.0, 5.0]
    each = from_inference(rows, draws; each = true)
    @test values_of(each[2]) == [2.0, 5.0]

    prob = to_logdensity(
        rows, data; loglik = (built, y) -> loglik(values_of(built)..., y)
    )
    x = [1.5, 2.0]
    @test logdensity(prob, x) ≈
        sum(logpdf.(LogNormal(0.0, 0.5), x)) + loglik(1.5, 2.0)
    gradient = ForwardDiff.gradient(x -> logdensity(prob, x), x)
    @test gradient[2] ≈
        central_difference(s -> logdensity(prob, [1.5, s]), 2.0) rtol = 1.0e-6
end

@testitem "the rows and the extra prior state are found once" setup = [
    Fits,
] begin
    struct CountedLeaf{S <: Real} <: Fits.ShapeLeaf
        shape::S
        scale::Float64
        prior::typeof(shape_prior)
    end
    Fits.rebuild(d::CountedLeaf, shape) = CountedLeaf(shape, d.scale, d.prior)
    row_calls, state_calls = Ref(0), Ref(0)
    function InferenceAdapters.parameter_rows(d::CountedLeaf)
        row_calls[] += 1
        return [row(:shape, d.shape, d.prior), row(:scale, d.scale)]
    end
    # The fixture's own method checks the length, which asks for the rows.
    InferenceAdapters.reconstruct_rows(d::CountedLeaf, x::AbstractVector) =
        Fits.rebuild(d, x[1])
    InferenceAdapters.extra_prior_state(::CountedLeaf) =
        (state_calls[] += 1; nothing)

    prob = to_logdensity(CountedLeaf(2.0, 1.0, shape_prior), data)
    for x in ([2.0], [2.5], [3.0])
        logdensity(prob, x)
    end
    @test row_calls[] == 1
    @test state_calls[] == 1
end

@testitem "a random walk over the log density finds the truth" setup = [
    Fits,
] begin
    using Random

    # Written out, so `LogDensityProblems` is the only contact with the package.
    function walk(rng, prob, x, n)
        score(x) = any(<=(0), x) ? -Inf : LogDensityProblems.logdensity(prob, x)
        draws = [copy(x)]
        for _ in 1:n
            proposal = x .+ 0.1 .* randn(rng, length(x))
            if log(rand(rng)) < score(proposal) - score(x)
                x = proposal
            end
            push!(draws, copy(x))
        end
        return draws
    end

    rng = Xoshiro(1)
    truth = Gamma(3.0, 1.5)
    template = GammaLeaf(2.0, 1.5, LogNormal(log(2.0), 0.5))
    prob = to_logdensity(template, rand(rng, truth, 500))
    draws = walk(rng, prob, [2.0], 5000)[2001:end]
    @test from_inference(template, draws, mean).α ≈ 3.0 atol = 0.5
    mixture = from_inference(template, draws)
    @test mixture isa MixtureModel
    @test mean(mixture) ≈ mean(truth) atol = 1.0
end

@testitem "repeated records are scored once and counted" setup = [Fits] begin
    # A law that counts how often it is asked for a density.
    calls = Ref(0)
    struct CountingLeaf{S <: Real}
        shape::S
        calls::Base.RefValue{Int}
    end
    function Distributions.logpdf(d::CountingLeaf, x)
        d.calls[] += 1
        return logpdf(Gamma(d.shape, 1.0), x)
    end
    InferenceAdapters.parameter_rows(d::CountingLeaf) =
        [row(:shape, d.shape, shape_prior)]
    InferenceAdapters.reconstruct_rows(
        d::CountingLeaf, x::AbstractVector
    ) = CountingLeaf(x[1], d.calls)
    each(d, data) = sum(y -> logpdf(d, y), data)

    counting = CountingLeaf(2.0, calls)
    repeated = [1.0, 3.0, 1.0, 2.0, 1.0, 3.0]
    counted = to_logdensity(counting, repeated)
    value = logdensity(counted, [2.5])
    @test calls[] == 3
    @test value ≈
        logdensity(to_logdensity(counting, repeated; loglik = each), [2.5])
    @test counted.data === repeated

    # Too few repeats to be worth it.
    distinct = [1.0, 3.0, 1.0, 2.0]
    @test to_logdensity(counting, distinct).scored_data === distinct

    # Integer records.
    counts = [0, 2, 2, 0, 1, 0, 2]
    law = InferenceAdapters.uncertain(NegativeBinomial(1.5, 0.4))
    x = [1.2, 0.6]
    @test logdensity(to_logdensity(law, counts), x) ≈
        logdensity(to_logdensity(law, counts; loglik = each), x)
end

@testitem "repeated records of a tree are counted" setup = [Fits, Trees] begin
    using ComposedDistributions: RecordGroups

    each(d, data) = sum(y -> logpdf(d, y), data)
    records = [[1.0, 2.0], [1.0, missing], [1.0, 2.0], [1.0, missing]]
    named = [(onset_admit = r[1], admit_death = r[2]) for r in records]
    # Two sets of delays, each seen on three dates.
    days = (4, 19, 230)
    dated = [
        (onset = day, admit = day + gap, death = day + gap + 3, interval = 1)
            for gap in (1, 2) for day in days
    ]
    waiting = [
        (onset = day, admit = missing, death = missing, obs_time = day + 9)
            for day in days
    ]
    # Records of several types, by what is missing.
    mixed = [dated; waiting]
    counts(data) = data.counts
    counts(data::RecordGroups) =
        reduce(vcat, [group.counts for group in data.groups])
    for (tree, data, expected) in (
            (plain_tree, records, [2, 2]), (plain_tree, named, [2, 2]),
            (chain_tree, dated, [3, 3]), (chain_tree, waiting, [3]),
            (chain_tree, mixed, [3, 3, 3]),
            (chain_tree, Any[mixed...], [3, 3, 3]),
        )
        prob = to_logdensity(tree, data)
        @test counts(prob.scored_data) == expected
        @test prob.data === data
        @test logdensity(prob, [2.2]) ≈
            logdensity(to_logdensity(tree, data; loglik = each), [2.2])
    end

    # Any other field keeps the records apart.
    coded = [(; r..., id = i) for (i, r) in enumerate(dated)]
    @test counts(to_logdensity(chain_tree, coded).scored_data) == ones(6)
end

@testitem "records can be grouped before a fit" setup = [Fits, Trees] begin
    using ComposedDistributions: group_records
    using DynamicPPL, ForwardDiff, Wren

    dated = [
        (onset = 4.0, admit = 5.0, death = 8.5),
        (onset = 9.0, admit = missing, death = 12.0),
        (onset = 2.0, admit = 4.5, death = 7.0),
    ]
    # How many people each record stands for.
    counted = [(; r..., count = n) for (r, n) in zip(dated, (3, 2, 1))]
    repeated = reduce(vcat, [fill(r, r.count) for r in counted])
    repeated = [Base.structdiff(r, (; count = 0)) for r in repeated]
    for (plain, same) in ((dated, dated), (counted, repeated))
        grouped = group_records(chain_tree, plain)
        expected(x) = logdensity(
            to_logdensity(
                chain_tree, same; loglik = (d, ys) -> sum(y -> logpdf(d, y), ys)
            ), x
        )
        x = [2.2]
        for data in (plain, grouped)
            score(x) = logdensity(to_logdensity(chain_tree, data), x)
            @test score(x) ≈ expected(x)
            @test ForwardDiff.gradient(score, x) ≈
                ForwardDiff.gradient(expected, x)
            turing = DynamicPPL.LogDensityFunction(to_turing(chain_tree, data))
            @test LogDensityProblems.logdensity(turing, x) ≈ expected(x)
            wren = to_wren(chain_tree, data)
            function wren_score(x)
                values = Wren.@vnt begin
                    θ.onset_admit.alpha := only(x)
                end
                return Wren.logjoint(wren, values)
            end
            @test wren_score(x) ≈ expected(x)
            @test ForwardDiff.gradient(wren_score, x) ≈
                ForwardDiff.gradient(expected, x)
        end
    end
end

@testitem "a value outside its range scores -Inf" setup = [Fits] begin
    using InferenceAdapters: uncertain
    using DynamicPPL, ForwardDiff, Wren

    # A prior that is wider than the range of a shape.
    wide = uncertain(
        Gamma, :alpha => Normal(2.0, 2.0), :theta => Exponential(2.0)
    )
    prob = to_logdensity(wide, data)
    turing = DynamicPPL.LogDensityFunction(to_turing(wide, data))
    wren = to_wren(wide, data)
    for x in ([-1.5, 2.0], [-0.5, 2.0], [1.5, 2.0])
        score = logdensity(prob, x)
        @test isfinite(score) == (x[1] > 0)
        @test x[1] > 0 || score == -Inf
        @test LogDensityProblems.logdensity(turing, x) ≈ score
        values = Wren.@vnt begin
            θ.alpha := x[1]
            θ.theta := x[2]
        end
        @test Wren.logjoint(wren, values) ≈ score
    end
    @test iszero(ForwardDiff.gradient(x -> logdensity(prob, x), [-0.5, 2.0]))
    # A value that is not a number is not hidden.
    @test isnan(logdensity(prob, [NaN, 2.0]))

    # At the end of a range the law may not exist, or it may.
    for (count, expected) in ((0, 0.0), (1, -Inf))
        counts = to_logdensity(uncertain(Poisson(1.0)), [count])
        @test logdensity(counts, [0.0]) ==
            logpdf(only(counts.flat_priors), 0.0) + expected
    end
    for d in (Gamma(2.0, 1.0), Weibull(2.0, 1.0), Normal(2.0, 1.0))
        prob = to_logdensity(uncertain(d), [0.2, 0.4])
        @test logdensity(prob, [1.0, 0.0]) == -Inf
    end
    # No spread, with an observation at the mean.
    prob = to_logdensity(uncertain(Normal(0.0, 1.0)), [0.3])
    @test logdensity(prob, [0.3, 0.0]) == -Inf
end

@testitem "a Uniform with crossed bounds scores -Inf" setup = [Fits] begin
    using ComposedDistributions, DynamicPPL, Wren

    data = [1.0, 2.0]
    uniform = InferenceAdapters.uncertain(Uniform(0.0, 3.0))
    prob = to_logdensity(uniform, data)
    @test isfinite(logdensity(prob, [0.0, 3.0]))
    @test logdensity(prob, [2.0, 1.0]) == -Inf
    turing = DynamicPPL.LogDensityFunction(to_turing(uniform, data))
    @test LogDensityProblems.logdensity(turing, [2.0, 1.0]) == -Inf
    values = Wren.@vnt begin
        θ.a := 2.0
        θ.b := 1.0
    end
    @test Wren.logjoint(to_wren(uniform, data), values) == -Inf

    tree = InferenceAdapters.uncertain(
        sequential(:x => Uniform(0.0, 3.0), :y => LogNormal(0.0, 1.0)),
        :x => (; a = Normal(0.0, 2.0), b = Normal(5.0, 2.0))
    )
    @test logdensity(to_logdensity(tree, [[0.3, 1.0]]), [3.0, 1.0]) == -Inf
end

@testitem "two parameters with one name are refused" setup = [Fits] begin
    rows = [row(:shape, 1.0, shape_prior), row(:shape, 2.0, shape_prior)]
    named = "more than once: shape"
    @test_throws named to_logdensity(rows, data; loglik = no_data)
    @test_throws named to_chain(rows, [1.0 2.0; 3.0 4.0])
    @test_throws ["ArgumentError", "to_parameters", "shape"] to_parameters(
        rows, chain_of(:shape => [1.0, 2.0, 3.0])
    )
end

@testitem "a prior that folds over its own values is inferred" setup = [
    Fits,
] begin
    # The density of a `Dirichlet` is itself a fold.
    whole = Dirichlet([1.0, 2.0])
    rows = [
        row(:whole, [0.4, 0.6], whole), row(:shape, 1.0, shape_prior),
        row(:x, 0.0, Normal(), (-Inf, Inf)),
    ]
    x = [0.4, 0.6, 1.5, 0.2]
    prob = to_logdensity(rows, data; loglik = no_data)
    @test @inferred(logdensity(prob, x)) ≈ logpdf(whole, x[1:2]) +
        logpdf(shape_prior, x[3]) + logpdf(Normal(), x[4])
end

@testitem "no data gives the prior" setup = [Fits] begin
    using Bijectors, ForwardDiff

    d, x = InferenceAdapters.uncertain(Gamma(2.0, 1.0)), [1.5, 0.7]
    prior(x) = sum(logpdf(r.prior, v) for (r, v) in zip(parameter_rows(d), x))
    prob = to_logdensity(d, Float64[])
    @test @inferred(logdensity(prob, x)) ≈ prior(x)
    @test ForwardDiff.gradient(x -> logdensity(prob, x), x) ≈
        ForwardDiff.gradient(prior, x)

    # Both parameters are positive, so the transform is `exp`.
    free = to_logdensity(d, Float64[]; unconstrained = true)
    target(z) = prior(exp.(z)) + sum(z)
    z = log.(x)
    @test logdensity(free, z) ≈ target(z)
    @test ForwardDiff.gradient(z -> logdensity(free, z), z) ≈
        ForwardDiff.gradient(target, z)
end

@testitem "a record that cannot be scored is named" setup = [Fits] begin
    using InferenceAdapters: uncertain
    law = uncertain(Gamma(2.0, 1.0))
    for obj in (law, uncertain(law; theta = 1.0))
        @test_throws ["record 2", "missing", "Gamma"] to_logdensity(
            obj, [1.0, missing]
        )
        @test_throws ["record 1", "\"3\""] to_logdensity(obj, ["3", "4"])
    end
    # Nothing is missing here, whatever the type of the vector says.
    held = to_logdensity(law, Union{Missing, Float64}[1.0, 2.0])
    @test isfinite(logdensity(held, [2.0, 1.0]))
    # A likelihood of your own reads the data as it likes.
    own(d, y) = loglikelihood(d, collect(skipmissing(y)))
    prob = to_logdensity(law, [1.0, missing]; loglik = own)
    @test isfinite(logdensity(prob, [2.0, 1.0]))

    # An object that can score a missing record keeps it.
    struct MissingLeaf
        shape::Float64
    end
    Distributions.logpdf(d::MissingLeaf, y) =
        ismissing(y) ? 0.0 : logpdf(Gamma(d.shape), y)
    InferenceAdapters.parameter_rows(d::MissingLeaf) =
        [row(:shape, d.shape, shape_prior)]
    InferenceAdapters.reconstruct_rows(::MissingLeaf, x::AbstractVector) =
        MissingLeaf(x[1])
    for obj in (
            MissingLeaf(2.0), uncertain(
                MissingLeaf(2.0), :shape => Exponential()
            ),
        )
        prob = to_logdensity(obj, [1.0, missing])
        @test isfinite(logdensity(prob, [2.0]))
    end
end

@testitem "a mixture says that it cannot be fitted" setup = [Fits] begin
    mixture = MixtureModel([Normal(), Normal(2.0, 1.0)])
    for obj in (mixture, truncated(mixture; lower = 0.0))
        @test_throws "a mixture cannot be fitted" to_logdensity(obj, data)
    end
end

@testitem "an object can bring its own likelihood" setup = [Fits] begin
    using InferenceAdapters: default_loglik
    using DynamicPPL, Wren

    # Rebuilding gives the values, and the data are scored by the object.
    struct ScoredSeries
        start::Vector{Float64}
        weight::Float64
    end
    InferenceAdapters.parameter_rows(d::ScoredSeries) = [
        row(:x, d.start, product_distribution(fill(LogNormal(), 2))),
    ]
    InferenceAdapters.reconstruct_rows(::ScoredSeries, x::AbstractVector) =
        (; x)
    InferenceAdapters.default_loglik(d::ScoredSeries) =
        (values, ys) -> -d.weight * sum(abs2, values.x .- ys)

    d, ys, x = ScoredSeries([1.0, 2.0], 0.5), [1.5, 1.0], [1.2, 0.7]
    prior = sum(logpdf.(LogNormal(), x))
    expected = prior - 0.5 * sum(abs2, x .- ys)
    flat = (values, ys) -> 0.0
    values = Wren.@vnt begin
        θ.x := x
    end
    turing_score(model) = LogDensityProblems.logdensity(
        DynamicPPL.LogDensityFunction(model), x
    )
    wider = InferenceAdapters.uncertain(d, :x => LogNormal(0.0, 2.0))
    shift = sum(logpdf.(LogNormal(0.0, 2.0), x)) - prior
    for (obj, total) in ((d, expected), (wider, expected + shift))
        @test @inferred(default_loglik(obj)) isa Function
        @test logdensity(to_logdensity(obj, ys), x) ≈ total
        @test Wren.logjoint(to_wren(obj, ys), values) ≈ total
        @test turing_score(to_turing(obj, ys)) ≈ total
    end
    # One that is passed wins.
    @test logdensity(to_logdensity(d, ys; loglik = flat), x) ≈ prior
    @test Wren.logjoint(to_wren(d, ys; loglik = flat), values) ≈ prior
    @test turing_score(to_turing(d, ys; loglik = flat)) ≈ prior
    @test default_loglik(leaf) === default_loglik(two_leaf)
end

@testitem "data that a law cannot score stop where a problem is built" setup = [
    Fits,
] begin
    using ComposedDistributions: sequential
    using DynamicPPL: DynamicPPL
    using InferenceAdapters: uncertain
    using Wren: Wren

    delay = uncertain(LogNormal, :mu => Normal(); sigma = 0.5)
    table = (; median = [5.5, 4.0], n = [10, 20])
    rows = [(; median = 5.5, n = 10)]
    parts = (; delay, seed = 1.0)
    for verb in (to_logdensity, to_wren)
        @test_throws ["the data are a NamedTuple", "`loglik = "] verb(
            delay, table
        )
        @test_throws ["the data are a LogNormal", "`loglik = "] verb(
            delay, LogNormal()
        )
        @test_throws ["record 1 of the data is (median", "`loglik = "] verb(
            delay, rows
        )
        @test_throws ["a model of several parts", "`loglik = "] verb(
            parts, [1.0, 2.0]
        )
    end
    # A `NaN` has no density at any value of the parameters.
    tree = uncertain(sequential(:a => Gamma(2.0, 1.0), :b => Gamma(2.0, 1.0)))
    for verb in (to_logdensity, to_wren, to_turing)
        for law in (delay, uncertain(Uniform(0.0, 9.0), :b => Exponential()))
            @test_throws ["record 2 of the data is NaN", "Leave"] verb(
                law, [1.0, NaN]
            )
        end
        @test_throws "record 1 of the data is NaN" verb(delay, NaN)
        @test_throws ["record 1 of the data is (a = NaN", "Leave"] verb(
            tree, [(a = NaN, b = 2.0)]
        )
    end
    # A type of its own can have a use for one, and so can a score.
    struct Skips end
    Distributions.logpdf(::Skips, y::Real) = isnan(y) ? 0.0 : -y
    InferenceAdapters.parameter_rows(::Skips) = [row(:a, 1.0, Normal())]
    InferenceAdapters.reconstruct_rows(s::Skips, ::AbstractVector) = s
    @test logdensity(to_logdensity(Skips(), [1.0, NaN]), [0.0]) ≈
        logpdf(Normal(), 0.0) - 1
    seen(law, data) = sum(y -> isnan(y) ? 0.0 : logpdf(law, y), data)
    @test isfinite(
        logdensity(to_logdensity(delay, [1.0, NaN]; loglik = seen), [0.0])
    )
    # With no data the priors are scored alone.
    @test logdensity(to_logdensity(parts, Float64[]), [0.3]) ≈
        logpdf(Normal(), 0.3)
    # A function that scores them, one number, and an iterator are fine.
    all_medians(law, data) = sum(logpdf.(law, data.median))
    prob = to_logdensity(delay, table; loglik = all_medians)
    @test logdensity(prob, [1.0]) ≈
        logpdf(Normal(), 1.0) + sum(logpdf.(LogNormal(1.0, 0.5), table.median))
    @test logdensity(to_logdensity(delay, (x for x in (5.5, 4.0))), [1.0]) ≈
        logdensity(prob, [1.0])
end
