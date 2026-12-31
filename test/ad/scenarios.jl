# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g.
# `julia test/ad/runtests.jl enzyme_reverse`). The harness wiring lives in the
# managed `setup.jl`; the scenarios come from `ADFixtures`.

# Every category of scenario under one backend. Quadrature carries noise, so it
# has a looser tolerance. DynamicPPL needs runtime activity under Enzyme, so
# that category can name another entry; every other scenario runs under the
# strict one.
@testsnippet BackendGradients begin
    using InferenceAdapters: to_wren
    using InferenceAdapters.Distributions: Beta
    using Wren: Wren, @addloglikelihood, @wren

    @wren function parts_model(effect_part, delay_part, counts, days)
        rate = effect ~ effect_part
        law = delay ~ delay_part
        share ~ Beta(2.0, 2.0)
        @addloglikelihood ADFixtures.score_parts(
            rate, law, share, counts, eachcol(days)
        )
    end

    @wren function many_model(part)
        values = many ~ part
        @addloglikelihood ADFixtures.score_many(values)
    end

    # A model compiles its tape once, and is used at more than one point.
    function test_wren_parts(name)
        effects, delay, counts, records = ADFixtures.part_data()
        model = parts_model(
            to_wren(effects), to_wren(delay), counts, stack(records)
        )
        points = (
            [0.3, -0.2, -0.4, 0.7, 0.1, 0.4, -0.2, 0.4],
            [-1.0, 0.5, 0.2, -0.3, 0.6, -0.1, 0.3, -0.9],
        )
        test_wren_gradient(name, model, points)
        numbers = many_model(to_wren(ADFixtures.ManyNumbers(40)))
        points = (collect(0.05 .* (1:40)), collect(1.0 .- 0.1 .* (1:40)))
        test_wren_gradient(name, numbers, points)
        return nothing
    end

    function test_wren_gradient(name, model, points)
        backend = only(b.backend for b in REG.backends() if b.name == name)
        taken = Wren.VecModel(model, backend)
        reference = Wren.VecModel(model, AutoForwardDiff())
        for x in points
            value, gradient = Wren.lp_and_grad(taken, x)
            expected = Wren.lp_and_grad(reference, x)
            @test value ≈ expected[1]
            @test gradient ≈ expected[2]
        end
        return nothing
    end

    function test_gradients(name; dynamicppl = name)
        loose = (; rtol = AD_QUADRATURE_RTOL, atol = AD_QUADRATURE_ATOL)
        tight = (; rtol = AD_RTOL, atol = AD_ATOL)
        for (category, backend, tolerance) in (
                (:marginal, name, tight), (:quadrature, name, loose),
                (:dynamicppl, dynamicppl, tight),
            )
            @testset "$category" begin
                EpiAwarePackageTools.test_working_backend(
                    REG, backend; tolerance..., scenario_kwargs = (; category)
                )
            end
        end
        @testset "wren" test_wren_parts(name)
    end
end

@testitem "ForwardDiff gradients" tags = [:ad, :forwarddiff] setup =
    [ADHelpers, ADTolerances, BackendGradients] begin
    test_gradients("ForwardDiff")
end

@testitem "ReverseDiff (tape) gradients" tags = [:ad, :reversediff] setup =
    [ADHelpers, ADTolerances, BackendGradients] begin
    test_gradients("ReverseDiff (tape)")
end

@testitem "ReverseDiff (compiled) gradients" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers, ADTolerances, BackendGradients] begin
    test_gradients("ReverseDiff (compiled)")
end

@testitem "Enzyme forward gradients" tags = [
    :ad, :enzyme, :enzyme_forward,
] setup = [ADHelpers, ADTolerances, BackendGradients] begin
    test_gradients(
        "Enzyme forward"; dynamicppl = "Enzyme forward (runtime activity)"
    )
end

@testitem "Enzyme reverse gradients" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [ADHelpers, ADTolerances, BackendGradients] begin
    test_gradients(
        "Enzyme reverse"; dynamicppl = "Enzyme reverse (runtime activity)"
    )
end

@testitem "Mooncake forward gradients" tags = [
    :ad, :mooncake, :mooncake_forward,
] setup = [ADHelpers, ADTolerances, BackendGradients] begin
    test_gradients("Mooncake forward")
end

@testitem "Mooncake reverse gradients" tags = [
    :ad, :mooncake, :mooncake_reverse,
] setup = [ADHelpers, ADTolerances, BackendGradients] begin
    test_gradients("Mooncake reverse")
end

# A garbage collection inside a gradient can crash Julia, for the reason at
# `_new_vector`. Nearly every run of this many gradients meets one.
@testitem "Enzyme forward gradients outlast garbage collections" tags = [
    :ad, :enzyme, :enzyme_forward,
] setup = [ADHelpers, BackendGradients] begin
    model = Wren.VecModel(
        many_model(to_wren(ADFixtures.ManyNumbers(40))),
        AutoEnzyme(; mode = Enzyme.Forward)
    )
    x = collect(0.05 .* (1:40))
    first_gradient = Wren.lp_and_grad(model, x)[2]
    @test all(_ -> Wren.lp_and_grad(model, x)[2] == first_gradient, 1:100_000)
end

# Wren copies the records before each gradient, and Enzyme fails on the copy of
# a vector that mixes types.
@testitem "Wren samples a tree with several kinds of record on Enzyme" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [ADHelpers] begin
    using ComposedDistributions: resolve, sequential, uncertain, update
    using InferenceAdapters: to_parameters, to_wren
    using InferenceAdapters.Distributions: Dirichlet, Gamma, LogNormal,
        Normal, mean
    using InferenceAdapters.Random: Xoshiro
    using Wren: Wren

    rng = Xoshiro(1)
    outcomes = resolve(
        (death = LogNormal(0.5, 0.4), discharge = Gamma(2.0, 1.0));
        share = (; death = 0.3)
    )
    tree = sequential(
        :onset_admit => uncertain(
            LogNormal(1.0, 0.5), :mu => Normal(1.0, 0.3)
        ),
        :outcome => update(outcomes, (share = Dirichlet([1.0, 1.0]),))
    )
    # Exact dates, days and an admission date that is missing.
    records = map(1:150) do i
        onset = floor(100 * rand(rng))
        admit = onset + rand(rng, LogNormal(1.4, 0.5))
        died = rand(rng) < 0.6
        stay = died ? LogNormal(0.5, 0.4) : Gamma(2.0, 1.0)
        ended = admit + rand(rng, stay)
        death, discharge = died ? (ended, missing) : (missing, ended)
        i % 3 == 0 && return (; onset, admit = missing, death, discharge)
        i % 3 == 1 && return (; onset, admit, death, discharge)
        days = map(floor, (; onset, admit, death, discharge))
        return (; days..., interval = 1.0)
    end
    chain = Wren.nuts(
        Xoshiro(2), to_wren(tree, records), 100, 1; progress = false
    )
    draws = to_parameters(tree, chain)
    @test mean(draws[1]) ≈ 1.4 atol = 0.2
    @test mean(draws[2]) ≈ 0.6 atol = 0.2
end

# The event trees the DynamicPPL scenarios fit under runtime activity. A Wren
# model takes them without it.
@testitem "Enzyme reverse takes a Wren model of an event tree" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [ADHelpers] begin
    using InferenceAdapters: to_wren
    using Wren: Wren

    for (label, tree, record) in ADFixtures.event_trees()
        model = to_wren(tree, [record])
        backends = (AutoForwardDiff(), AutoEnzyme(; mode = Enzyme.Reverse))
        (reference, taken) = map(backends) do backend
            Wren.lp_and_grad(Wren.VecModel(model, backend), [1.1])
        end
        @test first(taken) ≈ first(reference)
        @test last(taken) ≈ last(reference)
    end
end

# A compiled tape is recorded at one point and used at others. A parameter's
# range is checked again at each, whichever side the tape was recorded on.
@testitem "ReverseDiff (compiled) checks ranges on replay" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using Bijectors, InferenceAdapters
    using InferenceAdapters: logdensity, to_logdensity
    using InferenceAdapters.Distributions: Gamma, Normal, Poisson, Uniform
    using ComposedDistributions: compose, uncertain

    function replays_match(prob, points)
        score(x) = logdensity(prob, x)
        return all(Iterators.product(points, points)) do (recorded, x)
            tape = ReverseDiff.compile(
                ReverseDiff.GradientTape(score, recorded)
            )
            result = ReverseDiff.DiffResults.GradientResult(x)
            ReverseDiff.gradient!(result, tape, x)
            value = ReverseDiff.DiffResults.value(result)
            isequal(value, score(x)) || value ≈ score(x) || return false
            gradient = ReverseDiff.DiffResults.gradient(result)
            value == -Inf && return iszero(gradient)
            # The rate of a `Poisson` has no gradient at zero.
            fresh = ReverseDiff.gradient(score, x)
            return any(isnan, fresh) || gradient ≈ fresh
        end
    end

    gamma = InferenceAdapters.uncertain(
        Gamma, :alpha => Normal(2, 2), :theta => Exponential(2.0)
    )
    data = [0.2, 0.4]
    # Inside, outside, and on the end, where the law does not exist.
    points = [[2.0, 1.0], [-1.5, 2.0], [1.0, 0.0], [0.7, 3.0]]
    @test replays_match(to_logdensity(gamma, data), points)
    # A `Poisson` exists on the end.
    @test replays_match(
        to_logdensity(InferenceAdapters.uncertain(Poisson(1.0)), [0, 0]),
        [[0.0], [1.2], [-1.0]]
    )
    # Far out, an unconstrained value rounds to the end of its range.
    @test replays_match(
        to_logdensity(gamma, data; unconstrained = true),
        [[0.7, 0.2], [0.1, -800.0], [0.1, 800.0]]
    )
    # The bounds of a `Uniform` move past the data, and cross.
    bounds = [[0.0, 5.0], [1.0, 5.0], [5.0, 0.0]]
    priors = (; a = Normal(0.0, 2.0), b = Normal(5.0, 2.0))
    uniform = InferenceAdapters.uncertain(Uniform(0.0, 5.0), pairs(priors)...)
    @test replays_match(to_logdensity(uniform, [0.3, 2.0]), bounds)
    tree = InferenceAdapters.uncertain(
        compose((x = Uniform(0.0, 5.0), y = Gamma(2.0, 1.0))), :x => priors
    )
    @test replays_match(to_logdensity(tree, [[0.3, 1.0], [2.0, 1.0]]), bounds)
end

# The gradient has to follow the tape too: a score can be right on a replay with
# the partial derivatives of the recording.
@testitem "ReverseDiff (compiled) replays the score of each law" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    for scenario in ADFixtures.scenarios()
        startswith(scenario.name, r"(censored|modified|convolved|truncated)") ||
            continue
        score(x) = scenario.f(x, map(c -> c.data, scenario.contexts)...)
        points = [scenario.x .* scale for scale in (1.0, 0.7, 1.6)]
        @testset "$(scenario.name)" begin
            for recorded in points
                tape = ReverseDiff.compile(
                    ReverseDiff.GradientTape(score, recorded)
                )
                for x in points
                    @test ReverseDiff.gradient!(similar(x), tape, x) ≈
                        ForwardDiff.gradient(score, x) rtol = 1.0e-6
                end
            end
        end
    end
end

# The law a Turing model returns follows the tape, and where there is none the
# score is `-Inf` and no part of the gradient is `NaN`.
@testitem "ReverseDiff (compiled) replays a model that uses the law" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    # The point a model starts from, moved in each parameter, and moved off the
    # range of the parameter at `outside`.
    outside = (
        "to_turing law used in a larger model" => (1, 2),
        "to_turing parts of a larger model" => (3, 5),
    )
    models = ADFixtures.scenarios(; category = :dynamicppl)
    for (name, moved) in outside
        model = only(m for m in models if m.name == name)
        score(x) = model.f(x, map(c -> c.data, model.contexts)...)
        points = (model.x, 0.6 .* model.x, 1.4 .* model.x)
        off = map(moved) do i
            setindex!(copy(model.x), -0.5, i)
        end
        for recorded in points
            tape = ReverseDiff.compile(
                ReverseDiff.GradientTape(score, recorded)
            )
            for x in (points..., off...)
                result = ReverseDiff.DiffResults.GradientResult(x)
                ReverseDiff.gradient!(result, tape, x)
                value = ReverseDiff.DiffResults.value(result)
                gradient = ReverseDiff.DiffResults.gradient(result)
                if x in points
                    @test value ≈ score(x)
                    @test gradient ≈ ForwardDiff.gradient(score, x)
                else
                    @test value == score(x) == -Inf
                    @test all(isfinite, gradient)
                end
            end
        end
    end
end

@testitem "ForwardDiff scores a value on the end of its range" tags = [
    :ad, :forwarddiff,
] setup = [ADHelpers] begin
    using InferenceAdapters
    using InferenceAdapters: logdensity, to_logdensity
    using InferenceAdapters.Distributions: Gamma, Poisson

    score(prob, x) = ForwardDiff.value(
        logdensity(prob, [ForwardDiff.Dual(v, 1.0) for v in x])
    )
    gamma = to_logdensity(
        InferenceAdapters.uncertain(Gamma(2.0, 2.0)), [0.2, 0.4]
    )
    @test score(gamma, [1.0, 0.0]) == -Inf
    counts = to_logdensity(InferenceAdapters.uncertain(Poisson(1.0)), [0, 0])
    @test score(counts, [0.0]) ≈ logdensity(counts, [0.0])
end

@testitem "ReverseDiff (compiled) refuses a tape that has gone stale" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using InferenceAdapters
    using InferenceAdapters: logdensity, to_logdensity
    using InferenceAdapters.Distributions: Gamma, logpdf

    # A likelihood of the user's own that takes a different branch.
    function loglik(d, data)
        return d.α > 3 ? logpdf(d, data[1]) : logpdf(d, data[2])
    end
    prob = to_logdensity(
        InferenceAdapters.uncertain(Gamma(2.0, 1.0)), [0.5, 4.0]; loglik
    )
    tape = ReverseDiff.compile(
        ReverseDiff.GradientTape(x -> logdensity(prob, x), [2.0, 1.0])
    )
    gradient = zeros(2)
    ReverseDiff.gradient!(gradient, tape, [2.5, 1.0])
    @test gradient ≈
        ReverseDiff.gradient(x -> logdensity(prob, x), [2.5, 1.0])
    @test_throws "compiled ReverseDiff tape" ReverseDiff.gradient!(
        gradient, tape, [4.0, 1.0]
    )
end

# With no `adtype`, Wren uses Enzyme in reverse, in its strict mode.
@testitem "Wren samples a likelihood over a table with its own backend" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [ADHelpers] begin
    using InferenceAdapters
    using InferenceAdapters: @uncertain, from_inference, to_wren
    using InferenceAdapters.Distributions: Exponential, Gamma, LogNormal,
        Normal, logpdf, mean, std
    using InferenceAdapters.Random: Xoshiro
    using Wren: Wren

    # What studies report of a delay, with gaps.
    studies = (;
        n = [100, 200, 150], mean = [4.0, missing, 4.2],
        sd = [2.1, 1.9, missing],
    )
    function loglik(law, table)
        total = 0.0
        for i in eachindex(table.n)
            middle, spread = table.mean[i], table.sd[i]
            ismissing(middle) || (
                total += logpdf(
                    Normal(mean(law), std(law) / sqrt(table.n[i])), middle
                )
            )
            ismissing(spread) ||
                (total += logpdf(Normal(std(law), 0.2), spread))
        end
        return total
    end
    shape = LogNormal(1.0, 0.5)
    for delay in (
            @uncertain(Gamma(alpha ~ shape, theta ~ Exponential())),
            @uncertain(LogNormal(mu ~ Normal(1.5, 0.5), sigma ~ Exponential())),
            @uncertain(Gamma(alpha ~ shape, theta = 1.0)),
        )
        chain = Wren.nuts(
            Xoshiro(1), to_wren(delay, studies; loglik), 200, 1;
            progress = false
        )
        @test mean(from_inference(delay, chain, mean)) ≈ 4.1 rtol = 0.1
    end
end
