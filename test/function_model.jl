# A model that is a plain function of its arguments.

@testmodule Counts begin
    using Distributions
    half(s) = truncated(Normal(0, s); lower = 0)
    # Reports of cases by the day they fall on, some days after.
    function reported(; cases, delay, s, days)
        chance(k) = cdf(delay, k + 1.0) - cdf(delay, k)
        return [Normal(cases[d.day] * chance(d.wait), s) for d in days]
    end
    weekly(; base, share) = base .* share
    joined(; counts, delay, people) =
        (; counts = reported(; delay, counts...), people = fill(delay, people))
    days = [(; day, wait) for day in 1:4 for wait in 1.0:3.0]
    base = [10.0, 20.0, 30.0, 40.0]
    seen = collect(1.0:12.0)
    export half, reported, weekly, joined, days, base, seen
end

@testsnippet Models begin
    using Accessors: @set
    using InferenceAdapters: @uncertain, priors, uncertain
    listed(obj) = split(sprint(show, MIME("text/plain"), priors(obj)), "\n")
    names_in(m) = [string(row.name) for row in estimated_rows(m)]
    prior, spread = Normal(1.0, 1.0), Exponential(0.5)
    model = @uncertain reported(
        cases = base, delay = LogNormal(mu ~ prior, sigma ~ spread),
        s ~ half(0.5), days = days
    )
end

@testitem "a model that is a function" setup = [Fits, Counts, Models] begin
    x = [0.4, 0.9, 0.6]
    by_hand(s, mu, sigma; cases = base) = logpdf(half(0.5), s) +
        logpdf(prior, mu) + logpdf(spread, sigma) + sum(
        logpdf.(reported(; cases, delay = LogNormal(mu, sigma), s, days), seen)
    )
    @test names_in(model) == ["s", "delay.mu", "delay.sigma"]
    @test logdensity(to_logdensity(model, seen), x) ≈ by_hand(x...)

    # The macro writes a plain call.
    plain = uncertain(
        reported, :s => half(0.5); cases = base,
        delay = uncertain(LogNormal, :mu => prior, :sigma => spread), days
    )
    @test model == plain

    # An array with one prior, in a function that gives an argument.
    shares = product_distribution(fill(Gamma(2.0, 0.5), 4))
    other = @set model.cases = @uncertain weekly(base = base, share ~ shares)
    @test names_in(other) == ["s", "cases.share", "delay.mu", "delay.sigma"]
    share = [0.7, 1.2, 0.9, 1.1]
    @test logdensity(
        to_logdensity(other, seen), [x[1]; share; x[2:3]]
    ) ≈ by_hand(x...; cases = base .* share) + logpdf(shares, share)

    # The fitted function is called with numbers.
    @test reconstruct_rows(model, x) ==
        reported(; cases = base, delay = LogNormal(0.9, 0.6), s = 0.4, days)
end

@testitem "changing a model" setup = [Fits, Counts, Models] begin
    known = @set priors(model).delay.sigma = 0.6
    @test listed(known) ==
        ["s ~ $(half(0.5))", "delay.mu ~ $prior", "delay.sigma = 0.6"]
    line = @uncertain model.delay.sigma ~ half(0.3)
    block = @uncertain model begin
        delay.sigma ~ half(0.3)
    end
    @test line == block == uncertain(model, (:delay, :sigma) => half(0.3))
    @test listed(line)[3] == "delay.sigma ~ $(half(0.3))"
    @test model.delay.template == LogNormal(1.0, 0.5)
    @test (@set model.days = days[1:2]).days == days[1:2]
    @test_throws "`reported` has no argument `dealy` here. There is: s, " @set(
        model.dealy = 1.0
    )
    @test_throws "has no argument `dealy`" model.dealy
    @test startswith(
        sprint(show, MIME("text/plain"), model),
        "reported(s, cases, delay, days) with\ns ~"
    )
end

@testitem "a model of two outputs" setup = [Fits, Counts, Models] begin
    both = uncertain(
        joined; delay = model.delay, people = 3,
        counts = (; cases = base, s = 0.5, days)
    )
    x = [0.9, 0.6]
    people = [1.5, 2.0, 4.0]
    delay = LogNormal(x...)
    expected = logpdf(prior, x[1]) + logpdf(spread, x[2]) +
        sum(logpdf.(delay, people)) +
        sum(logpdf.(reported(; cases = base, delay, s = 0.5, days), seen))
    # The data go by name, in any order.
    @test logdensity(to_logdensity(both, (; people, counts = seen)), x) ≈
        expected
    @test_throws "the data have no `people`. There is: counts" to_logdensity(
        both, (; counts = seen)
    )
    @test_throws "3 distributions for `people`, and there are 2" to_logdensity(
        both, (; counts = seen, people = [1.0, 2.0])
    )
end

@testitem "a mistake in a model is named" setup = [Fits, Counts, Models] begin
    # When it is written.
    short = [1.0, 2.0]
    @test_throws "cases (given): 2 numbers" @uncertain reported(
        cases = short, delay = LogNormal(mu ~ prior, 0.5), s = 1.0, days = days
    )
    @test_throws "`weekly` failed at the starting values" @uncertain(
        reported(
            cases = weekly(base = short, share ~ MvNormal(zeros(3), 1.0)),
            delay = LogNormal(1.0, 0.5), s = 1.0, days = days
        )
    )
    # A part can be changed before the rest fits it.
    nested = @set model.cases = @uncertain weekly(
        base = base, share ~ MvNormal(ones(4), 1.0)
    )
    @test_throws "`weekly` failed at the starting values, as `cases`" to_logdensity(
        (@set nested.cases.base = [1.0, 2.0, 3.0]), seen
    )
    changed = @set model.cases = short
    @test_throws "cases (given): 2 numbers" to_logdensity(changed, seen)
    @test_throws "If it is the prior of a number, write `s ~ ...`" @uncertain(
        reported(
            cases = base, delay = LogNormal(mu ~ prior, 0.5), s = half(0.5),
            days = days
        )
    )
    @test_throws "gives 12 distributions, and there are 5 data" to_logdensity(
        model, seen[1:5]
    )
    @test_throws "`s ~ 0.5` needs a distribution" uncertain(
        reported, :s => 0.5; cases = base, delay = Gamma(2.0, 1.0), days
    )
end

@testitem "a function that only builds a distribution" setup = [
    Fits, Counts, Models,
] begin
    using InferenceAdapters: Uncertain
    using ModifiedDistributions: affine

    law = Normal(1.0, 0.5)
    plain(; mu, sigma) = LogNormal(mu, sigma)
    shifted(; mu, by) = LogNormal(mu + by, 0.5)
    # One that has the parameters it is called with can go into a tree.
    @test (@uncertain plain(mu ~ law, sigma = 0.5)) ==
        uncertain(LogNormal, :mu => law; sigma = 0.5)
    # Any other is called at each step.
    m = @uncertain shifted(mu ~ law, by = 2.0)
    @test !(m isa Uncertain)
    @test reconstruct_rows(m, [0.7]) == LogNormal(2.7, 0.5)
    @test logdensity(to_logdensity(m, [9.0, 12.0]), [0.7]) ≈
        logpdf(law, 0.7) + sum(logpdf.(LogNormal(2.7, 0.5), [9.0, 12.0]))
    # With an argument that has no name it has to be a distribution.
    moved(d; scale) = affine(d; scale = scale + 1.0)
    @test_throws "whose `scale` is the value that it is called with" uncertain(
        moved, Gamma(2.0, 1.0), :scale => Exponential()
    )
end

@testitem "a model through Wren and Turing" setup = [
    Fits, Counts, Models,
] begin
    using DynamicPPL: DynamicPPL
    using Wren: Wren
    using DynamicPPL: @varname

    x = [0.4, 0.9, 0.6]
    expected = logdensity(to_logdensity(model, seen), x)
    values = Wren.@vnt begin
        θ.s := 0.4
        θ.delay.mu := 0.9
        θ.delay.sigma := 0.6
    end
    @test Wren.logjoint(to_wren(model, seen), values) ≈ expected
    given = DynamicPPL.condition(
        to_turing(model, seen), @varname(d.s) => x[1],
        @varname(d.delay.mu) => x[2], @varname(d.delay.sigma) => x[3]
    )
    @test DynamicPPL.logjoint(given, DynamicPPL.VarInfo(given)) ≈ expected
end

@testitem "a fit gives the model back with numbers" setup = [
    Fits, Counts, Models,
] begin
    using FlexiChains

    shared = @set model.cases = @uncertain weekly(
        base = base, share ~ MvNormal(ones(4), 1.0)
    )
    share = [0.7, 1.2, 0.9, 1.1]
    draws = repeat([0.4; share; 0.9; 0.6], 1, 3)
    fit = from_inference(shared, draws, first)
    @test fit.delay == LogNormal(0.9, 0.6)
    @test fit.cases.share == share
    @test fit() == reported(; cases = base .* share, fit.delay, s = 0.4, days)
    @test_throws "still has unknown arguments" shared()
    # So does one draw of its priors.
    drawn = InferenceAdapters.draw_priors(shared)
    @test drawn() == reported(;
        cases = base .* drawn.cases.share, drawn.delay, drawn.s, days
    )
    @test uncertain(model; s = 0.4, delay = (; mu = 0.9, sigma = 0.6))() ==
        reported(; cases = base, delay = LogNormal(0.9, 0.6), s = 0.4, days)
end
