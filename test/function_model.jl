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
    @test names_in(model) == ["delay.mu", "delay.sigma", "s"]
    in_order((s, mu, sigma)) = [mu, sigma, s]
    @test logdensity(to_logdensity(model, seen), in_order(x)) ≈ by_hand(x...)

    # The macro writes a plain call, and keeps the order of the arguments.
    plain = uncertain(
        reported, :s => half(0.5); cases = base,
        delay = uncertain(LogNormal, :mu => prior, :sigma => spread), days
    )
    @test logdensity(to_logdensity(plain, seen), x) ≈ by_hand(x...)

    # An array with one prior, in a function that gives an argument.
    shares = product_distribution(fill(Gamma(2.0, 0.5), 4))
    other = @set model.cases = @uncertain weekly(base = base, share ~ shares)
    @test names_in(other) == ["cases.share", "delay.mu", "delay.sigma", "s"]
    share = [0.7, 1.2, 0.9, 1.1]
    @test logdensity(
        to_logdensity(other, seen), [share; in_order(x)]
    ) ≈ by_hand(x...; cases = base .* share) + logpdf(shares, share)

    # The fitted function is called with numbers.
    @test reconstruct_rows(model, in_order(x)) ==
        reported(; cases = base, delay = LogNormal(0.9, 0.6), s = 0.4, days)
end

@testitem "changing a model" setup = [Fits, Counts, Models] begin
    known = @set priors(model).delay.sigma = 0.6
    lines = ["delay.mu ~ $prior", "delay.sigma = 0.6", "s ~ $(half(0.5))"]
    @test listed(known) == lines
    # At any depth, also where the distribution has no unknown left.
    @test (@set model.delay.sigma = 0.6) == known
    @test (@set known.delay.mu = 0.9).delay == LogNormal(0.9, 0.6)
    @test (@set known.delay.sigma = 0.7).delay ==
        uncertain(LogNormal, :mu => prior; sigma = 0.7)
    fixed = @set model.delay = LogNormal(0.9, 0.6)
    @test (@set fixed.delay.sigma = 0.7).delay == LogNormal(0.9, 0.7)
    both = @set model.delay = uncertain(
        LogNormal(1.0, 0.5), [:mu, :sigma] => MvNormal([1.0, 0.5], 0.01)
    )
    @test_throws "`sigma` shares a prior with the others" @set(
        both.delay.sigma = 0.6
    )
    @test_throws "gives a known value, which has to be a number" @set(
        model.delay.sigma = Exponential()
    )
    @test_throws "there is no `sd`. There is: mu, sigma" @set(
        model.delay.sd = 0.6
    )
    @test_throws "a known value is `@set model.delay.sigma = 0.6`" macroexpand(
        @__MODULE__, :(@uncertain model.delay.sigma = 0.6)
    )
    line = @uncertain model.delay.sigma ~ half(0.3)
    block = @uncertain model begin
        delay.sigma ~ half(0.3)
    end
    @test line == block == uncertain(model, (:delay, :sigma) => half(0.3))
    @test listed(line)[2] == "delay.sigma ~ $(half(0.3))"
    @test model.delay.template == LogNormal(1.0, 0.5)
    @test (@set model.days = days[1:2]).days == days[1:2]
    @test_throws "has no argument `dealy` here. There is: cases, " @set(
        model.dealy = 1.0
    )
    @test_throws "has no argument `dealy`" model.dealy
    # The arguments stay in the order that they were written.
    @test startswith(
        sprint(show, MIME("text/plain"), model),
        "reported(cases, delay, s, days) with\ndelay.mu ~"
    )
end

@testitem "an argument that brings its own unknowns" setup = [
    Fits, Counts, Models,
] begin
    delay = uncertain(LogNormal, :mu => prior; sigma = 0.6)
    model = @uncertain reported(; cases = base, delay = delay, s = 0.4, days)
    @test names_in(model) == ["delay.mu"]
    # An inner call with nothing unknown is just called.
    twice(; x) = 2 .* x
    inner = @uncertain reported(;
        cases = twice(x = base), s ~ half(0.5), delay = Gamma(2.0, 1.0), days
    )
    @test inner.cases == 2 .* base
    @test names_in(inner) == ["s"]
    @test_throws "nothing in `twice` is unknown" @uncertain twice(x = base)
    @test_throws "It has `x`" @uncertain twice(; x = base)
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
    # A whole number is listed as one.
    @test "people = 3" in listed(both)
    # A part that is given twice is two sets of unknowns, and it says so.
    laws(; delay) = delay
    apart(; reports, people) = (; reports, people)
    twice = uncertain(
        apart; people = uncertain(laws; model.delay),
        reports = (; model.delay)
    )
    @test names_in(twice) == [
        "people.delay.mu", "people.delay.sigma",
        "reports.delay.mu", "reports.delay.sigma",
    ]
    note = "# `people.delay` and `reports.delay` have the same priors, and are"
    @test occursin(note, sprint(show, MIME("text/plain"), twice))
    @test !occursin("#", sprint(show, MIME("text/plain"), both))
    # Two numbers with the same prior are not taken for one.
    apart_by(; s1, s2) = [Normal(0, s1), Normal(0, s2)]
    alike = uncertain(apart_by, :s1 => Exponential(), :s2 => Exponential())
    @test !occursin("#", sprint(show, MIME("text/plain"), alike))
    # The data go by name, in any order.
    @test logdensity(to_logdensity(both, (; people, counts = seen)), x) ≈
        expected
    @test_throws "the data have no `people`. There is: counts" to_logdensity(
        both, (; counts = seen)
    )
    @test_throws "3 distributions for `people`, and there are 2" to_logdensity(
        both, (; counts = seen, people = [1.0, 2.0])
    )
    # What a law cannot score is named, and so is what has no density.
    @test_throws ["record 2 of the data for `people` is missing", "Leave"] begin
        to_logdensity(both, (; counts = seen, people = [1.0, missing, 2.0]))
    end
    impossible = to_logdensity(both, (; counts = seen, people = [1, -2, 2]))
    @test_throws "in `people`, record 2, -2, has no density" from_inference(
        impossible, x
    )
    one_each(; m) = (; first = Normal(m, 1.0), rest = fill(Normal(m, 1.0), 2))
    split = uncertain(one_each, :m => prior)
    @test_throws "record 1 of the data for `first` is missing" to_logdensity(
        split, (; first = [missing, 1.0], rest = [1.0, 2.0])
    )
    @test_throws "record 2 of the data for `rest` is NaN" to_logdensity(
        split, (; first = 1.0, rest = [1.0, NaN])
    )
    @test_throws "record 1 of the data for `first` is NaN" to_logdensity(
        split, (; first = [NaN], rest = [1.0, 2.0])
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
    clash = @set nested.cases.base = [1.0, 2.0, 3.0]
    @test_throws "`weekly` failed at the starting values, as `cases`" begin
        to_logdensity(clash, seen)
    end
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

@testitem "a matrix with one prior" setup = [Fits, Counts, Models] begin
    # A type that takes a time for each of three changes in two places.
    struct Changes{T}
        times::T
    end
    base = product_distribution(fill(Uniform(0.0, 10.0), 3, 2))
    InferenceAdapters.parameter_rows(c::Changes) = [
        (; name = :times, value = c.times, prior = base, support = (0.0, 10.0)),
    ]
    InferenceAdapters.named_rows(c::Changes) = [
        (;
            name = :times, value = c.times, prior = base,
            support = (0.0, 10.0), together = true,
        ),
    ]
    InferenceAdapters.reconstruct_rows(::Changes, x::AbstractVector) =
        Changes(reshape(x[1:6], 3, 2))
    changes = Changes(fill(5.0, 3, 2))
    score(c, y) = logpdf(Normal(sum(abs2, c.times), 1.0), y)

    later = product_distribution([Gamma(i + j, 1.0) for i in 1:3, j in 1:2])
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for model in (uncertain(changes, :times => later), changes)
        law = model === changes ? base : later
        problem = to_logdensity(model, 90.0; loglik = score)
        @test logdensity(problem, x) ≈
            logpdf(law, reshape(x, 3, 2)) + logpdf(Normal(91.0, 1.0), 90.0)
    end

    # Known times leave the rest of a model to fit.
    times = [1.0 4.0; 2.0 5.0; 3.0 6.0]
    parts = (; c = changes, s = uncertain(1.0, Exponential()))
    known = uncertain(parts, (:c, :times) => times)
    @test names_in(known) == ["s"]
    @test reconstruct_rows(known, [2.0]).c.times == times

    # The size has to be that of the value.
    @test_throws "`times` is 3 × 2 numbers with one prior" uncertain(
        changes, :times => MvNormal(ones(6), 1.0)
    )
    @test_throws "`times` is 3 × 2 numbers" uncertain(changes, :times => times')
    @test_throws "`times` is 3 × 2 numbers" uncertain(
        changes, :times => Normal()
    )
end

@testitem "a function that takes an argument by its place" setup = [
    Fits, Counts, Models,
] begin
    capped(theta; upper) = truncated(Exponential(theta); upper)
    made = @uncertain capped(theta ~ spread; upper = 3.0)
    @test made isa InferenceAdapters.Uncertain
    @test logdensity(to_logdensity(made, [1.0]), [2.0]) ≈ logpdf(spread, 2.0) +
        logpdf(truncated(Exponential(2.0); upper = 3.0), 1.0)
    # It can be a part of a model.
    law(; delay, days) = [delay for _ in 1:days]
    @test names_in(uncertain(law; delay = made, days = 2)) == ["delay.theta"]
end

@testitem "a model that gives one distribution" setup = [
    Fits, Counts, Models,
] begin
    using Bijectors
    using InferenceAdapters: from_inference

    wide(; mu) = Uniform(0.0, exp(mu))
    model = uncertain(wide, :mu => prior)
    # With no data the priors are scored alone.
    @test logdensity(to_logdensity(model, Float64[]), [0.3]) ≈
        logpdf(prior, 0.3)
    many = repeat([0.5, 0.7], 50)
    problem = to_logdensity(model, many)
    @test logdensity(problem, [0.3]) ≈
        logpdf(prior, 0.3) + sum(logpdf.(wide(; mu = 0.3), many))
    @test !occursin("loglik", repr(problem))
    @test_throws "record 2 of the data is missing" to_logdensity(
        model, [1.0, missing]
    )
    @test_throws "record 2, 9.0, has no density" from_inference(
        to_logdensity(model, [0.5, 9.0]), [0.3]
    )

    several(; mu) = (; a = [wide(; mu), wide(; mu)], b = wide(; mu))
    data = (; a = [0.5, 9.0], b = 0.5)
    fitted = to_logdensity(uncertain(several, :mu => prior), data)
    @test_throws "in `a`, record 2, 9.0, has" from_inference(fitted, [0.3])
    @test_throws "a named tuple with `a`, `b`" to_logdensity(
        uncertain(several, :mu => prior), [1.0]
    )
end

@testitem "a law of many values prints in short" setup = [
    Fits, Counts, Models,
] begin
    total(; x) = Normal(sum(x), 1.0)
    prints(law) = only(listed(uncertain(total, :x => law)))
    gammas = product_distribution(fill(Gamma(1.0, 2.0), 40))
    @test prints(gammas) ==
        "x ~ product_distribution(fill($(Gamma(1.0, 2.0)), 40))"
    # This is an `MvNormal` in Distributions.
    normals = product_distribution(fill(Normal(1.0, 2.0), 40))
    @test prints(normals) ==
        "x ~ product_distribution(fill($(Normal(1.0, 2.0)), 40))"
    @test prints(MvNormal(1.0:40.0, 1.0)) == "x ~ MvNormal of 40 values"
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

    x = [0.9, 0.6, 0.4]
    expected = logdensity(to_logdensity(model, seen), x)
    values = Wren.@vnt begin
        θ.s := 0.4
        θ.delay.mu := 0.9
        θ.delay.sigma := 0.6
    end
    @test Wren.logjoint(to_wren(model, seen), values) ≈ expected
    given = DynamicPPL.condition(
        to_turing(model, seen), @varname(d.s) => x[3],
        @varname(d.delay.mu) => x[1], @varname(d.delay.sigma) => x[2]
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
    draws = repeat([share; 0.9; 0.6; 0.4], 1, 3)
    fit = from_inference(shared, draws, first)
    @test fit.delay == LogNormal(0.9, 0.6)
    @test fit.cases.share == share
    @test fit() == reported(; cases = base .* share, fit.delay, s = 0.4, days)
    @test_throws "still has unknown arguments" shared()
    # A model inside a named tuple is called as well, and can be replaced.
    law(; counts) = reported(; delay = LogNormal(0.9, 0.6), counts...)
    inside = uncertain(
        law; counts = (; cases = shared.cases, s = 0.4, days = days)
    )
    fitted = from_inference(inside, repeat(share, 1, 3), first)
    @test fitted() == law(; counts = (; cases = base .* share, s = 0.4, days))
    @test (@set fitted.counts.cases = base)() ==
        law(; counts = (; cases = base, s = 0.4, days))
    # So does one draw of its priors.
    drawn = InferenceAdapters.draw_priors(shared)
    @test drawn() == reported(;
        cases = base .* drawn.cases.share, drawn.delay, drawn.s, days
    )
    @test uncertain(model; s = 0.4, delay = (; mu = 0.9, sigma = 0.6))() ==
        reported(; cases = base, delay = LogNormal(0.9, 0.6), s = 0.4, days)
end

@testitem "arguments that share a prior" setup = [Fits, Counts, Models] begin
    using LinearAlgebra: I, Symmetric

    line(; start, slope, days) = [Normal(start + slope * d, 0.5) for d in days]
    law = MvNormal([1.0, 0.2], Symmetric([1.0 0.3; 0.3 0.5]))
    model = @uncertain line(days = 1:4, (start, slope) ~ law)
    @test listed(uncertain(line, [:start, :slope] => law; days = 1:4)) ==
        ["(start, slope) ~ $law"]
    @test names_in(model) == ["start", "slope"]
    @test listed(model) == ["(start, slope) ~ $law"]
    @test repr(model) == "line(days, start, slope)"
    y = [1.0, 2.0, 1.5, 3.0]
    x = [0.8, 0.4]
    @test logdensity(to_logdensity(model, y), x) ≈
        logpdf(law, x) + sum(logpdf.(Normal.(0.8 .+ 0.4 .* (1:4), 0.5), y))

    # A fit has each under its own name.
    using FlexiChains
    fit = from_inference(model, repeat(x, 1, 3), first)
    @test (fit.start, fit.slope) == (0.8, 0.4)
    @test fit() == line(; start = 0.8, slope = 0.4, days = 1:4)
    known = uncertain(model; start = 1.0, slope = 0.0)
    @test known() == line(; start = 1.0, slope = 0.0, days = 1:4)
    other = MvNormal([0.0, 0.0], 1.0)
    @test listed(uncertain(model, [:start, :slope] => other)) ==
        ["(start, slope) ~ $other"]
    @test_throws "`slope` shares a prior with the others" model.slope
    @test_throws "`slope` shares a prior with the others" @set model.slope = 1.0
    @test_throws "`slope` shares a prior with the others" uncertain(
        model; slope = 1.0
    )
    @test_throws "has 2 value(s) and `(start, slope, days)` has 3" uncertain(
        line, [:start, :slope, :days] => law
    )
    # The values stay in the range of the prior of each.
    positive = product_distribution([Gamma(2.0, 1.0), Beta(2.0, 2.0)])
    rows = estimated_rows(uncertain(model, [:start, :slope] => positive))
    @test [row.support for row in rows] == [(0.0, Inf), (0.0, 1.0)]
    # A fit starts where the prior has its middle, inside its range.
    waits(; a, s) = [Gamma(a, s)]
    for law in (MvLogNormal(zeros(2), 0.25I), positive)
        start = uncertain(waits, [:a, :s] => law)
        problem = to_logdensity(start, [2.0]; unconstrained = true)
        z = to_unconstrained(problem)
        x, logjac = to_constrained(problem, z)
        @test x ≈ mean(law)
        @test logdensity(problem, z) ≈
            logpdf(law, x) + logpdf(Gamma(x...), 2.0) + logjac
    end
    @test_throws "add up to one, so (a, s) are not free" uncertain(
        waits, [:a, :s] => Dirichlet([2.0, 2.0])
    )
    @test_throws "add up to one, so (mu, sigma) are not free" uncertain(
        Normal(0.5, 0.5), [:mu, :sigma] => Dirichlet([2.0, 2.0])
    )
end

@testitem "a type of your own is a model" setup = [Fits, Counts, Models] begin
    using ADTypes: AutoForwardDiff
    using DifferentiationInterface: gradient
    using ForwardDiff: ForwardDiff

    struct Village{T <: Real}
        people::Int
        share::T
        spread::T
    end
    seen(v::Village, y) = logpdf(Normal(v.people * v.share, v.spread), y)
    law = Beta(2, 2)
    model = uncertain(Village, 100, :share => law; spread = 0.5)
    @test listed(model) == ["people = 100", "share ~ $law", "spread = 0.5"]
    @test model == @uncertain Village(100, share ~ law, spread = 0.5)
    @test model == uncertain(
        Village, :spread => 0.5, :people => 100, :share => law
    )
    problem = to_logdensity(model, 42.0; loglik = seen)
    @test logdensity(problem, [0.4]) ≈
        logpdf(law, 0.4) + logpdf(Normal(40.0, 0.5), 42.0)
    @test (@set model.share = 0.4)() == Village(100, 0.4, 0.5)
    both = MvNormal([0.5, 1.0], 0.1)
    @test names_in(uncertain(Village, 100, [:share, :spread] => both)) ==
        ["share", "spread"]

    # Fields of one type stay so where some of them are known.
    struct Steps{T <: Real, V <: AbstractVector}
        first::T
        rest::Vector{T}
        last::T
        days::V
    end
    steps = uncertain(
        Steps, :first => Normal(); rest = [1, 2], last = 1, days = 1:2
    )
    walked(v, y) = logpdf(Normal(v.first + sum(v.rest[v.days]), v.last), y)
    walk = to_logdensity(steps, 4.0; loglik = walked)
    @test gradient(z -> logdensity(walk, z), AutoForwardDiff(), [0.2]) ≈
        [(4.0 - 3.2) - 0.2]
    @test (@set steps.first = 0.5)().rest == [1.0, 2.0]

    struct Weighted{T <: Real, V <: AbstractVector{T}}
        level::T
        weights::V
    end
    weighted = uncertain(Weighted, :level => Normal(); weights = [1.0, 2.0])
    score(v, y) = logpdf(Normal(v.level * sum(v.weights), 1.0), y)
    problem = to_logdensity(weighted, 1.0; loglik = score)
    @test gradient(z -> logdensity(problem, z), AutoForwardDiff(), [0.2]) ≈
        [3 * (1.0 - 0.6) - 0.2]
    struct Between{T <: Real}
        level::T
        ends::NTuple{2, T}
    end
    @test_throws "Give each field a type parameter of its own" uncertain(
        Between, :level => Normal(); ends = (0.0, 1.0)
    )

    fields = "`Village` has the fields people, share, spread"
    @test_throws fields uncertain(Village, 100, :share => law)
    @test_throws fields uncertain(Village, 100, 0.5, :shared => law)
    struct Fixed
        share::Float64
    end
    @test_throws "`share` of `Fixed` is a `Float64`, which cannot" uncertain(
        Fixed, :share => law
    )
end
