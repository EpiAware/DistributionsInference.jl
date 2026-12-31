# Priors and known values by name.

@testsnippet Named begin
    using InferenceAdapters: @uncertain, Cell, Level, path_hint, priors,
        uncertain, value_paths

    listed(obj) = split(sprint(show, MIME("text/plain"), priors(obj)), "\n")
    message(f) =
    try
        f()
        "no error"
    catch err
        err isa Union{ArgumentError, DimensionMismatch} || rethrow()
        sprint(showerror, err)
    end

    # A linear predictor over `1 + age * sex + week + (1 | place)`.
    struct Risk{F, S, Z}
        fixed::F
        σ::S
        z::Z
    end
    risk = Risk(zeros(5), 0.3, zeros(2))
    # The type picks these priors, so it says that they are defaults.
    picked(args...) = (; row(args...)..., default = true)
    InferenceAdapters.parameter_rows(r::Risk) = [
        picked(:fixed, r.fixed, Normal(), (-Inf, Inf)),
        picked(Symbol("place.σ"), r.σ, Exponential(0.5)),
        picked(Symbol("place.z"), r.z, Normal(), (-Inf, Inf)),
    ]
    InferenceAdapters.reconstruct_rows(::Risk, x::AbstractVector) =
        Risk(x[1:5], x[6], x[7:8])
    InferenceAdapters.model_priors(::Risk) = [Symbol("place.z")]
    old, male = Level(:age, "old"), Level(:sex, "M")
    names = [:intercept, old, male, Cell([old, male]), :week]
    function InferenceAdapters.value_paths(r::Risk, row)
        row.name === :fixed ||
            return invoke(value_paths, Tuple{Any, Any}, r, row)
        return [
            n === :intercept ? (n,) : [(n,), (:coef,)] for n in names
        ]
    end
    InferenceAdapters.path_hint(::Risk, path) =
        path == (Level(:age, "young"),) ?
        "The other levels are compared with it. " :
        path == (:place, :z) ? "Set `place.σ` instead." : ""
    risk_loglik(r, y) = logpdf(Normal(sum(r.fixed) + r.σ * sum(r.z), 1.0), y)
end

@testitem "uncertain: a family and a distribution" setup = [
    Fits, Named,
] begin
    using Statistics: mean

    law = LogNormal(0.7, 0.2)
    delay = @uncertain Gamma(alpha ~ law, theta = 1.0)
    @test listed(delay) == ["alpha ~ $law", "theta = 1.0"]
    for same in (
            uncertain(Gamma, :alpha => law; theta = 1.0),
            uncertain(Gamma, :theta => 1.0, :alpha => law),
            uncertain(Gamma, :alpha => law, 1.0),
            @uncertain(Gamma(alpha ~ law, 1.0)),
            uncertain(Gamma(2.0, 1.0), :alpha => law),
            uncertain(uncertain(Gamma(2.0, 1.0)), :alpha => law; theta = 1.0),
        )
        @test listed(same) == listed(delay)
        @test logdensity(to_logdensity(same, [2.0, 3.0]), [2.5]) ≈
            logpdf(law, 2.5) + sum(logpdf.(Gamma(2.5, 1.0), [2.0, 3.0]))
    end
    @test only(estimated_rows(delay)).value ≈ mean(law)
    @test string(delay) == "Gamma(alpha ~ $law, theta = 1.0)"

    # Nothing is changed in place.
    uncertain(delay; alpha = 3.0)
    @test listed(delay)[1] == "alpha ~ $law"
    # Every number gets its default, and what was chosen stays.
    @test listed(uncertain(delay)) == [
        "alpha ~ $law",
        "theta ~ $(last(estimated_rows(Gamma(2.0, 1.0))).prior)    # default",
    ]

    @test occursin(
        "needs a prior or a number for `theta`", message() do
            uncertain(Gamma, :alpha => law)
        end
    )
    @test occursin(
        "one value too many", message() do
            uncertain(Gamma, :alpha => law, 1.0, 2.0)
        end
    )
    @test occursin(
        "no `shape`. There is: alpha, theta", message() do
            uncertain(Gamma(2.0, 1.0), :shape => law)
        end
    )
    @test occursin(
        "has no name", message() do
            uncertain(Gamma(2.0, 1.0), law)
        end
    )
    @test occursin(
        "or a number; got", message() do
            uncertain(Gamma(2.0, 1.0), :alpha => "2")
        end
    )
end

@testitem "uncertain: the more specific name wins, in any order" setup = [
    Fits, Named,
] begin
    a, b, c = Normal(0.0, 2.0), Normal(0.0, 0.5), Normal(1.0, 0.1)
    lines = [:coef => a, :age => b, Cell([male, :age]) => c, :sex => 0]
    want = [
        "intercept ~ $(Normal())    # default", "age[\"old\"] ~ $b",
        "sex[\"M\"] = 0", "age[\"old\"] & sex[\"M\"] ~ $c", "week ~ $a",
        "place.σ ~ $(Exponential(0.5))    # default",
    ]
    @test listed(uncertain(risk, lines...)) == want
    @test listed(uncertain(risk, reverse(lines)...)) == want
    @test want == listed(
        @uncertain risk begin
            sex = 0
            sex["M"] & age ~ c
            age ~ b
            coef ~ a
        end
    )
    # The name of a row is all of its values, and broader than any term.
    @test listed(uncertain(risk, :fixed => a, :coef => b))[[1, 5]] ==
        ["intercept ~ $a", "week ~ $b"]

    @test occursin(
        "`age[\"old\"]` is set twice, by `age ~ $a` and by `age = 0`",
        message(() -> uncertain(risk, :age => a, :age => 0))
    )
    @test occursin(
        "is set twice", message() do
            uncertain(risk, Cell([old, :sex]) => a, Cell([:age, male]) => b)
        end
    )
    @test occursin(
        "around it mean. Set `place.σ` instead.", message() do
            uncertain(risk, (:place, :z) => a)
        end
    )
    @test occursin(
        "The other levels are compared with it. There is:", message() do
            uncertain(risk, (:age, "young") => a)
        end
    )
    @test !occursin("place.z", message(() -> uncertain(risk, :plaice => a)))

    # A name for two things is refused, and not given to both.
    struct Twice end
    InferenceAdapters.parameter_rows(::Twice) = [
        row(:coef, [0.0], Normal(), (-Inf, Inf)),
        row(:slopes, zeros(2), Normal(), (-Inf, Inf)),
    ]
    InferenceAdapters.value_paths(::Twice, row) =
        row.name === :coef ? [(:coef,)] : [(:a,), (:coef,)]
    @test occursin(
        "the name of two things", message() do
            uncertain(Twice(), :coef => a)
        end
    )
end

@testitem "uncertain: with no names, each value gets its usual prior" setup = [
    Fits, Named,
] begin
    # Known values go back to the prior that the type gave them.
    held = uncertain(risk, :week => 0.3, (:place, :σ) => 0.1)
    @test listed(uncertain(held))[5:6] ==
        [
        "week ~ $(Normal())    # default",
        "place.σ ~ $(Exponential(0.5))    # default",
    ]

    struct Known end
    usual = [Normal(0.0, 0.1), Normal(0.0, 0.2)]
    InferenceAdapters.parameter_rows(::Known) = [
        row(:a, [1.0, 2.0], Normal(), (-Inf, Inf)),
        row(:b, [1.0, 2.0], Normal(), (-Inf, Inf)),
    ]
    InferenceAdapters.reconstruct_rows(::Known, x::AbstractVector) = x
    InferenceAdapters.named_rows(d::Known) = map(parameter_rows(d)) do r
        r = merge(r, (; prior = r.value))
        r.name === :a ? (; r..., usual) : r
    end
    model = uncertain(Known())
    @test [r.prior for r in estimated_rows(model)] ==
        [usual, [Normal(1.0, 1.0), Normal(2.0, 2.0)]]
    @test [r.default for r in InferenceAdapters.named_rows(model)] ==
        [true, true]
    @test reconstruct_rows(uncertain(Known(), :a => usual[1]), [5.0, 6.0]) ==
        [5.0, 6.0, 1.0, 2.0]
end

@testitem "uncertain: the density of a part-known array" setup = [
    Fits, Named,
] begin
    t = TDist(4)
    model = @uncertain risk begin
        age ~ t
        week = 0.25
        place.σ ~ Gamma(2.0, 0.2)
    end
    problem = to_logdensity(model, 0.4; loglik = risk_loglik)
    x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    @test logdensity(problem, x) ≈ sum(logpdf.(Normal(), x[[1, 3, 4, 6, 7]])) +
        logpdf(t, 0.2) + logpdf(Gamma(2.0, 0.2), 0.5) +
        risk_loglik(Risk([x[1:4]; 0.25], 0.5, x[6:7]), 0.4)
    @test from_inference(problem, x).fixed == [x[1:4]; 0.25]
    @test @inferred(logdensity(problem, x)) isa Float64
end

@testitem "uncertain: the labels of an array that is known in part" setup = [
    Fits, Named,
] begin
    struct Labelled{T}
        b::T
    end
    InferenceAdapters.parameter_rows(a::Labelled) =
        [(; row(:b, a.b, Normal())..., labels = ["N", "S", "E"])]
    InferenceAdapters.reconstruct_rows(::Labelled, x::AbstractVector) =
        Labelled(x)
    part = uncertain(Labelled(zeros(3)), (:b, "S") => 1.0)
    @test only(estimated_rows(part)).labels == ["N", "E"]
    @test reconstruct_rows(part, [0.2, 0.3]).b == [0.2, 1.0, 0.3]
end

@testitem "uncertain: joint priors" setup = [Fits, Named] begin
    using Bijectors: Bijectors
    using Random: Xoshiro

    law = MvNormal([1.5, 0.5], [0.04 0.01; 0.01 0.02])
    y, x = [2.0, 5.0], [1.4, 0.6]
    delay = @uncertain LogNormal((mu, sigma) ~ law)
    @test listed(delay) == ["(mu, sigma) ~ $law"]
    want = logpdf(law, x) + sum(logpdf.(LogNormal(x...), y))
    @test logdensity(to_logdensity(delay, y), x) ≈ want
    @test [row.value for row in estimated_rows(delay)] ≈ [1.5, 0.5]
    # In the order of its names, whatever the order in the object.
    turned = uncertain(LogNormal(1.5, 0.5), [:sigma, :mu] => law)
    @test logdensity(to_logdensity(turned, y), x) ≈
        logpdf(law, reverse(x)) + sum(logpdf.(LogNormal(x...), y))

    # Beside other priors, and over part of an array.
    model = uncertain(risk, [old, (:place, :σ)] => law)
    z = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    @test logdensity(to_logdensity(model, 0.4; loglik = risk_loglik), z) ≈
        logpdf(law, z[[2, 6]]) + sum(logpdf.(Normal(), z[[1, 3, 4, 5, 7, 8]])) +
        risk_loglik(Risk(z[1:5], z[6], z[7:8]), 0.4)

    # The posterior of one fit is the prior of the next, by its own names.
    draws = [1.5, 0.5] .+ 0.1 .* randn(Xoshiro(1), 2, 50)
    posterior = to_parameter_distribution(
        uncertain(LogNormal(1.5, 0.5)), draws
    )
    again = uncertain(LogNormal(1.5, 0.5), posterior)
    @test logdensity(to_logdensity(again, y), x) ≈
        logpdf(posterior, x) + sum(logpdf.(LogNormal(x...), y))

    @test occursin("shares a prior", message(() -> uncertain(delay; mu = 1.0)))
    @test occursin(
        "takes no other", message() do
            uncertain(LogNormal(), [:mu, :sigma] => law, :mu => 1.0)
        end
    )
    @test occursin(
        "2 value(s) and `(mu)` has 1", message() do
            uncertain(LogNormal(), [:mu] => law)
        end
    )
end

@testitem "uncertain: a model as a named tuple" setup = [Fits, Named] begin
    using Statistics: mean

    delay = @uncertain Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
    parts = (; delay, seed = 10.0, known = Gamma(3.0, 2.0), table = [1, 2])
    model = @uncertain parts begin
        seed ~ LogNormal(2.0, 1.0)
        delay.theta ~ Exponential(1.0)
    end
    @test listed(model) == [
        "delay.alpha ~ $(LogNormal(0.7, 0.2))",
        "delay.theta ~ $(Exponential(1.0))",
        "seed ~ $(LogNormal(2.0, 1.0))", "known.alpha = 3.0",
        "known.theta = 2.0",
    ]
    @test listed(parts)[3] == "seed = 10.0"
    loglik(m, y) =
        sum(logpdf.(m.delay, y)) - m.seed / mean(m.known) + m.table[2]
    problem = to_logdensity(model, [2.0]; loglik)
    @test logdensity(problem, [2.0, 1.5, 9.0]) ≈
        logpdf(LogNormal(0.7, 0.2), 2) +
        logpdf(Exponential(1.0), 1.5) + logpdf(LogNormal(2.0, 1.0), 9) +
        logpdf(Gamma(2.0, 1.5), 2.0) - 1.5 + 2
    @test @inferred(logdensity(problem, [2.0, 1.5, 9.0])) isa Float64
    fitted = from_inference(problem, [2.0, 1.5, 9.0])
    @test fitted.delay == Gamma(2.0, 1.5)
    @test fitted.seed == 9.0
    @test fitted.known === parts.known
    # A group of settings in one.
    @test listed(uncertain(parts, :delay => (; theta = 2.0)))[2] ==
        "delay.theta = 2.0"

    @test occursin(
        "There is: delay, seed", message() do
            uncertain(parts, (:dealy, :alpha) => 1.0)
        end
    )
    @test occursin(
        "goes to one part", message() do
            uncertain(parts, [:seed, :known] => MvNormal([1.0, 1.0]))
        end
    )
end

@testitem "uncertain: a tree" setup = [Fits, Named] begin
    using ComposedDistributions: compose, pool, resolve, sequential, shared,
        update
    import ComposedDistributions

    law = LogNormal(1.0, 0.1)
    tree = compose((a = Gamma(2.0, 1.0), b = LogNormal(1.0, 0.5)))
    first_known = uncertain(tree, (:a, :alpha) => 3.0)
    @test first_known == compose((a = Gamma(3.0, 1.0), b = LogNormal(1.0, 0.5)))
    fitted = uncertain(first_known, (:b, :mu) => law)
    @test listed(fitted) ==
        ["a.alpha = 3.0", "a.theta = 1.0", "b.mu ~ $law", "b.sigma = 0.5"]
    @test uncertain(fitted, (:b, :mu) => 1.0) == first_known

    # A shared delay is one, under its tag and every place that it has.
    both = shared(:rate, Gamma(2.0, 1.0))
    steps = sequential(:c => both, :d => Gamma(1.0, 1.0))
    tied = compose((a = both, b = steps))
    for path in ((:rate, :alpha), (:a, :alpha), (:b, :c, :alpha))
        changed = uncertain(tied, path => law)
        @test listed(changed)[1:2] == ["rate.alpha ~ $law", "rate.theta = 1.0"]
        @test length(estimated_rows(changed)) == 1
        @test uncertain(tied, path => 3.0) == compose(
            (
                a = shared(:rate, Gamma(3.0, 1.0)),
                b = sequential(
                    :c => shared(:rate, Gamma(3.0, 1.0)), :d => Gamma(1.0, 1.0)
                ),
            )
        )
    end
    for other in ((:b, :c, :alpha), (:rate, :alpha))
        @test occursin(
            "`rate.alpha` is set twice", message() do
                uncertain(tied, (:a, :alpha) => 3.0, other => 2.0)
            end
        )
    end

    # A pool has the numbers of its population.
    member = ComposedDistributions.uncertain(
        Gamma(2.0, 1.0); alpha = pool(:town)
    )
    towns = compose((north = member, south = member))
    narrow = uncertain(towns, (:town, :sigma) => Exponential(0.1))
    @test "town.sigma ~ $(Exponential(0.1))" in listed(narrow)
    known = uncertain(narrow, (:town, :sigma) => 0.2)
    @test "town.sigma = 0.2" in listed(known)
    @test length(estimated_rows(known)) == length(estimated_rows(towns)) - 1
    back = uncertain(known, (:town, :sigma) => Exponential(0.1))
    @test sort(listed(back)) == sort(listed(narrow))

    # Probabilities are one thing, as they add to one.
    outcome = resolve(
        :death => (Gamma(1.5, 1.0), 0.3), :home => Gamma(2.0, 1.5)
    )
    course = sequential(:x => Gamma(2.0, 1.0), :out => outcome)
    @test last(listed(course)) == "out.branch_probs = [0.3, 0.7]"
    flat = uncertain(course, (:out, :branch_probs) => Dirichlet([2.0, 3.0]))
    @test last(listed(flat)) == "out.branch_probs ~ $(Dirichlet([2.0, 3.0]))"
    @test uncertain(flat, (:out, :branch_probs) => [0.3, 0.7]) == course
    @test last(listed(uncertain(course))) ==
        "out.branch_probs ~ $(Dirichlet(ones(2)))"
    @test occursin(
        "is 2 numbers with one prior", message() do
            uncertain(course, (:out, :branch_probs) => 0.3)
        end
    )
end

@testitem "uncertain: what a wrapper holds is listed as it is" setup = [
    Fits, Named,
] begin
    using ComposedDistributions: sequential
    using ConvolvedDistributions: convolved
    using ModifiedDistributions: affine
    import ComposedDistributions

    law = LogNormal(0.7, 0.2)
    delay = ComposedDistributions.uncertain(Gamma(2.0, 1.0); alpha = law)
    own = ["alpha ~ $law", "theta = 1.0"]
    @test listed(delay) == own
    @test listed(truncated(delay; upper = 9.0)) == own
    @test listed(affine(delay; scale = 2.0))[1:2] == own
    @test listed(convolved(delay, LogNormal(1.0, 0.5))) ==
        ["c1.alpha ~ $law", "c1.theta = 1.0", "c2.mu = 1.0", "c2.sigma = 0.5"]
    # What a part has given is fixed there, and the rest can have a prior.
    total = convolved(delay, LogNormal(1.0, 0.5))
    changed = uncertain(total, (:c1, :alpha) => 2.0, (:c2, :mu) => law)
    @test listed(changed) ==
        ["c1.alpha = 2.0", "c1.theta = 1.0", "c2.mu ~ $law", "c2.sigma = 0.5"]
    @test reconstruct_rows(changed, [1.5]) ==
        convolved(Gamma(2.0, 1.0), LogNormal(1.5, 0.5))
    scaled = uncertain(affine(delay; scale = 2.0), :alpha => Exponential())
    @test listed(scaled)[1] ==
        "alpha ~ $(Exponential())"
    @test occursin(
        "is fixed in the object", message() do
            uncertain(total, (:c1, :theta) => law)
        end
    )
    steps = sequential(:a => delay, :b => Gamma(1.0, 1.0))
    for whole in (truncated(steps; upper = 20.0), truncated(steps; on = :b))
        changed = uncertain(whole, (:b, :alpha) => law)
        @test typeof(changed).name === typeof(whole).name
        @test listed(changed) ==
            [
            "a.alpha ~ $law", "a.theta = 1.0", "b.alpha ~ $law",
            "b.theta = 1.0",
        ]
    end
    @test listed(uncertain(truncated(delay; upper = 9.0); theta = 2.0)) ==
        ["alpha ~ $law", "theta = 2.0"]
    # Whole numbers are not estimated.
    @test occursin(
        "is fixed in the object", message() do
            uncertain(Binomial(10, 0.3); n = 5.0)
        end
    )
end

@testitem "priors: reading, and changing with `@set`" setup = [
    Fits, Named,
] begin
    using Accessors: @set

    law = Normal(0.0, 0.1)
    model = uncertain(risk, :age => law)
    p = priors(model)
    @test p.age["old"] == law
    @test p.place.σ == Exponential(0.5)
    @test propertynames(p) == [:intercept, :age, :sex, names[4], :week, :place]
    @test occursin("no `place.tau`", message(() -> p.place.tau))
    @test sprint(show, p) == "priors of 6 value(s)"

    @test listed(@set priors(model).place.σ = 0.2)[6] == "place.σ = 0.2"
    @test listed(@set priors(model).week = law)[5] == "week ~ $law"
    @test listed(@set priors(model).age["old"] = 1.0)[2] == "age[\"old\"] = 1.0"
    nested = (; risk = model, seed = 10.0)
    @test listed(@set priors(nested).risk.place.σ = 0.2)[6] ==
        "risk.place.σ = 0.2"
    @test listed(@set priors(nested).seed = LogNormal())[end] ==
        "seed ~ $(LogNormal())"
end

@testitem "@uncertain: what is written wrongly" setup = [Named, Fits] begin
    expand(ex) =
    try
        macroexpand(@__MODULE__, ex)
        "no error"
    catch err
        sprint(showerror, err)
    end
    @test occursin("nothing is marked", expand(:(@uncertain Gamma(2.0, 1.0))))
    @test occursin("takes an object and a block", expand(:(@uncertain x y)))
    @test occursin(
        "a line is `name ~ prior`", expand(
            :(
                @uncertain x begin
                    age
                end
            )
        )
    )
    @test occursin(
        "is not a name", expand(
            :(
                @uncertain x begin
                    2.0 ~ Normal()
                end
            )
        )
    )
    @test occursin(
        "`[alpha, theta]` is not a name", expand(
            :(
                @uncertain x begin
                    [alpha, theta] ~ Normal()
                end
            )
        )
    )
    # A `~` in any call, and in a call inside another.
    pair = @uncertain (; a = Gamma(alpha ~ Exponential(), 1.0), b = 2.0)
    @test listed(pair)[1] == "a.alpha ~ $(Exponential())"
    # A level under a dotted name.
    line = @macroexpand @uncertain x begin
        place.σ.region["down"] ~ Normal()
    end
    @test occursin(":place, :σ", string(line))
    @test occursin("(:region, \"down\")", string(line))
    # A call among the terms of a formula, which Julia reads as a function.
    line = @macroexpand @uncertain x begin
        log(week) = 0
    end
    @test occursin("log(week)", string(line))
end

@testitem "uncertain: flat priors through each sampler" setup = [
    Fits, Named,
] begin
    using Random: Xoshiro
    using Statistics: mean
    using DynamicPPL: VarName
    using FlexiChains: FlexiChain
    using Turing: Flat, FlatPos, NUTS, sample
    using Wren: Wren

    y = rand(Xoshiro(1), LogNormal(1.0, 0.5), 200)
    peak = mean(log.(y))
    spread = sqrt(mean(abs2, log.(y) .- peak))
    # A flat law has no mean, so the fit starts at the usual value.
    delay = uncertain(LogNormal, :mu => Flat(), :sigma => FlatPos(0.0))
    @test [row.value for row in estimated_rows(delay)] == [0.0, 1.0]
    parts = (; delay, scale = 2.0)
    loglik(m, y) = sum(logpdf.(m.delay, y))
    @test logdensity(to_logdensity(parts, y; loglik), [1.0, 0.5]) ≈
        sum(logpdf.(LogNormal(1.0, 0.5), y))

    turing = sample(
        Xoshiro(2), InferenceAdapters.to_turing(parts, y; loglik), NUTS(), 400;
        chain_type = FlexiChain{VarName}, progress = false
    )
    wren = Wren.nuts(
        Xoshiro(3), InferenceAdapters.to_wren(parts, y; loglik), 400, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    for chain in (turing, wren)
        fitted = from_inference(parts, chain, mean)
        @test fitted.scale == 2.0
        @test fitted.delay.μ ≈ peak atol = 0.05
        @test fitted.delay.σ ≈ spread atol = 0.05
    end
end

@testitem "uncertain: a joint prior beside known values of a row" setup = [
    Fits, Named,
] begin
    using Bijectors: Bijectors
    using LinearAlgebra: I
    using Random: Xoshiro

    # A type that is built again, with rows of its unknown values only.
    struct Slopes{V}
        settings::V
    end
    labels = ["a", "b", "c", "d"]
    function InferenceAdapters.parameter_rows(s::Slopes)
        free = findall(x -> !(x isa Real), s.settings)
        prior = map(identity, s.settings[free])
        return [
            (;
                row(:slope, zeros(length(free)), prior, (-Inf, Inf))...,
                labels = labels[free],
            ),
        ]
    end
    function InferenceAdapters.reconstruct_rows(s::Slopes, x::AbstractVector)
        free = findall(x -> !(x isa Real), s.settings)
        return [
            i in free ? x[findfirst(==(i), free)] : s.settings[i] for i in 1:4
        ]
    end
    InferenceAdapters.named_rows(s::Slopes) = [
        (; row(:slope, zeros(4), s.settings, (-Inf, Inf))..., labels),
    ]
    InferenceAdapters.with_named_rows(::Slopes, rows) = Slopes(
        only(rows).prior isa AbstractArray ? only(rows).prior :
            fill(only(rows).prior, 4)
    )
    all_free = Slopes(fill(Normal(), 4))
    slope(l) = (:slope, l)
    law = MvNormal([0.1, 0.2], [1.0 0.3; 0.3 1.0])
    for lines in (
            (slope("b") => 0.3, [slope("c"), slope("d")] => law),
            ([slope("c"), slope("d")] => law, slope("b") => 0.3),
        )
        model = uncertain(all_free, lines...)
        prob = to_logdensity(model, nothing; loglik = no_data)
        @test logdensity(prob, [0.5, 0.6, 0.7]) ≈
            logpdf(Normal(), 0.5) + logpdf(law, [0.6, 0.7])
        @test reconstruct_rows(model, [0.5, 0.6, 0.7]) == [0.5, 0.3, 0.6, 0.7]
    end

    # A fit that knew one of them is passed on.
    held = uncertain(all_free, slope("b") => 0.3)
    fitted = to_parameter_distribution(held, randn(Xoshiro(1), 3, 40))
    next = to_logdensity(
        uncertain(held, fitted), nothing; loglik = no_data
    )
    @test logdensity(next, [0.5, 0.6, 0.7]) ≈ logpdf(fitted, [0.5, 0.6, 0.7])
    other = uncertain(all_free, slope("c") => 0.3)
    @test occursin(
        "not over the same `slope`", message() do
            uncertain(other, fitted)
        end
    )

    struct Turned2 end
    InferenceAdapters.parameter_rows(::Turned2) =
        [row(:turned, zeros(2), Normal(), (-Inf, Inf))]
    InferenceAdapters.named_rows(::Turned2) =
        [row(:slope, zeros(2), Normal(), (-Inf, Inf))]
    InferenceAdapters.with_named_rows(t::Turned2, rows) = t
    @test occursin(
        "estimates other numbers in its place", message() do
            uncertain(Turned2(), [(:slope, 1), (:slope, 2)] => law)
        end
    )
end

@testitem "uncertain: a joint prior in a tree and in a named tuple" setup = [
    Fits, Named, Trees,
] begin
    using Bijectors: Bijectors
    using Random: Xoshiro
    using ComposedDistributions: compose

    law = to_parameter_distribution(
        uncertain(LogNormal(1.5, 0.5)),
        [1.5, 0.5] .+ 0.1 .* randn(Xoshiro(1), 2, 50)
    )
    plain = compose((onset = LogNormal(1.0, 0.4), death = Gamma(2.0, 1.0)))
    tree = uncertain(plain, :onset => law, (:death, :alpha) => LogNormal())
    @test listed(tree) == [
        "death.alpha ~ $(LogNormal())", "death.theta = 1.0",
        "(onset.mu, onset.sigma) ~ $law",
    ]
    x, record = [1.4, 0.6, 2.5], [[1.0, 2.0]]
    @test logdensity(to_logdensity(tree, record), x) ≈
        logpdf(law, x[1:2]) + logpdf(LogNormal(), 2.5) +
        logpdf(LogNormal(1.4, 0.6), 1.0) + logpdf(Gamma(2.5, 1.0), 2.0)
    # Another change goes to the tree, and the joint prior stays.
    again = uncertain(tree, (:death, :alpha) => 2.5)
    @test listed(again)[end] == "(onset.mu, onset.sigma) ~ $law"
    @test logdensity(to_logdensity(again, record), x[1:2]) ≈
        logdensity(to_logdensity(tree, record), x) - logpdf(LogNormal(), 2.5)
    @test reconstruct_rows(again, x[1:2]) ==
        compose((onset = LogNormal(1.4, 0.6), death = Gamma(2.5, 1.0)))

    model = uncertain((; onset = LogNormal(1.0, 0.4), n = 3.0), :onset => law)
    @test listed(model) == ["n = 3.0", "(onset.mu, onset.sigma) ~ $law"]

    # A shared delay and a pool are one each, and a law over all that a pool
    # estimates is its whole prior.
    draws = exp.(0.7 .+ 0.1 .* randn(Xoshiro(1), 1, 50))
    rate = to_parameter_distribution(shared_tree, draws)
    tied = uncertain(shared_tree, rate)
    @test logdensity(to_logdensity(tied, record), [2.5]) -
        logdensity(to_logdensity(shared_tree, record), [2.5]) ≈
        logpdf(rate, [2.5]) - logpdf(Trees.shape_prior, 2.5)
    centred = to_parameter_distribution(
        centred_tree, 0.2 .+ 0.1 .* rand(Xoshiro(1), 2, 50)
    )
    record = [[0.4, 0.7], [0.6, 0.5]]
    both = to_logdensity(uncertain(centred_tree, centred), record)
    @test logdensity(both, [0.3, 0.6]) ≈ logpdf(centred, [0.3, 0.6]) +
        logdensity(to_logdensity(centred_tree, record), [0.3, 0.6]) -
        sum(logpdf.(centred_pop, [0.3, 0.6]))
end

@testitem "uncertain: what is reported has the known values in it" setup = [
    Fits, Named,
] begin
    struct Turned end
    InferenceAdapters.parameter_rows(::Turned) = [
        row(:sum, [3.0, -1.0], Normal(), (-Inf, Inf)), row(:spread, 0.5),
    ]
    InferenceAdapters.estimated_rows(d::Turned) = [
        merge(r, (; prior = something(r.prior, Exponential())))
            for r in parameter_rows(d)
    ]
    InferenceAdapters.reconstruct_rows(::Turned, x::AbstractVector) = x
    InferenceAdapters.reported_parameters(::Turned, draws) = (;
        pair = [[s[1] + s[2], s[1] - s[2]] for s in draws.sum], draws.spread,
    )
    draws = [0.5 0.1 0.9 0.3]
    all_known = uncertain(Turned(), :sum => 2.0)
    @test to_parameters(all_known, draws) ==
        (; pair = fill([4.0, 0.0], 4), spread = vec(draws))
    one_known = uncertain(Turned(), (:sum, 2) => 1.0, :spread => 0.5)
    @test to_parameters(one_known, draws) ==
        (; pair = [[s + 1.0, s - 1.0] for s in vec(draws)])
end

@testitem "uncertain: known values have to be possible" setup = [
    Fits, Named,
] begin
    @test occursin(
        "`alpha` cannot be -1.0, as its range is 0", message() do
            uncertain(Gamma, :theta => Exponential(); alpha = -1.0)
        end
    )
    # Whole numbers are given where the law is built.
    trials = @uncertain Binomial(n = 10, p ~ Beta(1.0, 1.0))
    @test listed(trials) == ["n = 10", "p ~ $(Beta(1.0, 1.0))"]
    @test reconstruct_rows(trials, [0.4]) == Binomial(10, 0.4)
end

@testitem "uncertain: a type with its own names and constructor" setup = [
    Fits, Named,
] begin
    # The mean and standard deviation of a law of family `D`.
    struct ByMoments{D} <: ContinuousUnivariateDistribution
        values::Tuple{Float64, Float64}
    end
    Distributions.params(d::ByMoments) = d.values
    function Distributions.logpdf(d::ByMoments{Gamma}, x::Real)
        m, s = d.values
        return logpdf(Gamma((m / s)^2, s^2 / m), x)
    end
    InferenceAdapters.param_names(::ByMoments) = (:mean, :sd)
    InferenceAdapters.rebuild_leaf(::ByMoments{D}, values::Tuple) where {D} =
        ByMoments{D}(values)
    prior = LogNormal(1.0, 0.2)
    d = uncertain(ByMoments{Gamma}((3.0, 1.0)), :mean => prior)
    @test listed(d) == ["mean ~ $prior", "sd = 1.0"]
    @test uncertain(d; mean = 4.0) == ByMoments{Gamma}((4.0, 1.0))
    @test logdensity(to_logdensity(d, [2.5, 3.1]), [2.8]) ≈
        logpdf(prior, 2.8) + sum(
        logpdf.(Gamma(2.8^2, 1 / 2.8), [2.5, 3.1])
    )

    # One that has no way to be built again is left as it is until a fit.
    struct Gated <: ContinuousUnivariateDistribution
        rate::Float64
        open::Float64
    end
    Distributions.params(d::Gated) = (d.rate,)
    gated = Gated(2.0, 0.5)
    @test uncertain(gated, :rate => prior).template === gated

    # Fields in another order than `params` give no names.
    struct Swapped <: ContinuousUnivariateDistribution
        sigma::Float64
        mu::Float64
    end
    Distributions.params(d::Swapped) = (d.mu, d.sigma)
    @test occursin(
        "`params` of Swapped has another order than its fields",
        message(() -> uncertain(Swapped(1.0, 2.0), :sigma => prior))
    )
    InferenceAdapters.param_names(::Swapped) = (:mu, :sigma)
    @test listed(uncertain(Swapped(1.0, 2.0), :sigma => prior)) ==
        ["mu = 2.0", "sigma ~ $prior"]
end

@testitem "uncertain: priors in the order of a family" setup = [
    Fits, Named,
] begin
    prior, other = LogNormal(0.7, 0.2), Exponential(2.0)
    named = uncertain(Gamma, :alpha => prior; theta = 3.0)
    @test uncertain(Gamma, prior, 3.0) == named
    @test uncertain(Gamma, 3.0, :alpha => prior) == named
    @test uncertain(Gamma, prior, other) ==
        uncertain(Gamma, :alpha => prior, :theta => other)
    @test occursin(
        "one value too many", message() do
            uncertain(Gamma, prior, other, 1.0)
        end
    )
end

@testitem "uncertain: a path written with dots" setup = [Fits, Named] begin
    law, dotted = LogNormal(), Symbol("onset.alpha")
    said = "Write `(:onset, :alpha)` for a path"
    @test occursin(
        said, message(() -> uncertain((; onset = Gamma()), dotted => law))
    )
    @test occursin(said, message(() -> uncertain(risk, dotted => law)))
end

@testitem "uncertain: a level that is a Symbol" setup = [Fits, Named] begin
    struct Ages end
    InferenceAdapters.parameter_rows(::Ages) =
        [picked(:fixed, [0.1, 0.2], Normal(), (-Inf, Inf))]
    InferenceAdapters.reconstruct_rows(::Ages, x::AbstractVector) = x
    InferenceAdapters.value_paths(::Ages, row) =
        [(Level(:age, :old),), (Level(:age, :young),)]
    @test occursin(
        "there is no `age.old`. Write `Level(:age, :old)` for a level",
        message(() -> uncertain(Ages(), (:age, :old) => 0.5))
    )
    @test listed(uncertain(Ages(), Level(:age, :old) => 0.5)) ==
        ["age[:old] = 0.5", "age[:young] ~ $(Normal())    # default"]
    @test !occursin(
        "Level", message(() -> uncertain(Ages(), (:age, :new) => 0.5))
    )
end

@testitem "@uncertain: a line that builds a distribution" setup = [Fits, Named] begin
    using InferenceAdapters: Known

    # An object with places to fill reads the lines in its own way.
    struct Blank end
    InferenceAdapters.uncertain(::Blank, lines::Pair...) = lines
    law = LogNormal(0.7, 0.2)
    lines = @uncertain Blank() begin
        onset = Gamma(alpha ~ law, theta = 1.0)
        death ~ Gamma(2.0, 1.0)
        death.share ~ Beta(3, 7)
        icu.share = 0.3
    end
    @test lines == (
        (:onset,) => Known(uncertain(Gamma, :alpha => law; theta = 1.0)),
        (:death,) => Gamma(2.0, 1.0),
        (:death, :share) => Beta(3, 7), (:icu, :share) => 0.3,
    )

    # What it has no value for yet is listed, and a fit refuses it by name.
    InferenceAdapters.named_rows(::Blank) = [
        (; name = :onset, value = missing, prior = missing, support = nothing),
        (;
            name = Symbol("death.share"), value = missing, prior = missing,
            support = (0.0, 1.0),
        ),
        row(Symbol("icu.share"), 0.3, 0.3, (0.0, 1.0)),
    ]
    all_lines = [
        "onset    # not given", "death.share    # not given", "icu.share = 0.3",
    ]
    @test listed(Blank()) == all_lines
    @test listed((; path = Blank(), seed = 1.0)) ==
        ["path." .* all_lines; "seed = 1.0"]
    for model in (Blank(), (; path = Blank(), seed = 1.0))
        @test occursin(
            "Blank has no value yet for `onset` and `death.share`",
            message(() -> to_logdensity(model, [1.0]; loglik = (m, y) -> 0.0))
        )
    end
end

@testitem "@uncertain: a known value is a number" setup = [Fits, Named] begin
    delay = Gamma(2.0, 1.0)
    @test occursin(
        "Write `alpha ~ $(LogNormal())` for a prior", message() do
            @uncertain delay begin
                alpha = LogNormal()
            end
        end
    )
    @test occursin(
        "Write `@set model.delay = Exponential(1.0)`", message() do
            @uncertain (; delay, seed = 1.0) begin
                delay = Exponential(1.0)
            end
        end
    )
    several = :(
        @uncertain delay begin
            (alpha, theta) = MvNormal(ones(2), 1.0)
        end
    )
    @test_throws "(alpha, theta) = ...` sets several values" macroexpand(
        @__MODULE__, several
    )
    group = @uncertain (; delay, seed = 1.0) begin
        delay = (; alpha = 3.0)
        seed = 2
    end
    @test group == (; delay = Gamma(3.0, 1.0), seed = 2.0)
end

@testitem "uncertain: a prior without a mean" setup = [Fits, Named] begin
    using ModifiedDistributions: affine

    for (prior, start) in (
            Cauchy(3.0, 1.0) => 3.0, Levy(0.0, 1.0) => median(Levy(0.0, 1.0)),
            truncated(Cauchy(0.0, 1.0); lower = 0.0) => 1.0,
        )
        @test uncertain(
            LogNormal, :mu => prior; sigma = 1.0
        ).template.μ ≈ start
        d = uncertain(affine, Gamma(2.0, 1.0), :scale => prior)
        @test mean(d.template) ≈ 2 * start
    end
end

@testitem "uncertain: a function that changes the value" setup = [Fits, Named] begin
    using ModifiedDistributions: affine, modify, piecewise_effect, thin

    prior, delay = Normal(1.0, 0.5), Gamma(2.0, 1.0)
    shifted(; mu, by = 2.0) = LogNormal(mu + by, 0.5)
    tied(; mu) = LogNormal(mu, abs(mu) / 2)
    squared(; mu) = LogNormal(mu^2, 0.5)
    cut(; mu) = truncated(LogNormal(mu, 0.5); upper = 5.0 + mu)
    capped(; mu) = LogNormal(max(mu, 0.0), 0.5)
    # Each is a model that calls it, and not a distribution of the same name.
    for f in (shifted, tied, squared, cut, capped)
        model = uncertain(f, :mu => prior)
        for mu in (-0.2, 0.7, 1.9)
            @test reconstruct_rows(model, [mu]) == f(; mu)
        end
        @test occursin(
            "does not give a distribution whose `mu` is the value",
            message(() -> uncertain((_; mu) -> f(; mu), delay, :mu => prior))
        )
    end
    same(; mu, sigma) = LogNormal(mu, sigma)
    @test uncertain(same, :mu => prior; sigma = 0.5) ==
        uncertain(LogNormal, :mu => prior; sigma = 0.5)
    @test uncertain(same, :mu => prior, :sigma => Exponential()) ==
        uncertain(LogNormal, :mu => prior, :sigma => Exponential())
    # Modifiers, also of an uncertain delay, and one that holds arrays.
    law = LogNormal(0.0, 0.3)
    inner = uncertain(delay, :alpha => law)
    @test listed(uncertain(affine, inner, :scale => law; shift = 1.0)) ==
        ["alpha ~ $law", "theta = 1.0", "scale ~ $law", "shift = 1.0"]
    effect = piecewise_effect(; breaks = [1.0], multipliers = [1.0, 2.0])
    stepped = modify(delay, effect)
    @test listed(uncertain(thin, stepped, :thin => Beta(2, 2)))[end] ==
        "thin ~ $(Beta(2, 2))"
end

@testitem "uncertain: another prior in place of a joint one" setup = [
    Fits, Named,
] begin
    law = MvNormal([1.0, 1.0], [0.1 0.0; 0.0 0.1])
    joint = uncertain(LogNormal(1.0, 1.0), [:mu, :sigma] => law)
    @test uncertain(joint; mu = 1.5, sigma = 2.0) == LogNormal(1.5, 2.0)
    @test listed(uncertain(joint, :mu => Normal(); sigma = 2.0)) ==
        ["mu ~ $(Normal())", "sigma = 2.0"]
    other = MvNormal([0.0, 1.0], [1.0 0.2; 0.2 0.5])
    again = uncertain(joint, [:sigma, :mu] => other)
    @test listed(again) == ["(sigma, mu) ~ $other"]
    @test logdensity(to_logdensity(again, [2.0]), [0.4, 0.7]) ≈
        logpdf(other, [0.7, 0.4]) + logpdf(LogNormal(0.4, 0.7), 2.0)
    for change in (
            () -> uncertain(joint; mu = 1.0),
            () -> uncertain(joint, [:mu] => MvNormal([1.0], [1.0;;])),
        )
        @test occursin("Set all of them", message(change))
    end

    @test repr(priors(joint)) == "priors of 2 value(s)"
    @test repr(joint) == "uncertain($(LogNormal(1.0, 1.0)), " *
        "[:mu, :sigma] => $law)"

    # A law that knows its names is matched to them.
    struct Named2 <: Distributions.ContinuousMultivariateDistribution end
    Base.length(::Named2) = 2
    Distributions.mean(::Named2) = [1.0, 2.0]
    Distributions._logpdf(::Named2, x::AbstractVector) = -x[1]^2 - 3x[2]
    InferenceAdapters.parameter_names(::Named2) = [:mu, :sigma]
    for names in ([:mu, :sigma], [:sigma, :mu])
        u = uncertain(LogNormal(1.0, 1.0), names => Named2())
        @test first(listed(u)) == "(mu, sigma) ~ $(Named2())"
        @test logdensity(to_logdensity(u, [2.0]), [0.4, 0.7]) ≈
            -0.4^2 - 3 * 0.7 + logpdf(LogNormal(0.4, 0.7), 2.0)
    end
    # Other names say which is which by their order.
    u = uncertain(Gamma(1.0, 1.0), [:theta, :alpha] => Named2())
    @test logdensity(to_logdensity(u, [2.0]), [0.4, 0.7]) ≈
        -0.7^2 - 3 * 0.4 + logpdf(Gamma(0.4, 0.7), 2.0)

    # A function takes a joint prior for its arguments too.
    build(; mu, sigma) = LogNormal(mu, sigma)
    @test listed(uncertain(build, [:mu, :sigma] => law)) == listed(joint)
    @test listed(@uncertain build((mu, sigma) ~ law)) == listed(joint)
end

@testitem "uncertain: a plain number" setup = [Fits, Named] begin
    using Random: Xoshiro

    law = LogNormal(1.0, 0.2)
    seeds = uncertain(10, law)
    @test seeds.template === 10.0
    @test repr(seeds) == "uncertain(10.0, $law)"
    # A draw of it is a draw of its prior.
    @test rand(Xoshiro(1), seeds) == rand(Xoshiro(1), law)
    @test occursin("finite value; got NaN", message(() -> uncertain(NaN, law)))
end

@testitem "one draw of every prior" setup = [Fits, Named] begin
    using InferenceAdapters: draw_priors
    using Random: Xoshiro
    using Statistics: cor

    law = Normal(1.0, 0.5)
    delay = uncertain(LogNormal, :mu => law; sigma = 0.4)
    drawn = draw_priors(Xoshiro(1), delay)
    @test drawn == LogNormal(rand(Xoshiro(1), law), 0.4)
    @test draw_priors(delay) isa LogNormal

    # A joint prior keeps its values together, beside one with its own.
    joint = MvNormal([0.0, 1.0], [1.0 0.9; 0.9 1.0])
    both = uncertain(Normal(), [:mu, :sigma] => joint)
    model = uncertain((; a = 1.0, d = both, known = 2.0), :a => law)
    draws = [draw_priors(Xoshiro(i), model) for i in 1:500]
    @test cor([d.d.μ for d in draws], [d.d.σ for d in draws]) ≈ 0.9 atol = 0.05
    @test all(d -> d.known == 2.0, draws)
    @test mean(d.a for d in draws) ≈ 1.0 atol = 0.1

    # The scaled effects of a group have standard normal draws of their own.
    @test draw_priors(Xoshiro(1), risk).z == draw_priors(Xoshiro(1), risk).z
    @test draw_priors(Xoshiro(1), risk).z != draw_priors(Xoshiro(2), risk).z
    # Two of the values of an array can share a prior, beside one of its own.
    pair = MvNormal([10.0, 20.0], 0.01)
    some = uncertain(risk, old => Normal(-5.0, 0.01), [male, :week] => pair)
    fixed = draw_priors(Xoshiro(1), some).fixed
    @test fixed[[2, 3, 5]] ≈ [-5.0, 10.0, 20.0] atol = 0.1
    # A value that the model scores with others has nothing to draw from.
    struct Centred end
    InferenceAdapters.parameter_rows(::Centred) =
        [row(:member, 0.3, nothing, (-Inf, Inf))]
    InferenceAdapters.estimated_rows(c::Centred) = parameter_rows(c)
    InferenceAdapters.reconstruct_rows(::Centred, x::AbstractVector) = only(x)
    said = message(() -> draw_priors(Centred()))
    @test occursin("`member` has no prior of its own", said)
end

@testitem "a table of rows in a model is data" setup = [Fits, Named] begin
    law = Normal(1.0, 0.5)
    rows = [(; day = 1, count = 3.0), (; day = 2, count = 4.0)]
    # Even with the columns that a parameter has.
    alike = [(; name = :a, value = 1.0, prior = law, support = (-Inf, Inf))]
    for table in (rows, alike)
        model = uncertain((; mu = 0.0, table), :mu => law)
        @test listed(model) == ["mu ~ $law"]
        prob = to_logdensity(model, 2.0; loglik = (m, y) -> m.mu * y)
        @test logdensity(prob, [0.3]) ≈ logpdf(law, 0.3) + 0.6
        @test reconstruct_rows(model, [0.3]) == (; mu = 0.3, table)
    end
end

@testitem "a keyword is a known value" setup = [Fits, Named] begin
    law = LogNormal(0.7, 0.2)
    @test occursin(
        "For a prior write `:alpha => $law`",
        message(() -> uncertain(Gamma; alpha = law, theta = 1.0))
    )
    parts = (; delay = Gamma(2.0, 1.0), seed = 1.0)
    @test occursin(
        "`delay.alpha = $law` gives a known value", message() do
            uncertain(parts; delay = (; alpha = law))
        end
    )
    @test occursin(
        "write `(:delay, :alpha) => $law`", message() do
            uncertain(parts; delay = (; alpha = law))
        end
    )
    @test uncertain(parts; delay = (; alpha = 3.0), seed = 2) ==
        (; delay = Gamma(3.0, 1.0), seed = 2.0)
end

@testitem "a type says itself which priors are defaults" begin
    using Distributions
    using InferenceAdapters: priors, uncertain

    struct Chosen end
    row(name; own...) =
        (; name, value = 0.0, prior = Normal(), support = (-Inf, Inf), own...)
    InferenceAdapters.parameter_rows(::Chosen) =
        [row(:a), row(Symbol("b.c"); default = true)]
    @test sprint(show, MIME("text/plain"), priors(Chosen())) ==
        "a ~ $(Normal())\nb.c ~ $(Normal())    # default"
    @test_throws "write `(:b, :c)` for `b.c`" uncertain(
        Chosen(), "b.c" => Normal()
    )
end

@testitem "a path in place of a joint prior is explained" begin
    using Distributions
    using InferenceAdapters: uncertain

    law = MvNormal([1.0, 0.5], 0.1)
    @test_throws "one prior of several values write `[:mu, :sigma]`" uncertain(
        LogNormal, (:mu, :sigma) => law
    )
end

@testitem "a prior that the user gives for a part of the model" begin
    using Distributions
    using InferenceAdapters: logdensity, model_priors, priors, to_logdensity,
        uncertain

    # `effects` has a prior of its own, which `law` takes the place of.
    struct Effects{L}
        law::L
    end
    function InferenceAdapters.parameter_rows(d::Effects)
        effects = (;
            name = :effects, value = zeros(2),
            prior = something(d.law, Normal()), support = (-Inf, Inf),
        )
        chosen = d.law === nothing ? (;) : (; default = false)
        spread = (;
            name = :spread, value = 1.0, prior = Exponential(),
            support = (0.0, Inf),
        )
        return [spread, (; effects..., chosen...)]
    end
    InferenceAdapters.reconstruct_rows(::Effects, x::AbstractVector) =
        (; spread = x[1], effects = x[2:3])
    InferenceAdapters.model_priors(::Effects) = [:effects]
    score(d, y) = logpdf(Normal(sum(d.effects), d.spread), y)
    listed(d) = sprint(show, MIME("text/plain"), priors(d))
    spread = "spread ~ $(Exponential())"
    law, other = Normal(0.0, 2.0), Normal(0.0, 3.0)

    # That of the model is not a choice, and is neither listed nor changed.
    @test listed(Effects(nothing)) == spread
    @test_throws "part of the model and not a choice" uncertain(
        Effects(nothing), :effects => other
    )
    # One that the user gave is listed as theirs, and they can change it.
    mine = Effects(law)
    @test listed(mine) == "$spread\neffects ~ $law    # 2 values"
    changed = uncertain(mine, :effects => other)
    @test listed(changed) == "$spread\neffects ~ $other    # 2 values"
    x = [0.5, 0.1, 0.2]
    @test logdensity(to_logdensity(changed, 1.0; loglik = score), x) ≈
        logpdf(Exponential(), 0.5) + sum(logpdf.(other, x[2:3])) +
        logpdf(Normal(0.3, 0.5), 1.0)
    # A fit still needs a prior for it, whoever chose that.
    for d in (Effects(nothing), mine, changed)
        @test model_priors(d) == [:effects]
        @test_throws ["part of the model", "effects"] to_logdensity(
            d, 1.0; loglik = score, priors = false
        )
    end
    held = uncertain(mine; effects = 0.0)
    @test isempty(model_priors(held))
    free = to_logdensity(held, 1.0; loglik = score, priors = false)
    @test logdensity(free, [0.5]) ≈ logpdf(Normal(0.0, 0.5), 1.0)
end

@testitem "a matrix whose columns are probabilities" begin
    using Distributions
    using InferenceAdapters: logdensity, priors, to_logdensity, uncertain

    struct Windows{T <: Real}
        chances::Matrix{T}
    end
    row(w) = (;
        name = :chances, value = w.chances, prior = nothing,
        support = (0.0, 1.0), together = true,
    )
    InferenceAdapters.parameter_rows(w::Windows) = [row(w)]
    InferenceAdapters.estimated_rows(w::Windows) = [row(w)]
    InferenceAdapters.named_rows(w::Windows) =
        [(; row(w)..., prior = w.chances)]
    InferenceAdapters.model_priors(::Windows) = Symbol[]
    InferenceAdapters.reconstruct_rows(::Windows, x::AbstractVector) =
        Windows(reshape(x[1:6], 3, 2))
    windows = Windows(fill(1 / 3, 3, 2))

    # One law over all six would have each column add up to a half or so.
    such = "such as `product_distribution(fill(Dirichlet(ones(3)), 2))`"
    for law in (Dirichlet(ones(6)), MvNormal(zeros(6), 1.0), Dirichlet(ones(3)))
        @test_throws such uncertain(windows, :chances => law)
    end
    @test_throws ["has no default", such] uncertain(windows)

    law = product_distribution(fill(Dirichlet(ones(3)), 2))
    given = uncertain(windows, :chances => law)
    text = sprint(show, MIME("text/plain"), priors(given))
    @test text ==
        "chances ~ product_distribution(fill($(Dirichlet(ones(3))), 2))"
    printed = Meta.parse(last(split(text, " ~ ")))
    @test Core.eval(@__MODULE__, printed) == law
    score(w, y) = logpdf(Normal(w.chances[1, 2], 1.0), y)
    problem = to_logdensity(given, 0.4; loglik = score)
    x = [0.2 0.5; 0.3 0.1; 0.5 0.4]
    @test logdensity(problem, vec(x)) ≈
        logpdf(law, x) + logpdf(Normal(0.5, 1.0), 0.4)
    @test logdensity(problem, fill(1 / 6, 6)) == -Inf
end

@testitem "a name with a bracket in it and an element of an array" begin
    using Distributions
    using InferenceAdapters: priors, uncertain

    row(name, value) =
        (; name, value, prior = Normal(), support = (-Inf, Inf))
    struct Apart end
    InferenceAdapters.parameter_rows(::Apart) =
        [row(Symbol("b[$i]"), 0.0) for i in 1:2]
    struct Whole end
    InferenceAdapters.parameter_rows(::Whole) = [row(:b, zeros(2))]
    law = Normal(0.0, 2.0)

    # Each is told the way that it takes.
    name = Symbol("b[1]")
    for written in ((:b, 1), "b[1]")
        @test_throws "write `Symbol(\"b[1]\")` for `b[1]`" uncertain(
            Apart(), written => law
        )
    end
    for written in (name, "b[1]")
        @test_throws "write `(:b, 1)` for `b[1]`" uncertain(
            Whole(), written => law
        )
    end
    @test_throws "For a prior write `Symbol(\"b[1]\") => $law`" uncertain(
        Apart(); NamedTuple{(name,)}((law,))...
    )
    listed(obj) = split(sprint(show, MIME("text/plain"), priors(obj)), "\n")
    want = ["b[1] ~ $law", "b[2] ~ $(Normal())"]
    @test listed(uncertain(Apart(), name => law)) == want
    @test listed(uncertain(Whole(), (:b, 1) => law)) == want
    @test only(listed(uncertain(Whole(), :b => law))) ==
        "b ~ $law    # 2 values"
end
