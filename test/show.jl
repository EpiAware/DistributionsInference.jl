# A template with priors and a log density print as the call that builds them.

@testitem "a template and a problem print as calls" setup = [Fits] begin
    using ComposedDistributions: sequential, uncertain

    law = Gamma(2.0, 1.0)
    prior = LogNormal(0.0, 1.0)
    held = with_priors(law; alpha = prior, theta = nothing)
    tree = uncertain(sequential(:a => law, :b => law))
    named = with_priors(tree, Symbol("a.alpha") => prior)
    ignore(obj, data) = 0.0
    held_text = "with_priors(Gamma(2.0, 1.0); " *
        "alpha = LogNormal(0.0, 1.0), theta = nothing)"
    for (obj, text) in (
            with_priors(law) => "with_priors(Gamma(2.0, 1.0))",
            held => held_text,
            named =>
                "with_priors($tree, Symbol(\"a.alpha\") => $prior)",
            to_logdensity(law, [1.0]) =>
                "to_logdensity(Gamma(2.0, 1.0), [1 record])",
            to_logdensity(held, data; unconstrained = true) =>
                "to_logdensity($held_text, [8 records]; unconstrained = true)",
            to_logdensity(law, [1.0]; unconstrained = true, priors = false) =>
                "to_logdensity(Gamma(2.0, 1.0), [1 record]; " *
                "unconstrained = true, priors = false)",
            to_logdensity(law, nothing; loglik = ignore) =>
                "to_logdensity(Gamma(2.0, 1.0), nothing; loglik = ignore)",
            to_logdensity(law, (day = 1:3, n = [4, 2, 1]); loglik = ignore) =>
                "to_logdensity(Gamma(2.0, 1.0), [3 rows]; loglik = ignore)",
        )
        @test sprint(show, obj) == text
    end
end

@testitem "a mistaken argument is named in the error" setup = [Fits] begin
    law = Gamma(2.0, 1.0)
    for prior in (1.0, LogNormal)
        @test_throws ["prior of :alpha", "got $prior"] with_priors(
            law; alpha = prior
        )
        rows = [row(:alpha, 2.0, prior)]
        @test_throws "prior of :alpha" to_logdensity(rows, data)
    end
    prior = LogNormal(0.0, 1.0)
    for given in ("alpha" => prior, (; alpha = prior), prior)
        @test_throws "Symbol(\"onset.alpha\") => prior" with_priors(law, given)
    end
    @test_throws "not its type: `Gamma`" to_logdensity(Gamma, data)
    @test_throws "`Gamma` estimates nothing" to_logdensity(
        with_priors(law; alpha = nothing, theta = nothing), data
    )
    @test_throws "`from_inference(prob, x)`" from_inference(law, [2.0, 1.0])
end

@testitem "a problem lists its parameters at the prompt" setup = [Fits] begin
    text(prob; context = ()) =
        split(sprint(show, MIME"text/plain"(), prob; context), "\n")
    chosen = with_priors(Gamma(2.0, 1.0); alpha = LogNormal())
    default = "truncated(Normal(1.0, 1.0), 0.0, nothing)"
    for unconstrained in (false, true)
        prob = to_logdensity(chosen, data; unconstrained)
        @test text(prob) == [
            repr(prob), "  alpha ~ LogNormal(0.0, 1.0)",
            "  theta ~ $default  (default)",
        ]
    end
    prob = to_logdensity(chosen, data; priors = false)
    @test text(prob)[2:3] ==
        ["  alpha in (0.0, Inf)", "  theta in (0.0, Inf)"]
    @test last(text(to_logdensity(NoPriorLeaf(2.0, 1.0), data))) ==
        "  shape in (0.0, Inf), with no prior of its own"

    line = (-Inf, Inf)
    many = [row(Symbol(:p, i), 1.0, Normal(), line) for i in 1:40]
    arrays = [
        row(:z, zeros(2, 3), Normal(), line),
        row(:d, ones(9), product_distribution(Normal.(1:9)), line),
    ]
    problem(rows) = to_logdensity(rows, nothing; loglik = no_data)
    small = (:limit => true, :displaysize => (24, 60))
    context = IOContext(stdout, small...)
    listed = text(problem(many); context)
    @test length(listed) == 19
    @test last(listed) == "  ⋮ (23 more)"
    @test length(text(problem(many))) == 41
    listed = text(problem(arrays); context)
    @test listed[2] == "  z (2×3) ~ Normal(0.0, 1.0)"
    @test endswith(listed[3], "…") && textwidth(listed[3]) == 60
end
