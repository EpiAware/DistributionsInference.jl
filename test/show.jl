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
        @test sprint(show, MIME"text/plain"(), obj) == text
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
