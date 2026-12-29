# The fit protocol of a modifier from ModifiedDistributions: the rows of the law
# it wraps, then a row for each parameter of the layer. Rebuilding keeps every
# layer.

@testsnippet Modifiers begin
    using ModifiedDistributions: ModifiedDistributions as MD, affine,
        conditioned_on, cumulative, gate, modify, piecewise_effect,
        series_transform, thin, weight
end

@testitem "a modifier has the rows of its law and of its layer" setup = [
    Fits, Modifiers,
] begin
    shift(d) = affine(d; scale = 2.0, shift = 1.0)
    steps(multipliers...) = piecewise_effect(;
        breaks = [1.0, 3.0], multipliers = collect(multipliers)
    )
    constant(t) = 0.2
    gamma, gamma_new = Gamma(2.0, 1.0), Gamma(3.0, 1.5)
    weibull, weibull_new = Weibull(1.5, 2.0), Weibull(1.8, 2.2)

    # Each layer takes a law and the parameters it estimates, given at the start
    # and after the rebuild. Then come the names and values of all its rows, of
    # which the estimated ones are first.
    for (layer, laws, start, new, names, values) in (
            (
                shift, (gamma, gamma_new), [], [], [:scale, :shift], [2.0, 1.0],
            ),
            (d -> weight(d, 5.0), (gamma, gamma_new), [], [], [], []),
            (
                d -> thin(d, 0.3), (gamma, gamma_new), [], [],
                [:thin], [0.3],
            ),
            (
                d -> thin(shift(d), 0.4), (gamma, gamma_new), [], [],
                [:thin, :scale, :shift], [0.4, 2.0, 1.0],
            ),
            # The outer factor comes first.
            (
                d -> thin(thin(d, 0.3), 0.5), (gamma, gamma_new), [], [],
                [:thin_1, :thin_2], [0.5, 0.3],
            ),
            (
                d -> thin(d, [1.0, 3.0], [0.2, 0.5, 0.9]), (gamma, gamma_new),
                [], [],
                [
                    :thin_breaks_1, :thin_breaks_2,
                    :thin_prob_1, :thin_prob_2, :thin_prob_3,
                ],
                [1.0, 3.0, 0.2, 0.5, 0.9],
            ),
            (
                d -> MD.Tilted(d, 0.2), (gamma, gamma_new), [], [],
                [:rate], [0.2],
            ),
            (
                d -> gate(d, 1.0, 3.0), (weibull, weibull_new), [], [],
                [:breaks_1, :breaks_2], [1.0, 3.0],
            ),
            (d -> modify(d, constant), (weibull, weibull_new), [], [], [], []),
            (modify, (weibull, weibull_new), [0.3], [0.6], [:effect], [0.3]),
            (
                (d, m...) -> modify(d, steps(m...)), (weibull, weibull_new),
                [1.0, 2.0, 0.5], [1.1, 2.5, 0.4],
                [
                    :multiplier_1, :multiplier_2, :multiplier_3,
                    :breaks_1, :breaks_2,
                ],
                [1.0, 2.0, 0.5, 1.0, 3.0],
            ),
            # A multiplier of zero is a start value like any other.
            (
                (d, m...) -> modify(d, steps(m...)), (weibull, weibull_new),
                [0.0, 2.0, 0.0], [1.1, 0.0, 0.4],
                [
                    :multiplier_1, :multiplier_2, :multiplier_3,
                    :breaks_1, :breaks_2,
                ],
                [0.0, 2.0, 0.0, 1.0, 3.0],
            ),
            (
                (d, e...) -> modify(d, collect(e)),
                (Poisson(3.0), Poisson(3.5)),
                [0.1, 0.2, 0.3], [0.5, 0.6, 0.7],
                [:effect_1, :effect_2, :effect_3], [0.1, 0.2, 0.3],
            ),
        )
        law, law_new = laws
        d = layer(law, start...)
        rows, law_rows = parameter_rows(d), parameter_rows(law)
        @test names_of(rows) == [names_of(law_rows); names]
        @test values_of(rows) == [values_of(law_rows); values]
        @test names_of(estimated_rows(d)) ==
            [names_of(law_rows); names[eachindex(start)]]
        x = [params(law_new)...; new]
        @test _flat_length(d) == length(x)
        rebuilt = reconstruct_rows(d, x)
        expected = layer(law_new, new...)
        @test typeof(rebuilt) == typeof(expected)
        # One time in each segment of the schedules.
        times = [1.0, 2.0, 4.0]
        @test logpdf.(rebuilt, times) == logpdf.(expected, times)
        @test cdf.(rebuilt, times) == cdf.(expected, times)
        @test_throws DimensionMismatch reconstruct_rows(d, x[2:end])
    end
end

@testitem "a stepped hazard has the names a tree gives it" setup = [
    Fits, Modifiers, Trees,
] begin
    delay = Gamma(2.0, 1.0)
    stepped(m) = modify(
        delay, piecewise_effect(; breaks = [1.0, 3.0], multipliers = m)
    )
    laws = (
        gate(delay, 1.0, 3.0), stepped([1.0, 2.0, 0.5]),
        stepped([0.0, 2.0, 0.5]), stepped([1.0, 0.0, 0.5]),
        stepped([1.0, 2.0, 0.0]),
    )
    for d in laws
        table = composed_to_table(compose((leaf = d,)))
        is_param = table.role .== :param
        in_tree = Dict(zip(table.param[is_param], table.value[is_param]))
        rows = parameter_rows(d)
        @test in_tree == Dict(zip(names_of(rows), values_of(rows)))
    end
end

@testitem "a multiplier that starts at zero is fitted" setup = [
    Fits, Modifiers,
] begin
    using InferenceAdapters: uncertain
    using Bijectors, ForwardDiff

    stepped(m) = modify(
        Exponential(1.0),
        piecewise_effect(; breaks = [1.0, 2.0], multipliers = m)
    )
    days, truth = [0.5, 1.0, 1.5, 2.0, 2.5, 4.0], [0.5, 0.8, 0.3]
    observed = logccdf.(stepped(truth), days)
    # The log survival is linear in the multipliers, so one Newton step finds
    # them. The weight leaves the default priors with no say.
    fit(d, data) = -1.0e8 * sum(abs2, logccdf.(d, days) .- data)
    for start in ([0.0, 0.8, 0.3], [0.5, 0.0, 0.3], [0.5, 0.8, 0.0], zeros(3))
        prob = to_logdensity(
            uncertain(stepped(start)), observed; loglik = fit
        )
        score(m) = logdensity(prob, [1.0; m])
        step = ForwardDiff.hessian(score, start) \
            ForwardDiff.gradient(score, start)
        @test start - step ≈ truth atol = 1.0e-6
        @test_throws "multiplier_" to_unconstrained(prob)
    end
end

@testitem "two thin layers have the names a tree gives them" setup = [
    Fits, Modifiers, Trees,
] begin
    d = thin(thin(Gamma(2.0, 1.0), 0.3), 0.5)
    table = composed_to_table(compose((leaf = d,)))
    is_param = table.role .== :param
    @test table.param[is_param] == names_of(parameter_rows(d))
    @test table.value[is_param] == values_of(parameter_rows(d))
    # A thinning factor is a probability.
    @test all(r -> r.support == (0.0, 1.0), parameter_rows(d)[3:4])
end

@testitem "a layer with no parameters survives the rebuild" setup = [
    Fits, Modifiers,
] begin
    x = [3.0, 1.5]
    base, rebuilt = Gamma(2.0, 1.0), Gamma(3.0, 1.5)
    double(series) = 2 .* series
    above_one = t -> t > 1.0
    prob = b -> ccdf(b, 1.0)
    for wrap in (
            cumulative, d -> series_transform(d, double),
            d -> conditioned_on(d, above_one; prob = prob, max_tries = 50),
        )
        @test reconstruct_rows(wrap(base), x) == wrap(rebuilt)
    end
    # The number was the probability of the event under the old parameters.
    @test_throws "give it as a function of the base law" reconstruct_rows(
        conditioned_on(base, above_one; prob = 0.7), x
    )
end

@testitem "a layer that cannot be rebuilt is refused" setup = [
    Fits, Modifiers,
] begin
    d = modify(modify(Weibull(1.5, 2.0), 0.3), 0.1)
    @test_throws ["ArgumentError", "one `Modified` layer"] parameter_rows(d)
    d = thin(thin(Gamma(2.0, 1.0), [1.0], [0.2, 0.5]), [2.0], [0.3, 0.6])
    @test_throws ArgumentError parameter_rows(d)

    struct UnknownLayer{D} <:
        MD.AbstractModifiedDistribution{Univariate, Continuous}
        dist::D
    end
    MD.get_dist(d::UnknownLayer) = d.dist
    @test_throws "cannot rebuild a UnknownLayer" reconstruct_rows(
        UnknownLayer(Gamma(2.0, 1.0)), [3.0, 1.5]
    )
end

@testitem "a modified law is fitted" setup = [
    Fits, Modifiers, OptimFit,
] begin
    using InferenceAdapters: uncertain
    using Random

    shift(d) = affine(d; scale = 1.5, shift = 0.5)
    data = rand(Xoshiro(1), shift(Gamma(3.0, 1.2)), 800)
    fitted = optim_fit(shift(uncertain(Gamma(2.0, 1.0))), data)
    @test MD.get_scale(fitted) == 1.5
    @test collect(params(MD.get_dist(fitted))) ≈ [3.0, 1.2] atol = 0.6

    # The effect trades off with the law, so only the fit itself is checked.
    data = rand(Xoshiro(4), modify(Weibull(1.6, 2.0), 0.7), 400)
    start = modify(Weibull(1.2, 1.5), 0.0)
    fitted = optim_fit(uncertain(start), data; method = NelderMead())
    @test MD.get_dist(fitted) isa Weibull
    @test loglikelihood(fitted, data) > loglikelihood(start, data)
end

@testitem "records of a modified law are scored in one call" setup = [
    Fits, Modifiers,
] begin
    using InferenceAdapters: uncertain
    # A function effect has no closed form, so its integral is shared.
    law = Gamma(2.0, 1.5)
    integrated = modify(law, t -> -0.1 * exp(-t); link = identity)
    each(d, data) = sum(x -> logpdf(d, x), data)
    data = [0.5, 4.0, 1.5, 1.5, 2.2]
    for (d, shared) in (
            (integrated, true),
            (weight(affine(integrated; scale = 2.0), 2.0), true),
            (affine(law; scale = 2.0), false), (thin(law, 0.4), false),
            (modify(law, 0.3), false),
            (modify(law, -0.1; link = identity), true),
        )
        @test InferenceAdapters._one_pass(d) == shared
        x = [row.value for row in estimated_rows(d)] .* 0.9
        priors = (row.name => row.prior for row in estimated_rows(d))
        free = uncertain(d, priors...)
        @test logdensity(to_logdensity(free, data), x) ≈
            logdensity(to_logdensity(free, data; loglik = each), x)
    end
end

@testitem "ModifiedDistributions: a scale, shift or rate with a prior" setup = [
    Fits,
] begin
    using InferenceAdapters: param_names, param_supports, priors, uncertain
    using ConvolvedDistributions: convolved
    using ModifiedDistributions: affine, thin, tilt

    listed(obj) = split(sprint(show, MIME("text/plain"), priors(obj)), "\n")
    delay, data = affine(Gamma(2.0, 1.0); scale = 2.0, shift = 1.0), [3.0, 4.5]
    prior, scale = Exponential(2.0), LogNormal(0.7, 0.2)
    x = [1.5, 2.2]
    prior_part = logpdf(prior, x[1]) + logpdf(scale, x[2])
    fitted = affine(Gamma(x[1], 1.0); scale = x[2], shift = 1.0)

    @test listed(delay) ==
        ["alpha = 2.0", "theta = 1.0", "scale = 2.0", "shift = 1.0"]
    @test param_names(delay) == (:alpha, :theta)
    @test param_supports(delay) == ((0.0, Inf), (0.0, Inf))
    @test all(contains('~'), listed(uncertain(delay)))
    @test listed(affine(uncertain(Gamma(2.0, 1.0)); scale = 2.0))[3:4] ==
        ["scale = 2.0", "shift = 0.0"]
    @test uncertain(delay; scale = 3.0) ==
        affine(Gamma(2.0, 1.0); scale = 3.0, shift = 1.0)

    d = uncertain(delay, :alpha => prior, :scale => scale)
    @test logdensity(to_logdensity(d, data), x) ≈
        prior_part + sum(logpdf.(fitted, data))
    # Inside a wrapper, given before or after it.
    cut = truncated(d; upper = 20.0)
    after = uncertain(
        truncated(delay; upper = 20.0), :alpha => prior, :scale => scale
    )
    for u in (cut, after)
        @test logdensity(to_logdensity(u, data), x) ≈ prior_part +
            sum(logpdf.(truncated(fitted; upper = 20.0), data))
    end
    # As a part of something else.
    total = convolved(d, Exponential(1.5))
    @test listed(total)[3] == "c1.scale ~ $scale"
    @test logdensity(to_logdensity(total, data), x) ≈ prior_part +
        sum(logpdf.(convolved(fitted, Exponential(1.5)), data))
    # With a joint prior, which a distribution cannot say itself.
    joint = MvNormal([1.0, 1.0], [1.0 0.2; 0.2 1.0])
    u = uncertain(delay, [:scale, :alpha] => joint)
    @test logdensity(to_logdensity(u, data), x) ≈
        logpdf(joint, reverse(x)) + sum(logpdf.(fitted, data))

    # Around a delay with a prior of its own, it is one distribution with both.
    inner = uncertain(Gamma(2.0, 1.0), :alpha => prior)
    around(d) = affine(d; scale = 2.0, shift = 1.0)
    @test uncertain(around(inner), :scale => scale) ==
        uncertain(around(Gamma(2.0, 1.0)), :alpha => prior, :scale => scale)
    @test listed(uncertain(thin(inner, 0.5); theta = 3.0)) ==
        ["alpha ~ $prior", "theta = 3.0", "thin = 0.5"]
    # Several layers are numbered from the outermost, as in a tree.
    twice = affine(affine(thin(Gamma(2.0, 1.0), 0.5); scale = 2.0); shift = 1.0)
    @test listed(twice)[3:7] == [
        "scale_1 = 1.0", "shift_1 = 1.0", "scale_2 = 2.0", "shift_2 = 0.0",
        "thin = 0.5",
    ]
    base = truncated(LogNormal(0.5, 0.4); upper = 9.0)
    u = uncertain(tilt(base, 0.1), :rate => Normal())
    @test logdensity(to_logdensity(u, data), [0.3]) ≈
        logpdf(Normal(), 0.3) + sum(logpdf.(tilt(base, 0.3), data))
end
