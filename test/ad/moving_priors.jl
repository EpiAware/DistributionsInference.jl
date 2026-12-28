# The numbers inside a prior, when the log density is built where it is
# differentiated. Its type is not known there, so this is not a scenario.
@testitem "The priors of an array can move" tags = [
    :ad, :enzyme, :enzyme_reverse, :mooncake, :mooncake_reverse,
] begin
    using ADTypes: AutoEnzyme, AutoMooncake, AutoMooncakeForward
    using DifferentiationInterface: gradient
    using DistributionsInference: logdensity, to_logdensity
    using DistributionsInference.Distributions: LogNormal, product_distribution
    using Enzyme: Enzyme
    using ForwardDiff: ForwardDiff
    using Mooncake: Mooncake

    function score(prior)
        rows = [(name = :A, value = ones(2), prior, support = (0.0, Inf))]
        prob = to_logdensity(rows, nothing; loglik = (law, data) -> 0.0)
        return logdensity(prob, [1.0, 2.0])
    end
    one(m) = score(LogNormal(m[1], m[2]))
    # Equal at the first point, and then they move apart.
    each(m) = score(
        product_distribution([LogNormal(m[1], 1.0), LogNormal(m[2], 1.0)])
    )
    backends = (
        AutoEnzyme(; mode = Enzyme.Reverse),
        AutoEnzyme(; mode = Enzyme.Forward),
        AutoMooncake(), AutoMooncakeForward(),
    )
    for f in (one, each), m in ([0.3, 0.3], [0.3, 1.0]), backend in backends
        @test gradient(f, backend, m) ≈ ForwardDiff.gradient(f, m)
    end
end
