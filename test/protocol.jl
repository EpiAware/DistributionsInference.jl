# The fit protocol: `parameter_rows`, `reconstruct_rows` and the hooks around
# them, on rows given as they are and on types that implement it.

@testitem "a type without the protocol is named in the error" setup = [Fits] begin
    # An `Int` stands in for any type with no methods of its own.
    @test_throws [
        "ArgumentError", "no `parameter_rows` method for Int",
        "parameter_rows(obj)",
    ] parameter_rows(1)
    @test_throws [
        "ArgumentError", "no `reconstruct_rows` method for Int",
        "reconstruct_rows(obj, x::AbstractVector)",
    ] reconstruct_rows(1, [1.0])
    # What is built on `parameter_rows` gives the same error.
    @test_throws ArgumentError estimated_rows(1)
    @test_throws ArgumentError _flat_length(1)
end

@testitem "the estimated rows are those with a prior" setup = [Fits] begin
    rows = [row(:shape, 2.0, shape_prior), row(:scale, 1.0)]
    @test parameter_rows(rows) === rows
    @test names_of(estimated_rows(rows)) == [:shape]
    @test isempty(estimated_rows(rows[2:2]))
    @test _flat_length(leaf) == 1
    @test _flat_length(fixed_leaf) == 0
end

@testitem "reconstruct_rows sets what is estimated and keeps the rest" setup =
    [Fits] begin
    @test reconstruct_rows(leaf, [3.5]) == Leaf(3.5, 1.0, shape_prior)
    @test reconstruct_rows(fixed_leaf, Float64[]) == fixed_leaf
    for x in (Float64[], [1.0, 2.0])
        @test_throws DimensionMismatch reconstruct_rows(leaf, x)
    end
end

@testitem "extra_logprior is zero unless a type adds a term" setup = [Fits] begin
    using DistributionsInference: extra_logprior, extra_prior_state

    @test extra_prior_state(leaf) === nothing
    rebuilt = reconstruct_rows(leaf, [3.5])
    @test extra_logprior(leaf, rebuilt, [3.5], nothing) == 0.0

    prob = to_logdensity(NoPriorLeaf(2.0, 1.0), data)
    @test logdensity(prob, [2.5]) ≈ -0.5 * 2.5^2 + loglik(2.5, 1.0)
end

@testitem "a field too narrow for a gradient is named in the error" setup =
    [Fits] begin
    using DynamicPPL, ForwardDiff, Random, Wren

    concrete = ConcreteLeaf(2.0, 1.0, shape_prior)
    named = ["ArgumentError", "shape", "ConcreteLeaf", "generically typed"]
    prob = to_logdensity(concrete, data)
    x = [2.5]
    dual = [ForwardDiff.Dual(2.5, 1.0)]
    @test logdensity(prob, x) ≈ logpdf(shape_prior, 2.5) + loglik(2.5, 1.0)
    @test_throws named logdensity(prob, dual)
    @test logdensity(to_logdensity(leaf, data), dual) isa ForwardDiff.Dual

    # The Turing model checks each element, because its vector has the abstract
    # element type `Real`.
    ldf = DynamicPPL.LogDensityFunction(to_turing(concrete, data))
    score(x) = LogDensityProblems.logdensity(ldf, x)
    @test score(x) ≈ logdensity(prob, x)
    @test_throws named ForwardDiff.gradient(score, x)

    # Wren may run its chains in tasks, which wrap the error.
    err = try
        Wren.nuts(
            Xoshiro(1), to_wren(concrete, data), 10, 1;
            adtype = Wren.AutoForwardDiff(), progress = false
        )
    catch err
        err isa CompositeException ? only(err.exceptions).task.exception : err
    end
    @test err isa ArgumentError
    @test occursin("generically typed", err.msg)
end

@testitem "the check for a supported type is inferred" setup = [Fits] begin
    using ComposedDistributions, Distributions

    @test @inferred(reconstruct_rows(Gamma(2.0, 1.0), [2.5, 1.0])) ==
        Gamma(2.5, 1.0)
    tree = compose((a = uncertain(Gamma(2.0, 1.0); alpha = shape_prior),))
    @test @inferred(reconstruct_rows(tree, [2.5])) isa
        ComposedDistributions.Parallel
end
