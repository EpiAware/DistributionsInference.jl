# `to_chain` puts raw draws in a `FlexiChain`, keyed by the names of the
# estimated rows.

@testitem "to_chain takes a matrix or a vector of draws" setup = [Fits] begin
    using FlexiChains: FlexiChain, nchains, niters, parameters

    rows = [
        row(Symbol("leaf.shape"), 2.0, shape_prior), row(:scale, 1.0),
        row(Symbol("leaf.rate"), 1.0, Gamma(2.0, 1.0)),
    ]
    draws = [1.0 2.0 3.0; 0.5 0.4 0.3]
    for draws in (draws, collect.(eachcol(draws)))
        chain = to_chain(rows, draws)
        @test chain isa FlexiChain{Symbol}
        @test (niters(chain), nchains(chain)) == (3, 1)
        @test Set(parameters(chain)) ==
            Set([Symbol("leaf.shape"), Symbol("leaf.rate")])
        @test vec(chain[Symbol("leaf.shape")]) == [1.0, 2.0, 3.0]
        @test vec(chain[Symbol("leaf.rate")]) == [0.5, 0.4, 0.3]
    end

    # An object that estimates nothing still gives a chain of that length.
    for draws in (zeros(0, 5), [Float64[] for _ in 1:5])
        chain = to_chain(fixed_leaf, draws)
        @test niters(chain) == 5
        @test isempty(parameters(chain))
    end

    @test_throws DimensionMismatch to_chain(leaf, [1.0 2.0; 3.0 4.0])
    @test_throws DimensionMismatch to_chain(leaf, [[1.0, 2.0], [3.0, 4.0]])
    @test_throws ArgumentError to_chain(leaf, "not draws")
end

@testitem "to_chain puts the draws of one chain after another" setup = [
    Fits,
] begin
    using FlexiChains: nchains, niters

    draws = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
    chain = to_chain(leaf, draws'; nchains = 2)
    @test (niters(chain), nchains(chain)) == (3, 2)
    @test chain[:shape] == [1.0 10.0; 2.0 20.0; 3.0 30.0]
    @test [f.shape for f in from_inference(leaf, chain; each = true)] == draws
end
