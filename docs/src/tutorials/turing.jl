# # [Sampling with Turing](@id turing-sampling)
#
# [`to_turing`](@ref DistributionsInference.to_turing) turns a distribution and its data into a Turing model.

using DistributionsInference, Distributions
using DistributionsInference: from_inference, to_turing
using DynamicPPL: @addlogprob!, @model, VarInfo, to_submodel

template = with_priors(
    Weibull(1.5, 5.0); alpha = LogNormal(0.5, 0.5), theta = LogNormal(1.5, 0.5)
);
delays = [1.5, 2.0, 3.2, 1.8, 2.6, 4.1, 5.3]

model = to_turing(template, delays);

# Each parameter with a prior is a variable of the model, named after the parameter.

keys(VarInfo(model))

# ## Sample
#
# `sample` is Turing's own function.
# A `FlexiChain` can be read back into distributions with [`from_inference`](@ref DistributionsInference.from_inference).
#
# ```julia
# using Turing
# using DynamicPPL: VarName
# using FlexiChains: FlexiChain
#
# chain = sample(model, NUTS(), 500;
#     chain_type = FlexiChain{VarName}, progress = false)
#
# from_inference(template, chain, mean)
# ```
#
# [Sampling with Wren](@ref wren-sampling) shows what to do with the result, and how to use a likelihood of your own.
# Both work in the same way here.

# ## Use it inside a larger model
#
# With no data, `to_turing` gives a part of a larger model.
# It draws the parameters from their priors and returns the distribution, for the model to use as it likes.

@model function two_groups(part, ys, zs)
    young ~ to_submodel(part)
    old ~ to_submodel(part)
    @addlogprob! sum(logpdf.(young, ys)) + sum(logpdf.(old, zs))
    return (; young, old)
end

keys(VarInfo(two_groups(to_turing(template), delays, 2 .* delays)))

# `from_inference(template, chain, mean; prefix = :young)` then reads one of the two from the chain.

# ## Next
#
# - [Fitting a composed distribution](@ref composed-distributions) fits a pathway of several delays.
