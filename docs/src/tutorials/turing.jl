# # [Sampling with Turing](@id turing-sampling)
#
# [`distribution_to_turing`](@ref) turns a distribution and its data into a Turing model.

using DistributionsInference, Distributions
using DynamicPPL

template = with_priors(
    Weibull(1.5, 5.0);
    priors = Dict(
        :alpha => LogNormal(0.5, 0.5), :theta => LogNormal(1.5, 0.5)
    )
);
delays = [1.5, 2.0, 3.2, 1.8, 2.6, 4.1, 5.3]

model = distribution_to_turing(template, delays);

# Each parameter with a prior is a variable of the model, named after the parameter.

keys(VarInfo(model))

# ## Sample
#
# `sample` is Turing's own function.
# A `FlexiChain` can be read back into distributions with [`inference_to_distribution`](@ref).
#
# ```julia
# using Turing
# using DynamicPPL: VarName
# using FlexiChains: FlexiChain
#
# chain = sample(model, NUTS(), 500;
#     chain_type = FlexiChain{VarName}, progress = false)
#
# inference_to_distribution(template, chain, mean)
# ```
#
# [Sampling with Wren](@ref wren-sampling) shows what to do with the result, and how to use a likelihood of your own.
# Both work in the same way here.

# ## Next
#
# - [Fitting a composed distribution](@ref composed-distributions) fits a pathway of several delays.
