# Sampling with Turing

[`to_turing`](/lib/public#InferenceAdapters.to_turing) turns a distribution and its data into a Turing model.

```julia
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, from_inference, to_turing
using DynamicPPL: @addlogprob!, @model, VarInfo, to_submodel

template = @uncertain Weibull(
    alpha ~ LogNormal(0.5, 0.5), theta ~ LogNormal(1.5, 0.5)
);
delays = [1.5, 2.0, 3.2, 1.8, 2.6, 4.1, 5.3]

model = to_turing(template, delays);
```

Each parameter with a prior is a variable of the model, named after the parameter.

```julia
keys(VarInfo(model))
```

```ansi
2-element Vector{AbstractPPL.VarName}:
 d.alpha
 d.theta
```

## Sample

`sample` is Turing's own function. A `FlexiChain` can be read back into distributions with [`from_inference`](/lib/public#InferenceAdapters.from_inference).

```julia
using Turing
using DynamicPPL: VarName
using FlexiChains: FlexiChain

chain = sample(model, NUTS(), 500;
    chain_type = FlexiChain{VarName}, progress = false)

from_inference(template, chain, mean)
```

[Sampling with Wren](/tutorials/wren#wren-sampling) shows what to do with the result, and how to use a likelihood of your own. Both work in the same way here.

## Use it inside a larger model

With no data, `to_turing` gives a part of a larger model. It draws the parameters from their priors and returns the distribution, for the model to use as it likes.

```julia
@model function two_groups(part, ys, zs)
    young ~ to_submodel(part)
    old ~ to_submodel(part)
    @addlogprob! sum(logpdf.(young, ys)) + sum(logpdf.(old, zs))
    return (; young, old)
end

keys(VarInfo(two_groups(to_turing(template), delays, 2 .* delays)))
```

```ansi
4-element Vector{AbstractPPL.VarName}:
 young.alpha
 young.theta
 old.alpha
 old.theta
```

`from_inference(template, chain, mean; prefix = :young)` then reads one of the two from the chain.

## Next
- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) fits a pathway of several delays.
