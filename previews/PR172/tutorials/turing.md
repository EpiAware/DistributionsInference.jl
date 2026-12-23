# Sampling with Turing

[`to_turing`](/lib/public#DistributionsInference.to_turing) turns a distribution and its data into a Turing model.

```julia
using DistributionsInference, Distributions
using DistributionsInference: from_inference, to_turing
using DynamicPPL

template = with_priors(
    Weibull(1.5, 5.0);
    priors = Dict(
        :alpha => LogNormal(0.5, 0.5), :theta => LogNormal(1.5, 0.5)
    )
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

`sample` is Turing's own function. A `FlexiChain` can be read back into distributions with [`from_inference`](/lib/public#DistributionsInference.from_inference).

```julia
using Turing
using DynamicPPL: VarName
using FlexiChains: FlexiChain

chain = sample(model, NUTS(), 500;
    chain_type = FlexiChain{VarName}, progress = false)

from_inference(template, chain, mean)
```

[Sampling with Wren](/tutorials/wren#wren-sampling) shows what to do with the result, and how to use a likelihood of your own. Both work in the same way here.

## Next
- [Fitting a composed distribution](/tutorials/composed-distributions#composed-distributions) fits a pathway of several delays.
