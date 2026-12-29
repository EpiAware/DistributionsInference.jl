# InferenceAdapters x DynamicPPL x FlexiChains: the chain of a model from
# `to_turing` read back. It is an extension of its own so that `to_turing` needs
# DynamicPPL alone.
module InferenceAdaptersDynamicPPLFlexiChainsExt

using DynamicPPL: VarName
using FlexiChains: FlexiChains
using InferenceAdapters: _part_chain
import InferenceAdapters: from_inference, to_parameters

function from_inference(
        obj, chain::FlexiChains.FlexiChain{<:VarName}, reduction = nothing;
        prefix = nothing, kwargs...
    )
    symbol_chain = _part_chain(obj, chain, prefix)
    return from_inference(obj, symbol_chain, reduction; kwargs...)
end

function to_parameters(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        prefix = nothing, kwargs...
    )
    symbol_chain = _part_chain(obj, chain, prefix)
    return to_parameters(obj, symbol_chain; kwargs...)
end

end # module InferenceAdaptersDynamicPPLFlexiChainsExt
