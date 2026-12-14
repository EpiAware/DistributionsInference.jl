module DistributionsInferenceDynamicPPLReadbackExt

# DistributionsInference x DynamicPPL: the `VarName`-keyed chain readback.
# It is named for what it adds, the readback, and not for FlexiChains, which is
# a hard dependency and loads regardless. A chain sampled from
# `distribution_to_turing` is keyed by `VarName`, so rename it onto the
# estimated rows' dotted `Symbol` names and hand it to the `Symbol`-keyed
# readback in core (`src/inference.jl`). This extension only needs `DynamicPPL`
# as its trigger.
# Docstrings live on the stubs in `src/inference.jl`.

using DistributionsInference: DistributionsInference, estimated_rows,
    _row_varname
import DistributionsInference: inference_to_distribution,
    inference_to_distributions
using DynamicPPL: VarName
using FlexiChains: FlexiChains

# Rename a `VarName`-keyed chain's parameters onto the estimated rows' dotted
# `Symbol` names, the keying the `Symbol`-chain readback expects.
# `_row_varname` is the DynamicPPL extension's method, reached by dispatch on
# the core stub, so the two extensions cannot drift apart on the naming.
function _to_symbol_chain(
        obj, chain::FlexiChains.FlexiChain{<:VarName},
        prefix::Symbol
    )
    lookup = Dict(
        _row_varname(prefix, row.name) => row.name
            for row in estimated_rows(obj)
    )
    if isempty(FlexiChains.parameters(chain))
        # `FlexiChains.map_parameters` infers `Union{}` as the key type on a
        # chain with zero parameters, and a `FlexiChain{Union{}}` stack
        # overflows on its own reconstruction, so build the empty chain here.
        # The guard is on the chain, not on `obj`'s rows: an `obj` with
        # estimated rows against an empty chain is a mismatch and must still
        # reach the readback's `has_parameter` check.
        return FlexiChains.FlexiChain{Symbol}(
            FlexiChains.niters(chain), FlexiChains.nchains(chain),
            Dict{FlexiChains.ParameterOrExtra{<:Symbol}, Matrix}()
        )
    end
    return FlexiChains.map_parameters(chain) do vn
        haskey(lookup, vn) || throw(
            ArgumentError(
                "chain parameter $vn is not one of $(typeof(obj))'s estimated " *
                    "rows at prefix $(repr(prefix))"
            )
        )
        lookup[vn]
    end
end

# `prefix` must match the one `distribution_to_turing` was called with; every
# other keyword forwards to the `Symbol`-keyed method.
function inference_to_distributions(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        prefix::Symbol = :d, kwargs...
    )
    symbol_chain = _to_symbol_chain(obj, chain, prefix)
    return inference_to_distributions(obj, symbol_chain; kwargs...)
end

function inference_to_distribution(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        prefix::Symbol = :d, kwargs...
    )
    symbol_chain = _to_symbol_chain(obj, chain, prefix)
    return inference_to_distribution(obj, symbol_chain; kwargs...)
end

function inference_to_distribution(
        obj, chain::FlexiChains.FlexiChain{<:VarName}, summary;
        prefix::Symbol = :d, kwargs...
    )
    symbol_chain = _to_symbol_chain(obj, chain, prefix)
    return inference_to_distribution(obj, symbol_chain, summary; kwargs...)
end

end # module DistributionsInferenceDynamicPPLReadbackExt
