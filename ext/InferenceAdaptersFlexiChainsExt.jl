# InferenceAdapters x FlexiChains: a chain read back through `from_inference`
# and `to_parameters`, and raw draws made into one for `to_chain`.
module InferenceAdaptersFlexiChainsExt

using FlexiChains: FlexiChains
using InferenceAdapters: InferenceAdapters, estimated_rows, _DrawColumns,
    _join_name, _part_name, _require_estimated
import InferenceAdapters: _as_chain, _part_chain, from_inference, to_parameters

function _columns(chain::FlexiChains.FlexiChain{Symbol})
    return _DrawColumns(
        FlexiChains.niters(chain), FlexiChains.nchains(chain),
        Dict{Symbol, Matrix}(
            name => Matrix(chain[name])
                for name in FlexiChains.parameters(chain)
        )
    )
end

function from_inference(
        obj, chain::FlexiChains.FlexiChain{Symbol}, reduction = nothing;
        kwargs...
    )
    return from_inference(obj, _columns(chain), reduction; kwargs...)
end
function to_parameters(
        obj, chain::FlexiChains.FlexiChain{Symbol}; kwargs...
    )
    return to_parameters(obj, _columns(chain); kwargs...)
end

function _as_chain(draws::_DrawColumns)
    data = Dict{FlexiChains.ParameterOrExtra{<:Symbol}, Matrix}(
        FlexiChains.Parameter(name) => values
            for (name, values) in draws.columns
    )
    return FlexiChains.FlexiChain{Symbol}(draws.niters, draws.nchains, data)
end

# A chain of a model holds the parameters of each part under a name, as
# `effect.shape`. This keeps those of `obj`, by row name.
function _part_chain(given, chain::FlexiChains.FlexiChain, prefix)
    obj = InferenceAdapters._ready(given)
    rows = estimated_rows(obj)
    _require_estimated(:from_inference, obj)
    columns = Dict(string(vn) => vn for vn in FlexiChains.parameters(chain))
    outer = _part_name(obj, rows, keys(columns), prefix)
    dict = Dict{FlexiChains.ParameterOrExtra{<:Symbol}, Matrix}(
        FlexiChains.Parameter(row.name) =>
            Matrix(chain[columns[_join_name(outer, row.name)]]) for row in rows
    )
    for extra in FlexiChains.extras(chain)
        dict[extra] = Matrix(chain[extra])
    end
    return FlexiChains.FlexiChain{Symbol}(
        FlexiChains.niters(chain), FlexiChains.nchains(chain), dict;
        iter_indices = FlexiChains.iter_indices(chain),
        chain_indices = FlexiChains.chain_indices(chain),
        sampling_time = FlexiChains.sampling_time(chain),
    )
end

end # module InferenceAdaptersFlexiChainsExt
