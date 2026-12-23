module DistributionsInferenceWrenExt

# DistributionsInference x Wren: wraps the PPL-neutral fit protocol as a
# `WrenCore.Model` and reads the `VNChain` `Wren.nuts` returns back through
# `from_inference` and `to_parameters`, preserving all
# `FlexiChains.Extra` entries. The model's one parameter block is always `θ`
# (`@wren` fixes the name at macro expansion), so there is no `prefix`.
# Docstrings live on the stubs in `src/wren.jl` and `src/inference.jl`.

using DistributionsInference: DistributionsInference, template, flat_priors,
    extra_logprior, estimated_rows, reconstruct_rows,
    to_logdensity, _check_generic_fields, _into_range, _out_of_range,
    _score_at_end,
    _require_estimated, _check_keywords, _flatten
import DistributionsInference: to_wren,
    from_inference, to_parameters
using Distributions: Distributions
using FlexiChains: FlexiChains
using PrecompileTools: @compile_workload, @setup_workload
using Wren: @addloglikelihood, @vn, @wren, VarName

# Build the named product prior as a concrete `ProductNamedTupleDistribution`.
function _wren_product_prior(rows, priors)
    names = Tuple(row.name for row in rows)
    return Distributions.product_distribution(NamedTuple{names}(Tuple(priors)))
end

# Pass unwrapped concrete components of `FitLogDensity` rather than `prob`
# directly so `prob.flat_priors`'s abstract `Vector` field never enters the
# `@wren` body and AD backends infer concrete parameter types cleanly.
@wren function _fit_wren_model(
        obj_template, scored_data, loglik, bounds, extra_state, concrete_fields,
        nt_dist
    )
    θ ~ nt_dist
    x = _flatten(values(θ))
    if _out_of_range(bounds, x)
        @addloglikelihood -Inf
        return nothing
    end
    _check_generic_fields(typeof(obj_template), concrete_fields, x)
    inside = _into_range(bounds, x)
    obj = reconstruct_rows(obj_template, inside)
    extra = extra_logprior(obj_template, obj, inside, extra_state)
    # A point the prior rules out may not be a valid law, so it is not scored.
    @addloglikelihood extra == -Inf ? extra :
        _score_at_end(extra + loglik(obj, scored_data), bounds, x)
    return obj
end

function to_wren(
        obj, data;
        loglik = DistributionsInference._default_loglik, kwargs...
    )
    _check_keywords(:to_wren, kwargs, (:loglik,))
    _require_estimated(:to_wren, obj)
    rows = estimated_rows(obj)
    prob = to_logdensity(obj, data; loglik = loglik)
    nt_dist = _wren_product_prior(rows, flat_priors(prob))
    return _fit_wren_model(
        template(prob), prob.scored_data, prob.loglik, prob.bounds,
        prob.extra_state, prob.concrete_fields, nt_dist
    )
end

# Extract the `@vn(θ)` NamedTuple draws onto dotted `Symbol` parameters while
# preserving `FlexiChains.Extra` diagnostics, iter/chain indices, and timings.
function _wren_to_symbol_chain(obj, chain::FlexiChains.FlexiChain{<:VarName})
    _require_estimated(:to_wren, obj)
    rows = estimated_rows(obj)
    vn = @vn(θ)
    params = FlexiChains.parameters(chain)
    vn in params || throw(
        ArgumentError(
            "expected Wren chain parameter `$vn`; got parameters $params"
        )
    )
    θ_mat = Matrix(chain[vn])
    if !isempty(θ_mat)
        sample_names = propertynames(first(θ_mat))
        missing_names = [
            row.name for row in rows if !(row.name in sample_names)
        ]
        isempty(missing_names) || throw(
            ArgumentError(
                "Wren chain parameter `$vn` is missing $(typeof(obj))'s " *
                    "estimated parameter(s) $missing_names"
            )
        )
    end
    dict = Dict{FlexiChains.ParameterOrExtra{<:Symbol}, Matrix}()
    for row in rows
        dict[FlexiChains.Parameter(row.name)] = getproperty.(θ_mat, row.name)
    end
    for extra_key in FlexiChains.extras(chain)
        dict[extra_key] = Matrix(chain[extra_key])
    end
    return FlexiChains.FlexiChain{Symbol}(
        FlexiChains.niters(chain),
        FlexiChains.nchains(chain),
        dict;
        iter_indices = FlexiChains.iter_indices(chain),
        chain_indices = FlexiChains.chain_indices(chain),
        sampling_time = FlexiChains.sampling_time(chain),
    )
end

function from_inference(
        obj, chain::FlexiChains.FlexiChain{<:VarName}, reduction = nothing;
        kwargs...
    )
    return from_inference(
        obj, _wren_to_symbol_chain(obj, chain), reduction; kwargs...
    )
end

function to_parameters(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        kwargs...
    )
    return to_parameters(
        obj, _wren_to_symbol_chain(obj, chain); kwargs...
    )
end

# The model of a `Gamma` fit, and reading its chain back. Left out of coverage:
# it runs at precompile time only.
# COV_EXCL_START
@setup_workload begin
    template = Distributions.Gamma(2.0, 1.0)
    draws = [(alpha = 2.0, theta = 1.0); (alpha = 2.1, theta = 1.1);;]
    chain = FlexiChains.FlexiChain{VarName}(
        2, 1, Dict(FlexiChains.Parameter(@vn(θ)) => draws)
    )
    @compile_workload begin
        to_wren(template, [1.5, 2.0, 3.2])
        from_inference(template, chain, Distributions.mean)
    end
end
# COV_EXCL_STOP

end # module DistributionsInferenceWrenExt
