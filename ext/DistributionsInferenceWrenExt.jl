module DistributionsInferenceWrenExt

# DistributionsInference x Wren: wraps the PPL-neutral fit protocol as a
# `WrenCore.Model`, runs `Wren.nuts`, and reads `Wren` `VNChain`s back through
# `inference_to_distributions`, `inference_to_distribution`, and
# `inference_to_parameters` while preserving all `FlexiChains.Extra` entries.
# Docstrings live on the stubs in `src/wren.jl` and `src/inference.jl`.

using DistributionsInference: DistributionsInference, template, flat_priors,
    extra_logprior, estimated_rows, reconstruct, distribution_to_logdensity,
    _check_generic_fields, _validate_sampled_rows
import DistributionsInference: distribution_to_wren,
    inference_to_distribution, inference_to_distributions,
    inference_to_parameters
using Distributions: Distributions
using FlexiChains: FlexiChains
using Random: Random
using Wren: @addloglikelihood, @vn, @wren, AutoForwardDiff, VarName, WrenCore,
    nuts

# Build the named product prior as a concrete `ProductNamedTupleDistribution`.
function _wren_product_prior(rows, priors)
    names = Tuple(row.name for row in rows)
    return Distributions.product_distribution(NamedTuple{names}(Tuple(priors)))
end

# Pass unwrapped concrete components of `FitLogDensity` rather than `prob`
# directly so `prob.flat_priors`'s abstract `Vector` field never enters the
# `@wren` body and AD backends infer concrete parameter types cleanly.
@wren function _fit_wren_model(
        obj_template, scored_data, loglik, extra_state, concrete_fields, nt_dist
    )
    θ ~ nt_dist
    # `promote` avoids `Real[]` when priors mix `Int` and `Float64` params.
    x = collect(promote(values(θ)...))
    _check_generic_fields(typeof(obj_template), concrete_fields, x)
    obj = reconstruct(obj_template, x)
    @addloglikelihood extra_logprior(obj_template, obj, x, extra_state) +
        loglik(obj, scored_data)
    return obj
end

function distribution_to_wren(
        obj, data;
        loglik = DistributionsInference._default_loglik
    )
    rows = _validate_sampled_rows(:distribution_to_wren, obj; allow_empty = false)
    prob = distribution_to_logdensity(obj, data; loglik = loglik)
    nt_dist = _wren_product_prior(rows, flat_priors(prob))
    return _fit_wren_model(
        template(prob), prob.scored_data, prob.loglik,
        prob.extra_state, prob.concrete_fields, nt_dist
    )
end

function _require_available_ad(adtype)
    WrenCore.DI.check_available(adtype) && return adtype
    hint = adtype isa AutoForwardDiff ? "Load `ForwardDiff` (`using ForwardDiff`) " :
        "Load the backend package for `$(typeof(adtype))` "
    throw(
        ArgumentError(
            "distribution_to_wren requires an available AD backend for " *
                "`adtype = $(repr(adtype))`. $(hint)or pass another loaded `adtype`."
        )
    )
end

function distribution_to_wren(
        obj, data, nsamples::Integer;
        nchains::Integer = 1,
        adtype = AutoForwardDiff(),
        rng::Random.AbstractRNG = Random.default_rng(),
        progress::Bool = false,
        loglik = DistributionsInference._default_loglik,
        kwargs...
    )
    _require_available_ad(adtype)
    model = distribution_to_wren(obj, data; loglik = loglik)
    return nuts(
        rng, model, nsamples, nchains;
        adtype = adtype, progress = progress, kwargs...
    )
end

# Extract the `@vn(θ)` NamedTuple draws onto dotted `Symbol` parameters while
# preserving `FlexiChains.Extra` diagnostics, iter/chain indices, and timings.
function _wren_to_symbol_chain(obj, chain::FlexiChains.FlexiChain{<:VarName})
    rows = _validate_sampled_rows(:distribution_to_wren, obj; allow_empty = false)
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
        missing_names = [row.name for row in rows if !(row.name in sample_names)]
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

function inference_to_distributions(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        kwargs...
    )
    return inference_to_distributions(obj, _wren_to_symbol_chain(obj, chain); kwargs...)
end

function inference_to_distribution(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        kwargs...
    )
    return inference_to_distribution(obj, _wren_to_symbol_chain(obj, chain); kwargs...)
end

function inference_to_distribution(
        obj, chain::FlexiChains.FlexiChain{<:VarName}, summary;
        kwargs...
    )
    return inference_to_distribution(obj, _wren_to_symbol_chain(obj, chain), summary; kwargs...)
end

function inference_to_parameters(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        kwargs...
    )
    return inference_to_parameters(obj, _wren_to_symbol_chain(obj, chain); kwargs...)
end

end # module DistributionsInferenceWrenExt
