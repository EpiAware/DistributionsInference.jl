module DistributionsInferenceWrenExt

# DistributionsInference x Wren: wraps the PPL-neutral fit protocol as a
# `WrenCore.Model` and reads the `VNChain` `Wren.nuts` returns back through
# `from_inference` and `to_parameters`, preserving all
# `FlexiChains.Extra` entries. The model's one parameter block is always `θ`,
# as `@wren` fixes the name at macro expansion. With no data it is a part of a
# larger model, whose rows are drawn under names of their own.
# Docstrings live on the stubs in `src/wren.jl` and `src/inference.jl`.

using DistributionsInference: DistributionsInference, template, flat_priors,
    estimated_rows, to_logdensity, _checked_score_law, _require_estimated,
    _check_keywords, _flatten, _part_chain, _part_problem, _template_values,
    _usable_law, _no_loglik
import DistributionsInference: to_wren,
    from_inference, to_parameters
using Distributions: Distributions
using FlexiChains: FlexiChains
using PrecompileTools: @compile_workload, @setup_workload
using Wren: Wren, @addloglikelihood, @vn, @wren, VarName

const WrenCore = parentmodule(Wren.VecModel)
const VarNames = parentmodule(VarName)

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
    law, score = _checked_score_law(
        obj_template, scored_data, loglik, bounds, extra_state,
        concrete_fields, x
    )
    @addloglikelihood score
    return law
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

# --- A part of a larger model -------------------------------------------------

# Wren takes any type as a submodel that has these methods. A `@wren` function
# cannot name its variables at run time, so the rows are drawn here.
struct _WrenPart{O, P, N, V, B, E, C}
    obj::O
    priors::P
    names::N
    values::V
    bounds::B
    extra_state::E
    concrete_fields::C
    # Wren reads this to scope what a larger model conditions on.
    conditioned::@NamedTuple{}
end
Base.show(io::IO, part::_WrenPart) = print(io, "to_wren(", part.obj, ")")

function to_wren(obj; kwargs...)
    _check_keywords(:to_wren, kwargs, ())
    _require_estimated(:to_wren, obj)
    prob = _part_problem(obj)
    return _WrenPart(
        obj, Tuple(flat_priors(prob)),
        Tuple(_row_varname(row.name) for row in estimated_rows(obj)),
        _template_values(obj), prob.bounds, prob.extra_state,
        prob.concrete_fields, (;)
    )
end

function _row_varname(name::Symbol)
    outer, inner... = Symbol.(split(string(name), "."))
    optic = foldr(
        (segment, child) -> VarNames.Property{segment}(child), inner;
        init = VarNames.Iden()
    )
    return VarName{outer}(optic)
end

WrenCore.is_submodel(::Type{<:_WrenPart}) = true
# Under Enzyme Wren copies an argument that a model could write to.
WrenCore._needs_copy(::Type{<:_WrenPart}) = false

function WrenCore.evaluate_submodel(
        part::_WrenPart, source::WrenCore.AbstractLatentSource,
        space::WrenCore.AbstractParameterSpace,
        accs::WrenCore.AccumulatorTuple, conditioned::NamedTuple, vn::VarName,
        collect_params::WrenCore.CollectOrDiscardSubmodelParams,
        ::WrenCore.EvalContext
    )
    source, space, accs, conditioned = WrenCore._scope_submodel(
        part, source, space, accs, conditioned, vn
    )
    draws, accs = _draw_rows(
        source, space, accs, conditioned, part.priors, part.names
    )
    x = _flatten(draws)
    law, score = _checked_score_law(
        part.obj, nothing, _no_loglik, part.bounds, part.extra_state,
        part.concrete_fields, x
    )
    accs = WrenCore.accumulate_addloglikelihood!!(
        accs, score, Val(:extra_logprior)
    )
    return _usable_law(law, part.obj, part.values, x),
        _collected(collect_params, part.names, draws), accs
end

# Each row has lines of its own, as a recursion over more than 32 rows loses
# their types, and with them the gradient under Enzyme.
@generated function _draw_rows(
        source, space, accs, conditioned, priors::Tuple, names::Tuple
    )
    draws = [Symbol(:draw, i) for i in 1:fieldcount(priors)]
    steps = map(enumerate(draws)) do (i, draw)
        :(
            ($draw, accs) = _draw_row(
                source, space, accs, conditioned, priors[$i], names[$i]
            )
        )
    end
    return quote
        $(steps...)
        return ($(draws...),), accs
    end
end

# A row is a site of its own, as `~` writes one.
@inline function _draw_row(source, space, accs, conditioned, prior, vn)
    site = Val(VarNames.getsym(vn))
    if VarNames.hasvalue(conditioned, vn)
        draw = VarNames.getvalue(conditioned, vn)
        return draw, WrenCore.accumulate_observe!!(
                accs, draw, vn, prior, VarNames.NoTemplate(), site
            )
    end
    latent = WrenCore.get_latent(source, vn, prior, site)
    draw, transformed, logjac = WrenCore.apply_parameter_space(
        space, latent, vn, prior
    )
    accs = WrenCore.accumulate_assume!!(
        accs, draw, transformed, vn, prior, logjac, VarNames.NoTemplate(), site
    )
    return draw, accs
end

# The draws by name, for a model that reads `effect` as well as what it returns.
_collected(::WrenCore.DiscardSubmodelParams, names, draws) =
    WrenCore.UncollectedParams()
function _collected(::WrenCore.CollectSubmodelParams, names, draws)
    return foldl(
        (vnt, (vn, draw)) -> VarNames.templated_setindex!!(
            vnt, draw, vn, VarNames.NoTemplate()
        ), zip(names, draws); init = VarNames.VarNamedTuple()
    )
end

# --- Reading a chain back ----------------------------------------------------

# A block `θ` holds its rows as the fields of a `NamedTuple`, and a part of a
# larger model has a parameter for each. Both are named by row, without `θ`.
function _wren_to_symbol_chain(obj, chain, prefix)
    columns = Dict{String, Any}()
    for vn in FlexiChains.parameters(chain)
        name = string(vn)
        columns[name] = () -> Matrix(chain[vn])
        name == "θ" || endswith(name, ".θ") || continue
        block = Matrix(chain[vn])
        eltype(block) <: NamedTuple || continue
        outer = chopsuffix(chopsuffix(name, "θ"), ".")
        for field in fieldnames(eltype(block))
            columns[isempty(outer) ? string(field) : "$outer.$field"] =
                () -> getproperty.(block, field)
        end
    end
    return _part_chain(obj, chain, columns, prefix)
end

function from_inference(
        obj, chain::FlexiChains.FlexiChain{<:VarName}, reduction = nothing;
        prefix = nothing, kwargs...
    )
    return from_inference(
        obj, _wren_to_symbol_chain(obj, chain, prefix), reduction; kwargs...
    )
end

function to_parameters(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        prefix = nothing, kwargs...
    )
    return to_parameters(
        obj, _wren_to_symbol_chain(obj, chain, prefix); kwargs...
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
