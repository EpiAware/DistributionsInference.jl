module InferenceAdaptersWrenExt

# InferenceAdapters x Wren: a submodel over the estimated parameters of an
# object, on its own with data as a `WrenCore.Model` or as a part of a larger
# one, and the chain `Wren.nuts` returns read back through `from_inference` and
# `to_parameters`.
# Docstrings live on the stubs in `src/wren.jl` and `src/inference.jl`.

using InferenceAdapters: InferenceAdapters, FitLogDensity,
    default_loglik,
    flat_priors, estimated_rows, to_logdensity, _checked_score_law,
    _require_estimated, _check_keywords, _flatten, _part_chain, _part_problem,
    _template_values, _NearValue, _start_values, _Limited, _ToFree,
    _reversed, _with_slope
import InferenceAdapters: to_wren,
    from_inference, to_parameters
using Distributions: Distributions
using FlexiChains: FlexiChains
using PrecompileTools: @compile_workload, @setup_workload
using Wren: Wren, @wren, VarName

const WrenCore = parentmodule(Wren.VecModel)
const VarNames = parentmodule(VarName)
const Plaice = WrenCore.Plaice

# A law changed by the limits of its values.
struct _Change{F} <: Plaice.AbstractBijector
    f::F
end
(b::_Change)(x) = b.f(x)
Plaice.with_logabsdet_jacobian(b::_Change, x::AbstractArray{<:Number}) =
    _with_slope(b.f, x)
Plaice.inverse(b::_Change) = _Change(_reversed(b.f))
_in_a_row(d) = _Change(_ToFree(nothing, size(d), (length(d),)))
_to_free(d) = _Change(_ToFree(d.limits, size(d), (length(d),)))
Plaice.to_vec(d::_Limited) = _in_a_row(d)
Plaice.from_vec(d::_Limited) = Plaice.inverse(_in_a_row(d))
Plaice.to_unconstrained_vec(d::_Limited) = _to_free(d)
Plaice.from_unconstrained_vec(d::_Limited) = Plaice.inverse(_to_free(d))
Plaice.vec_length(d::_Limited) = length(d)
Plaice.unconstrained_vec_length(d::_Limited) = length(d)

# --- The model ---------------------------------------------------------------

# Wren takes any type as a submodel that has these methods. A `@wren` function
# cannot name its variables at run time, so the rows are drawn here.
struct _WrenPart{O, D, L, P, S, N, V, B, E, C}
    obj::O
    data::D
    loglik::L
    priors::P
    # See `_start_values`.
    starts::S
    names::N
    # What to rebuild where the parameters give no law; see `_score_law`.
    values::V
    bounds::B
    extra_state::E
    concrete_fields::C
    # Wren reads this to scope what a larger model conditions on.
    conditioned::@NamedTuple{}
end
function _WrenPart(prob::FitLogDensity, values)
    names = Tuple(_row_varname(row.name) for row in estimated_rows(prob.obj))
    return _WrenPart(
        prob.obj, prob.scored_data, prob.loglik, Tuple(flat_priors(prob)),
        _start_values(prob.obj), names, values, prob.bounds, prob.extra_state,
        prob.concrete_fields, (;)
    )
end
Base.show(io::IO, part::_WrenPart) = print(io, "to_wren(", part.obj, ")")

# With no data the model is a part of a larger one.
function to_wren(obj; kwargs...)
    _check_keywords(:to_wren, kwargs, ())
    _require_estimated(:to_wren, obj)
    prob = _part_problem(deepcopy(obj))
    return _WrenPart(prob, _template_values(prob.obj))
end

function to_wren(
        obj, data;
        loglik = default_loglik(obj), kwargs...
    )
    _check_keywords(:to_wren, kwargs, (:loglik,))
    _require_estimated(:to_wren, obj)
    obj, data, loglik = deepcopy((obj, data, loglik))
    prob = to_logdensity(obj, data; loglik)
    return _fit_wren_model(_WrenPart(prob, _template_values(prob.obj)))
end

@wren function _fit_wren_model(part)
    law = θ ~ part
    return law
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
# Wren copies the arguments of a model twice over, and a part needs neither. It
# is not written to, and `to_wren` has copied what a user gave. WrenCore 0.3.6
# renamed both functions. With neither name this does not load, as going on
# without them can crash Julia in a gradient.
_either(new, old) = isdefined(WrenCore, new) ? getfield(WrenCore, new) :
    getfield(WrenCore, old)
# Whether Enzyme has to copy an argument at each evaluation.
const _needs_copy = _either(:_needs_copy_enzyme, :_needs_copy)
(::typeof(_needs_copy))(::Type{<:_WrenPart}) = false
# The copy made when a model is built, so that a later change to the data does
# not reach it. That of a part can take Julia minutes to compile, as it holds
# tuples with a type for each parameter.
const _copy_argument = _either(:_copy_on_model_construction, :_dealias)
(::typeof(_copy_argument))(part::_WrenPart) = part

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
        source, space, accs, conditioned, part.priors, part.starts, part.names
    )
    x = _flatten(draws)
    law, score = _checked_score_law(
        part.obj, part.data, part.loglik, part.bounds, part.extra_state,
        part.concrete_fields, x, part.values
    )
    accs = WrenCore.accumulate_addloglikelihood!!(
        accs, score, Val(:loglik)
    )
    return law,
        _collected(collect_params, part.names, draws), accs
end

# Each row has lines of its own, as a recursion over more than 32 rows loses
# their types, and with them the gradient under Enzyme.
@generated function _draw_rows(
        source, space, accs, conditioned, priors::Tuple, starts::Tuple,
        names::Tuple
    )
    draws = [Symbol(:draw, i) for i in 1:fieldcount(priors)]
    steps = map(enumerate(draws)) do (i, draw)
        :(
            ($draw, accs) = _draw_row(
                source, space, accs, conditioned, priors[$i], starts[$i],
                names[$i]
            )
        )
    end
    return quote
        $(steps...)
        return ($(draws...),), accs
    end
end

# A row is a site of its own, as `~` writes one.
@inline function _draw_row(
        source, space, accs, conditioned, prior, start, vn
    )
    site = Val(VarNames.getsym(vn))
    if VarNames.hasvalue(conditioned, vn)
        draw = VarNames.getvalue(conditioned, vn)
        return draw, WrenCore.accumulate_observe!!(
                accs, draw, vn, prior, VarNames.NoTemplate(), site
            )
    end
    from = _starts_near(source, start) ? _NearValue(prior, start) : prior
    latent = WrenCore.get_latent(source, vn, from, site)
    draw, transformed, logjac = WrenCore.apply_parameter_space(
        space, latent, vn, prior
    )
    accs = WrenCore.accumulate_assume!!(
        accs, draw, transformed, vn, prior, logjac, VarNames.NoTemplate(), site
    )
    return draw, accs
end

# Whether the value may come from a draw of the prior, for a row that has none.
_starts_near(source, start) = false
_starts_near(::WrenCore.FromPrior, start) = start !== nothing
_starts_near(source::WrenCore.FromValues, start) =
    _starts_near(source.fallback, start)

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

function from_inference(
        obj, chain::FlexiChains.FlexiChain{<:VarName}, reduction = nothing;
        prefix = nothing, kwargs...
    )
    return from_inference(
        obj, _part_chain(obj, chain, prefix), reduction; kwargs...
    )
end

function to_parameters(
        obj, chain::FlexiChains.FlexiChain{<:VarName};
        prefix = nothing, kwargs...
    )
    return to_parameters(
        obj, _part_chain(obj, chain, prefix); kwargs...
    )
end

# The model of a `Gamma` fit, and reading its chain back. Left out of coverage:
# it runs at precompile time only.
# COV_EXCL_START
@setup_workload begin
    template = InferenceAdapters.uncertain(Distributions.Gamma(2.0, 1.0))
    chain = FlexiChains.FlexiChain{VarName}(
        2, 1, Dict(
            FlexiChains.Parameter(_row_varname(name)) => [2.0; 2.1;;]
                for name in (Symbol("θ.alpha"), Symbol("θ.theta"))
        )
    )
    @compile_workload begin
        to_wren(template, [1.5, 2.0, 3.2])
        from_inference(template, chain, Distributions.mean)
    end
end
# COV_EXCL_STOP

end # module InferenceAdaptersWrenExt
