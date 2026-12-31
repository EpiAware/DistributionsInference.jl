# InferenceAdapters x Accessors: `@set priors(x).place.σ = law`.
module InferenceAdaptersAccessorsExt

using Accessors: Accessors, IndexLens, PropertyLens
using Distributions: UnivariateDistribution
using InferenceAdapters: FunctionModel, Priors, Uncertain, UncertainModel,
    priors, uncertain, _changed, _changes_of, _known, _with_arguments

Accessors.set(x, ::typeof(priors), p::Priors) = uncertain(x, _changes_of(p)...)
Accessors.set(p::Priors, ::PropertyLens{name}, y) where {name} =
    _changed(p, name, y)
Accessors.set(p::Priors, at::IndexLens, y) = _changed(p, only(at.indices), y)

# `@set model.cases = other` for an argument of a model.
Accessors.set(m::FunctionModel, ::PropertyLens{name}, x) where {name} =
    _with_arguments(m, NamedTuple{(name,)}((x,)))

# `@set delay.sigma = 0.6` for a number of a distribution with unknown ones.
Accessors.set(
    d::Union{Uncertain, UncertainModel}, ::PropertyLens{name}, x
) where {name} = uncertain(d, name => _known(x))

# In a model it works for a distribution that is known too, which does not have
# its parameters as fields of the same names.
function Accessors.set(m::FunctionModel, optic::ComposedFunction, x)
    steps = reverse(Accessors.decompose(optic))
    return _set_steps(m, steps, x)
end
_set_steps(x, steps, new) = Accessors.set(x, foldl((f, g) -> g ∘ f, steps), new)
_set_steps(x, ::Tuple{}, new) = new
_set_steps(
    d::UnivariateDistribution, ::Tuple{PropertyLens{name}}, new
) where {name} = uncertain(d, name => _known(new))
_set_steps(
    x::Union{FunctionModel, NamedTuple}, steps::Tuple{Any, Vararg}, new
) =
    Accessors.set(
    x, first(steps), _set_steps(first(steps)(x), Base.tail(steps), new)
)

end # module
