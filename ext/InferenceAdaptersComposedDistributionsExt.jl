# InferenceAdapters x ComposedDistributions: the fit protocol over the public
# codec of a tree (`composed_to_table`, `flat_dimension`, `unflatten`,
# `reconstruct`). A translation layer only. The codec that ComposedDistributions
# generates already carries the flat-vector layout (stick-breaking coordinates,
# pooled latents and hyperparameters, one entry for a shared tag); this maps its
# `edge`/`param` columns onto the dotted `name` of a row.
module InferenceAdaptersComposedDistributionsExt

using ComposedDistributions: ComposedDistributions
using Distributions: Distributions
using InferenceAdapters: InferenceAdapters
import InferenceAdapters: _default_loglik, _flat_length, _inner, _is_law,
    _is_unresolved, _prepare_default_loglik_data, _share_tag, _supports_of_leaf,
    estimated_rows, extra_logprior, extra_prior_state, model_priors,
    parameter_rows, reconstruct_rows

const _ComposedTree = ComposedDistributions.AbstractComposedDistribution
const _SteppedTree = Union{
    ComposedDistributions.Sequential, ComposedDistributions.Parallel,
}

# A `Shared` leaf on its own (outside a tree) delegates to the leaf it tags, and
# reports its tag so a convolution holding it in several places estimates its
# parameters once.
function _share_tag(::ComposedDistributions.Shared{tag}) where {tag}
    return tag
end
_inner(d::ComposedDistributions.Shared) = d.dist
function reconstruct_rows(
        d::ComposedDistributions.Shared{tag}, x::AbstractVector
    ) where {tag}
    return ComposedDistributions.Shared{tag}(reconstruct_rows(d.dist, x))
end

# A centred pooled row's prior is a `CentredPoolPrior` marker, not a fixed
# distribution: it is scored against the reconstructed hyperparameters, so it
# takes the protocol's object-dependent-prior path (`prior = nothing` at the
# row level, scored through `extra_logprior`).
function _di_prior(prior)
    return prior isa ComposedDistributions.CentredPoolPrior ? nothing : prior
end

# A centred member lies in the support of its population as well as its own
# range, and the row's support is all a sampler has to go on. A population with
# estimated hyperparameters could move its bounds, so it keeps the range. A
# member whose range is not known has only the bounds of its population.
_di_support(_, support) = support
function _di_support(prior::ComposedDistributions.CentredPoolPrior, support)
    population = prior.pool.population
    ComposedDistributions.has_uncertain(population) && return support
    lower, upper = minimum(population), maximum(population)
    isnothing(support) && return (lower, upper)
    return (max(support[1], lower), min(support[2], upper))
end

# A parameter marked `no_prior()` is free with no prior chosen yet, so it takes
# the package's default prior for its name, value and support.
function _di_row(t, i::Int)
    row = (
        name = Symbol(t.edge[i], ".", t.param[i]), value = t.value[i],
        prior = _di_prior(t.prior[i]),
        support = _di_support(t.prior[i], t.support[i]),
    )
    t.prior[i] isa ComposedDistributions.NoPrior || return row
    return merge(row, (; prior = InferenceAdapters.default_prior(row)))
end

# `composed_to_table` does not itself check pool groups and names, so check them
# here to fail early on a malformed tree. The parameter rows are those of the
# table with the role `:param`.
function _validated_param_rows(d::_ComposedTree)
    ComposedDistributions.validate_pool_groups(d)
    ComposedDistributions.validate_tree_names(d)
    t = ComposedDistributions.composed_to_table(d)
    return t, findall(==(:param), t.role)
end

function parameter_rows(d::_ComposedTree)
    t, idx = _validated_param_rows(d)
    return [_di_row(t, i) for i in idx]
end

# Must override the generic `prior !== nothing` default: a centred pooled row
# is translated to `prior = nothing` above but still takes an entry of the flat
# vector, so estimation is decided from the priors in the tree's own table.
function estimated_rows(d::_ComposedTree)
    t, idx = _validated_param_rows(d)
    return [_di_row(t, i) for i in idx if !isnothing(t.prior[i])]
end

# The members of a pool, and not its hyperparameters. A centred member is marked
# by its prior, and a non-centred one is the row `z` of a `Pool`.
function model_priors(d::_ComposedTree)
    t, idx = _validated_param_rows(d)
    return [_di_row(t, i).name for i in idx if _is_member(t, i)]
end
_is_member(t, i) = t.prior[i] isa ComposedDistributions.CentredPoolPrior ||
    t.node[i] === ComposedDistributions.Pool && t.param[i] === :z

# A tree truncated on one event (`truncated(tree; on = event)`) is fitted
# through the tree it wraps, and the truncation is put back on the rebuilt tree.
_inner(d::ComposedDistributions.TruncatedTree) = d.tree

# A chain truncated or censored on its total time keeps its tree until its
# uncertain parameters have values.
_inner(d::ComposedDistributions._LoweredTime) = d.tree
function reconstruct_rows(
        d::ComposedDistributions._LoweredTime, x::AbstractVector
    )
    return ComposedDistributions.update(d, x)
end

_is_law(d::_ComposedTree) = all(_is_law, ComposedDistributions.node_children(d))

# A bare `uncertain` leaf (not inside a tree) is fitted as a one-leaf tree, with
# the tree's `x.` edge prefix dropped from the row names and the fitted leaf
# taken back out of the rebuilt tree.
function _wrapped(d::ComposedDistributions.Uncertain)
    return ComposedDistributions.compose((x = d,))
end
_bare(row) = merge(row, (; name = Symbol(chopprefix(string(row.name), "x."))))

function parameter_rows(d::ComposedDistributions.Uncertain)
    return [_bare(row) for row in parameter_rows(_wrapped(d))]
end
function estimated_rows(d::ComposedDistributions.Uncertain)
    return [_bare(row) for row in estimated_rows(_wrapped(d))]
end
function model_priors(d::ComposedDistributions.Uncertain)
    return [
        Symbol(chopprefix(string(name), "x."))
            for name in model_priors(_wrapped(d))
    ]
end
function _flat_length(d::ComposedDistributions.Uncertain)
    return ComposedDistributions.flat_dimension(d)
end
function extra_prior_state(d::ComposedDistributions.Uncertain)
    return extra_prior_state(_wrapped(d))
end
function extra_logprior(
        d::ComposedDistributions.Uncertain, reconstructed, x::AbstractVector,
        state
    )
    isempty(state) && return zero(float(eltype(x)))
    return extra_logprior(_wrapped(d), reconstructed, x, state)
end

# The centred-pooled rows depend only on `d`, not on `x`, so this walk runs
# once at `to_logdensity` construction rather than per
# evaluation.
function extra_prior_state(d::_ComposedTree)
    return ComposedDistributions.centred_pool_rows(d)
end

# The centred-pooled population term, zero when `d` has no centred pooling. Its
# type is fixed by `x`, so the objective that adds it stays concretely typed.
function extra_logprior(
        d::_ComposedTree, ::Any,
        x::AbstractVector, state
    )
    T = float(eltype(x))
    isempty(state) && return zero(T)
    nt = ComposedDistributions.unflatten(d, x)
    return ComposedDistributions.pool_centred_logprior(state, nt)
end

# Records keyed by event are sorted by which dates are missing, so that each
# group has one concrete type, and repeats are counted. The same delays on
# different dates are one record. Records can also be grouped already.
function _default_loglik(obj, data::ComposedDistributions.RecordGroups)
    return Distributions.logpdf(obj, data)
end

function _prepare_default_loglik_data(
        d::Union{_ComposedTree, ComposedDistributions.TruncatedTree},
        data::AbstractVector{<:NamedTuple}
    )
    isempty(data) && return data
    return ComposedDistributions.group_records(d, data)
end

# A batch of step-keyed `NamedTuple` records is matched to `d`'s value-name
# layout by `ComposedDistributions.named_value_vector`, and that match is
# invariant across a fit because `reconstruct_rows` only changes numeric fields.
# It is done once here, at `to_logdensity` construction, rather
# than on every `logpdf(d, ::NamedTuple)` call, where it heap-allocates a vector
# per record inside the gradient loop. The `Missing`-admitting element type is
# kept so the censored `logpdf` specialisation is still selected. Records keyed
# by event (or windowed, or with a follow-up time) have no step-keyed form.
function _prepare_default_loglik_data(
        d::_SteppedTree, data::AbstractVector{<:NamedTuple}
    )
    try
        return [
            ComposedDistributions.named_value_vector(d, record)
                for record in data
        ]
    catch err
        err isa ArgumentError || rethrow()
        return invoke(
            _prepare_default_loglik_data,
            Tuple{_ComposedTree, AbstractVector{<:NamedTuple}}, d, data
        )
    end
end

# The parts a tree is made of are rebuilt by its own codec.
const _Rebuilt = Union{
    _ComposedTree, ComposedDistributions.TruncatedTree,
    ComposedDistributions.Uncertain,
}
function reconstruct_rows(d::_Rebuilt, x::AbstractVector)
    return ComposedDistributions.reconstruct(d, x)
end

# A range that a leaf type has for use in a tree. A wrapper has none, as
# rebuilding the law inside it would lose the wrapper.
function _supports_of_leaf(d, ::Nothing)
    ComposedDistributions.free_leaf(d) === d || return nothing
    return ComposedDistributions.param_supports(d)
end

_is_unresolved(::ComposedDistributions.Uncertain) = true


# --- Priors by name -----------------------------------------------------------

# Every number of a tree, with its prior or its value.
function InferenceAdapters._settings(d::_ComposedTree)
    rows = collect(parameter_rows(d))
    free = Set(row.name for row in estimated_rows(d))
    settings = [Any[row.name in free ? row.prior : row.value] for row in rows]
    return rows, settings, [[false] for _ in rows]
end

# `update` wants every parameter of a leaf that it changes, by nested names.
function InferenceAdapters._set(d::_ComposedTree, changes)
    rows, settings, _ = InferenceAdapters._settings(d)
    paths = [only(InferenceAdapters.value_paths(d, row)) for row in rows]
    new = Dict(changes)
    for path in keys(new)
        path in paths ||
            InferenceAdapters._throw_no_path(d, path, [paths])
    end
    leaves = Set(Base.front(path) for path in keys(new))
    nested = foldl(zip(paths, settings); init = (;)) do all, (path, setting)
        Base.front(path) in leaves || return all
        _nested_merge(all, _nested(path, get(new, path, only(setting))))
    end
    changed = ComposedDistributions.update(d, nested)
    # A name that `update` does not know would be left as it was.
    _, now, _ = InferenceAdapters._settings(changed)
    for (path, setting) in zip(paths, now)
        haskey(new, path) && !isequal(only(setting), new[path]) && throw(
            ArgumentError(
                "`$(InferenceAdapters._path_text(path))` cannot be set from " *
                    "outside the tree; give it where the tree is built"
            )
        )
    end
    return changed
end
_nested(path::Tuple{Symbol}, x) = NamedTuple{path}((x,))
_nested(path, x) = NamedTuple{(first(path),)}((_nested(Base.tail(path), x),))
_nested_merge(a, b) = b
_nested_merge(a::NamedTuple, b::NamedTuple) = merge(
    a, NamedTuple(k => haskey(a, k) ? _nested_merge(a[k], x) : x for (k, x) in pairs(b))
)

end # module InferenceAdaptersComposedDistributionsExt
