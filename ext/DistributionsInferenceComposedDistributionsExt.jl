# DistributionsInference x ComposedDistributions: the fit protocol over a
# composed distribution's public codec (`composed_to_table`, `flat_dimension`,
# `unflatten`, `reconstruct`). A translation layer only. CD's generated codec
# already carries the flat-vector layout (stick-breaking
# coordinates, pooled latents and hyperparameters, shared-tag dedup); this
# maps its `edge`/`param` columns onto DistributionsInference's
# dotted-`name` row schema.
#
# Calling straight into that codec also inherits its world-age hazard: a
# leaf whose protocol methods come from another package's extension can fail
# inside the `@generated` `unflatten` if that extension loads late. The fix
# belongs upstream, not here.
module DistributionsInferenceComposedDistributionsExt

using ComposedDistributions: ComposedDistributions,
    AbstractComposedDistribution, Sequential, Parallel
using DistributionsInference: DistributionsInference
using Distributions: Distributions
import DistributionsInference: parameter_rows, estimated_rows, flat_dimension,
    reconstruct, extra_logprior, extra_prior_state,
    _prepare_default_loglik_data, _share_tag

# A `Shared` leaf on its own (outside a tree) delegates to the leaf it tags, and
# reports its tag so a convolution holding it in several places estimates its
# parameters once.
function _share_tag(d::ComposedDistributions.Shared)
    return ComposedDistributions.shared_tag(d)
end
parameter_rows(d::ComposedDistributions.Shared) = parameter_rows(d.dist)
function reconstruct(
        d::ComposedDistributions.Shared{tag}, x::AbstractVector
    ) where {tag}
    return ComposedDistributions.Shared{tag}(reconstruct(d.dist, x))
end

# A centred pooled row's prior is a `CentredPoolPrior` marker, not a fixed
# distribution: it is scored against the reconstructed hyperparameters, so it
# takes the protocol's object-dependent-prior path (`prior = nothing` at the
# row level, scored through `extra_logprior`).
function _di_prior(prior)
    return prior isa ComposedDistributions.CentredPoolPrior ? nothing : prior
end

# A parameter marked `no_prior()` is free with no prior chosen yet, so it takes
# the package's default prior for its name, value and support.
function _di_row(t, i::Int)
    row = (
        name = Symbol(t.edge[i], ".", t.param[i]), value = t.value[i],
        prior = _di_prior(t.prior[i]), support = t.support[i],
    )
    t.prior[i] isa ComposedDistributions.NoPrior || return row
    return merge(row, (; prior = DistributionsInference.default_prior(row)))
end

# `composed_to_table` does not itself run CD's pool-group and namespace
# checks, and these entry points are the only place a DI caller
# touches the tree before `reconstruct`, so run them here to fail early on a
# malformed tree. The parameter rows are the `:param`-role rows of CD's full
# table.
function _validated_param_rows(d::AbstractComposedDistribution)
    ComposedDistributions.validate_pool_groups(d)
    ComposedDistributions.validate_tree_names(d)
    t = ComposedDistributions.composed_to_table(d)
    return t, findall(==(:param), t.role)
end

function parameter_rows(d::AbstractComposedDistribution)
    t, idx = _validated_param_rows(d)
    return [_di_row(t, i) for i in idx]
end

# Must override the generic `prior !== nothing` default: a centred pooled row
# is translated to `prior = nothing` above but still consumes a slot in CD's
# flat vector, so estimation is decided from CD's own untranslated priors.
function estimated_rows(d::AbstractComposedDistribution)
    t, idx = _validated_param_rows(d)
    return [_di_row(t, i) for i in idx if !isnothing(t.prior[i])]
end

# The same must-override as above, and CD's own count rather than a re-derived
# one, so the two cannot drift.
function flat_dimension(d::AbstractComposedDistribution)
    return ComposedDistributions.flat_dimension(d)
end

function reconstruct(d::AbstractComposedDistribution, x::AbstractVector)
    return ComposedDistributions.reconstruct(d, x)
end

# A tree truncated on one event (`truncated(tree; on = event)`) is fitted
# through the tree it wraps, and the truncation is put back on the rebuilt tree.
function parameter_rows(d::ComposedDistributions.TruncatedTree)
    return parameter_rows(d.tree)
end
function estimated_rows(d::ComposedDistributions.TruncatedTree)
    return estimated_rows(d.tree)
end
function flat_dimension(d::ComposedDistributions.TruncatedTree)
    return flat_dimension(d.tree)
end
function reconstruct(
        d::ComposedDistributions.TruncatedTree{on}, x::AbstractVector
    ) where {on}
    return Distributions.truncated(reconstruct(d.tree, x); on = on)
end
function extra_prior_state(d::ComposedDistributions.TruncatedTree)
    return extra_prior_state(d.tree)
end
function extra_logprior(
        d::ComposedDistributions.TruncatedTree, reconstructed,
        x::AbstractVector, state
    )
    return extra_logprior(d.tree, reconstructed.tree, x, state)
end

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
function flat_dimension(d::ComposedDistributions.Uncertain)
    return flat_dimension(_wrapped(d))
end
function reconstruct(d::ComposedDistributions.Uncertain, x::AbstractVector)
    return only(reconstruct(_wrapped(d), x).components)
end
function extra_prior_state(d::ComposedDistributions.Uncertain)
    return extra_prior_state(_wrapped(d))
end
function extra_logprior(
        d::ComposedDistributions.Uncertain, reconstructed, x::AbstractVector,
        state
    )
    return extra_logprior(_wrapped(d), reconstructed, x, state)
end

# The centred-pooled rows depend only on `d`, not on `x`, so this walk runs
# once at `distribution_to_logdensity` construction rather than per
# evaluation.
function extra_prior_state(d::AbstractComposedDistribution)
    return ComposedDistributions.centred_pool_rows(d)
end

# The centred-pooled population term, `0.0` when `d` has no centred pooling.
function extra_logprior(
        d::AbstractComposedDistribution, ::Any,
        x::AbstractVector, state
    )
    isempty(state) && return 0.0
    nt = ComposedDistributions.unflatten(d, x)
    return ComposedDistributions.pool_centred_logprior(state, nt)
end

# A batch of step-keyed `NamedTuple` records is matched to `d`'s value-name
# layout by `ComposedDistributions.named_value_vector`, and that match is
# invariant across a fit because `reconstruct` only changes numeric fields. It
# is done once here, at `distribution_to_logdensity` construction, rather than
# on every `logpdf(d, ::NamedTuple)` call, where it heap-allocates a vector per
# record inside the gradient loop. The `Missing`-admitting element type is kept
# so the censored `logpdf` specialisation is still selected. Records keyed by
# event (or windowed, or with a follow-up time) have no step-keyed form, so
# they stay as given and `logpdf(d, record)` scores them.
function _prepare_default_loglik_data(
        d::Union{Sequential, Parallel}, data::AbstractVector{<:NamedTuple}
    )
    try
        return [
            ComposedDistributions.named_value_vector(d, record)
                for record in data
        ]
    catch
        return data
    end
end

end # module DistributionsInferenceComposedDistributionsExt
