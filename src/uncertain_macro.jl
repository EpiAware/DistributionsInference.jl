# `@uncertain`, which writes a call of `uncertain`. What a name means is settled
# there, and not here.

@doc "

Say which parameters are unknown, each with its prior, and which are known.

`name ~ prior` marks an unknown and `name = value` a known number.
There are two forms, and each writes a call of [`uncertain`](@ref).

- Where an object is built, among the arguments of a call:
  `@uncertain Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)`.
  It works in every call inside the expression, so also in a whole tree.
- For an object that is there already, with a block, which gives a changed copy.
  One line can go without the block, as in
  `@uncertain model.delay.sigma ~ Exponential(0.5)`.

A name in a block is written as in a formula: `week`, `age` for all its levels
and `age[\"Old\"]` for one, `age[\"Old\"] & sex[\"M\"]`, `log(x)`, and `place.σ`
for a parameter of a group.
What is in the brackets is ordinary code.
`(mu, sigma) ~ law` is a joint prior.
What is known is a number, so `mu = Normal()` is an error for a parameter.

# Arguments
- `x`: the object, or an expression that builds one.
- `block`: a line for each setting.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: @uncertain, priors

delay = @uncertain Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
model = @uncertain (; delay, seed = 10.0) begin
    delay.theta ~ Exponential(1.0)
    seed ~ LogNormal(2.0, 1.0)
end
priors(model)

# output

delay.alpha ~ LogNormal(0.7, 0.2)
delay.theta ~ Exponential(1.0)
seed ~ LogNormal(2.0, 1.0)
```

# See also
- [`uncertain`](@ref): the function.
- [`priors`](@ref): lists the result.
"
macro uncertain(x, block)
    Meta.isexpr(block, :block) ||
        error("@uncertain takes an object and a block, `begin ... end`")
    lines = filter(line -> !(line isa LineNumberNode), block.args)
    return esc(:($uncertain($x, $(map(_line_pair, lines)...))))
end
macro uncertain(x)
    # One line for a finished object, as in `model.delay.sigma ~ law`.
    if _is_tilde(x) && Meta.isexpr(x.args[2], :.)
        steps = _steps(x.args[2])
        object, path = first(steps), Base.tail(Tuple(steps))
        object isa QuoteNode && return esc(
            :($uncertain($(object.value), ($(path...),) => $(_mark_calls(x.args[3]))))
        )
    end
    _has_tilde(x) || error(
        "@uncertain: nothing is marked as unknown in `$x`. Write " *
            "`name ~ prior`, as in `Gamma(alpha ~ LogNormal(0, 1), theta = 1)`"
    )
    return esc(_mark_calls(x))
end

_is_tilde(ex) = Meta.isexpr(ex, :call, 3) && ex.args[1] === :~
_is_code(ex) = ex isa Expr && !(ex.head in (:quote, :macrocall))
_has_tilde(ex) = _is_code(ex) && (_is_tilde(ex) || any(_has_tilde, ex.args))

# Every call with a `~` among its arguments becomes a call of `uncertain`.
function _mark_calls(ex)
    _is_code(ex) || return ex
    _is_tilde(ex) &&
        error("@uncertain: `$ex` has to be inside a call or a block")
    marked = Expr(ex.head, map(_mark_argument, ex.args)...)
    ex.head === :call || return marked
    all_args = Any[]
    for a in ex.args[2:end]
        Meta.isexpr(a, :parameters) ? append!(all_args, a.args) :
            push!(all_args, a)
    end
    if !any(_is_tilde, all_args)
        only_named = !isempty(all_args) && all(a -> Meta.isexpr(a, :kw), all_args)
        only_named || return marked
        named = map(_mark_calls, all_args)
        return Expr(:call, _call, Expr(:parameters, named...), marked.args[1])
    end
    is_keyword(a) = Meta.isexpr(a, (:kw, :...))
    keywords = map(_mark_calls, filter(is_keyword, all_args))
    given = [
        _is_tilde(a) ? _line_pair(a) : _mark_calls(a)
            for a in all_args if !is_keyword(a)
    ]
    return Expr(
        :call, uncertain, Expr(:parameters, keywords...),
        _mark_calls(ex.args[1]), given...
    )
end
_mark_argument(ex) = _is_tilde(ex) ? ex : _mark_calls(ex)

function _line_pair(ex)
    _is_tilde(ex) &&
        return :($(_path_code(ex.args[2])) => $(_mark_calls(ex.args[3])))
    Meta.isexpr(ex, (:(=), :kw), 2) || error(
        "@uncertain: a line is `name ~ prior` or `name = value`; got `$ex`"
    )
    name, value = ex.args
    # `log(x) = 0` is read as a function, whose body is a block.
    Meta.isexpr(value, :block) && (value = last(value.args))
    # A delay that fills a place can have unknown parameters itself.
    return :($(_path_code(name)) => $_known($(_mark_calls(value))))
end

_path_code(ex) = Meta.isexpr(ex, :tuple) ?
    :(Any[$(map(_path_code, ex.args)...)]) : :(($(_steps(ex)...),))
_steps(ex) = Any[_step_code(ex)]
_steps(ex::QuoteNode) = _steps(ex.value)
function _steps(ex::Expr)
    Meta.isexpr(ex, :., 2) && return [_steps(ex.args[1]); _steps(ex.args[2])]
    # The brackets of `place.σ.region["North"]` belong to the last name.
    if Meta.isexpr(ex, :ref, 2) && Meta.isexpr(ex.args[1], :., 2)
        outer, name = ex.args[1].args
        name isa QuoteNode && (name = name.value)
        return [_steps(outer); _step_code(Expr(:ref, name, ex.args[2]))]
    end
    return Any[_step_code(ex)]
end
_step_code(name::Symbol) = QuoteNode(name)
_step_code(ex) = error("@uncertain: `$ex` is not a name")
function _step_code(ex::Expr)
    Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol &&
        return :($Level($(QuoteNode(ex.args[1])), $(ex.args[2])))
    _is_and(ex) && return :($Cell(Any[$(_factors(ex)...)]))
    Meta.isexpr(ex, :call) && return string(ex)
    return error("@uncertain: `$ex` is not a name")
end
_is_and(ex) = Meta.isexpr(ex, :call, 3) && ex.args[1] === :&
_factors(ex) = _is_and(ex) ?
    [_factors(ex.args[2]); _factors(ex.args[3])] : Any[_step_code(ex)]
