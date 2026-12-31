# What is printed as code, by `priors` or in an error, runs and means the same.

@testmodule Printed begin
    using Distributions, InferenceAdapters
    using InferenceAdapters: Cell, Level, _entries, priors, uncertain

    run_code(text) = Core.eval(Printed, Meta.parse(text))
    is_code(text) = !Meta.isexpr(
        Meta.parse(text; raise = false), (:error, :incomplete)
    )
    # Some laws compare by identity, and then what they hold is compared.
    same(a, b) = isequal(a, b)
    same(a::Distribution, b::Distribution) = a == b ||
        nameof(typeof(a)) === nameof(typeof(b)) &&
        all(fieldnames(typeof(a))) do name
        same(getfield(a, name), getfield(b, name))
    end

    lines_of(obj) =
        split(sprint(show, MIME("text/plain"), priors(obj)), "\n")
    # Each name with its setting, and each joint prior with its names.
    function settings_of(obj)
        p = priors(obj)
        return [
            [(e.path, e.setting) for e in _entries(p)];
            [(join(names, ", "), law) for (; names, law) in getfield(p, :joint)]
        ]
    end
    same_settings(a, b) = same_settings(settings_of(a), settings_of(b))
    function same_settings(a::Vector, b::Vector)
        length(a) == length(b) || return false
        return all(zip(a, b)) do ((name, setting), (other, another))
            string(name) == string(other) && same(setting, another)
        end
    end
    function read_back(obj, lines)
        block = Expr(:block, map(Meta.parse, lines)...)
        return Core.eval(
            Printed, :(InferenceAdapters.@uncertain $obj $block)
        )
    end

    row(name, value, support = (-Inf, Inf)) =
        (; name, value, prior = Normal(), support)

    # Terms of a formula, with their text as names.
    struct Terms{T}
        x::T
    end
    old, male = Level(:age, "old"), Level(:sex, "M")
    names = [
        (:intercept,), (old,), (Cell([old, male]),), ("Base.log(x)",),
        (:place, "log(x)"), (Cell(["log(x)", male]),), (Level(:year, 2020),),
        (Level(:day, :monday),), (:place, Level(:σ, "a \"b\" \$c")),
    ]
    InferenceAdapters.parameter_rows(t::Terms) = [row(:x, t.x)]
    InferenceAdapters.reconstruct_rows(::Terms, x::AbstractVector) =
        Terms(x)
    InferenceAdapters.value_paths(::Terms, _) = names
    terms = Terms(zeros(length(names)))

    # One value whose name is given.
    struct Named
        name::Symbol
    end
    InferenceAdapters.parameter_rows(n::Named) = [row(n.name, 0.0)]
    InferenceAdapters.reconstruct_rows(n::Named, ::AbstractVector) = n

    # Numbers that add up to one, in a vector or in each column.
    struct Shares{A}
        p::A
    end
    shares_row(s, prior) = (;
        name = :p, value = s.p, prior, support = (0.0, 1.0), together = true,
    )
    InferenceAdapters.parameter_rows(s::Shares) = [shares_row(s, nothing)]
    InferenceAdapters.estimated_rows(s::Shares) = parameter_rows(s)
    InferenceAdapters.named_rows(s::Shares) = [shares_row(s, s.p)]
    InferenceAdapters.model_priors(::Shares) = Symbol[]
    InferenceAdapters.reconstruct_rows(s::Shares, x::AbstractVector) =
        Shares(reshape(x, size(s.p)))

    export Named, Shares, is_code, lines_of, read_back, run_code, same,
        same_settings, settings_of, terms
end

@testitem "a printed prior is the same prior, or is not code" setup = [
    Printed,
] begin
    using Distributions
    using InferenceAdapters: _law_text
    using LinearAlgebra: I

    spread = [1.0 0.3; 0.3 0.5]
    short = Any[
        Normal(0.1, 1 / 3), Normal(1.0f0, 2.0f0), Exponential(0.5),
        LogNormal(1, 0.5), Uniform(-1, 1), Beta(2, 2), InverseGamma(2, 1),
        Poisson(3.0), Dirac(2.0), 2 * TDist(3) + 1,
        truncated(Normal(0, 0.3); lower = 0), truncated(TDist(3), -1, 2),
        censored(Normal(), 0, 1), censored(Gamma(); lower = 0.1),
        MixtureModel([Normal(), Normal(1, 2)], [0.3, 0.7]),
        OrderStatistic(Normal(), 5, 2),
        Dirichlet(ones(3)), Dirichlet(3, 1.0), Dirichlet(40, 1.0),
        MvNormal([1.0, 0.2], spread), MvNormal(spread),
        MvNormal(Float32.(spread)), MvNormal(zeros(2), I),
        MvNormal(zeros(40), 1.0), MvLogNormal(spread), MvTDist(3, spread),
        product_distribution(fill(Normal(), 3)),
        product_distribution(fill(Normal(), 2, 40)),
        product_distribution(fill(Beta(2, 2), 5, 2)),
        product_distribution(fill(Dirichlet(ones(5)), 2)),
        product_distribution(fill(Dirichlet(5, 1.0), 2)),
        LKJ(3, 1.0), LKJCholesky(3, 1.0), Wishart(3, spread),
    ]
    for law in short
        text = _law_text(law)
        @test is_code(text)
        @test same(run_code(text), law)
    end
    long = Any[
        MvNormal(collect(1.0:40), 1.0), Dirichlet(collect((1 / 3):0.1:4)),
        product_distribution([Gamma(1, 1), Beta(2, 2)]),
        product_distribution([Gamma(i, 1) for i in 1:20]),
        product_distribution([Gamma(i + j, 1) for i in 1:9, j in 1:2]),
    ]
    for law in long
        @test !is_code(_law_text(law))
    end
end

@testitem "the lines of `priors` go back in" setup = [Printed] begin
    using ComposedDistributions: compose
    using Distributions
    using InferenceAdapters: priors, uncertain

    law = LogNormal(1.0, 0.1)
    pair = MvLogNormal([1.0 0.3; 0.3 1.0])
    tree = compose((a = Gamma(2.0, 1.0), b = LogNormal(1.0, 0.5)))
    parts = (; delay = Gamma(2.0, 1.0), risk = terms, tree, seed = 10.0)
    flows(; rate, delay) = Normal(rate, 1.0)
    fitted = InferenceAdapters.@uncertain flows(
        rate ~ Normal(), delay = Gamma(2.0, 1.0)
    )
    columns = product_distribution(fill(Dirichlet(ones(3)), 2))
    changes = [
        Gamma(2.0, 1.0) => (:alpha => law,),
        Gamma(2.0, 1.0) => ([:alpha, :theta] => pair,),
        terms => (),
        terms => (:age => law, (:place, :σ) => 0.5),
        terms => ([:intercept, (:age, "old")] => pair,),
        Shares([0.2, 0.8]) => (:p => Dirichlet([2.0, 3.0]),),
        Shares(fill(1 / 3, 3, 2)) => (:p => columns,),
        tree => ((:b, :mu) => law, (:a, :alpha) => 3.0),
        tree => ([(:b, :mu), (:a, :alpha)] => pair,),
        parts => (:seed => law, (:delay, :alpha) => law),
        parts => ([(:delay, :alpha), (:delay, :theta)] => pair,),
        parts => ([(:risk, :intercept), (:risk, :age, "old")] => pair,),
        fitted => ([(:delay, :alpha), (:delay, :theta)] => pair,),
    ]
    for (obj, given) in changes
        want = isempty(given) ? obj : uncertain(obj, given...)
        lines = lines_of(want)
        @test all(is_code, lines)
        @test same_settings(read_back(obj, lines), want)
    end

    # Another prior for one line reaches that value alone.
    for obj in (terms, (; risk = terms, seed = 10.0))
        lines = lines_of(obj)
        for i in eachindex(terms.x)
            name = first(split(lines[i], " ~ "))
            changed = lines_of(read_back(obj, ["$name ~ $law"]))
            @test changed[i] == "$name ~ $law"
            @test deleteat!(changed, i) == deleteat!(copy(lines), i)
        end
    end

    # A name that is not code is an error, and never another value.
    for name in ("a b", "end", "log(x)", "a-b", "a & b", "b[1]", "a#b")
        obj = Named(Symbol(name))
        @test_throws Exception read_back(obj, lines_of(obj))
    end
end

@testitem "an object with a joint prior prints as code" setup = [
    Printed,
] begin
    using Distributions
    using InferenceAdapters: _as_written, uncertain

    pair = MvLogNormal([1.0 0.3; 0.3 1.0])
    delay = uncertain(Gamma(2.0, 1.0), [:alpha, :theta] => pair)
    @test same_settings(run_code(string(delay)), delay)
    names = [run_code(_as_written(path)) for path in Printed.names]
    for i in eachindex(names)[1:(end - 1)]
        both = uncertain(terms, names[[i, i + 1]] => pair)
        @test same_settings(run_code(string(both)), both)
    end
end

@testitem "the code that an error suggests runs" setup = [Printed] begin
    using Distributions
    using InferenceAdapters: @uncertain, Level, _law_text, to_logdensity,
        uncertain

    function suggested(f; after)
        err = try
            f()
        catch err
            err
        end
        text = sprint(showerror, err)
        found = match(Regex("$after `([^`]+)`"), text)
        @assert found !== nothing text
        return found[1]
    end
    law = LogNormal(0.0, 0.5)
    pair = MvLogNormal([1.0 0.3; 0.3 1.0])
    delay = Gamma(2.0, 1.0)
    parts = (; delay, risk = terms)
    # What the suggestion gives, and what was meant.
    known(obj, code) = settings_of(uncertain(obj, run_code(code)))
    chosen(obj, change) = settings_of(uncertain(obj, change))

    code = suggested(() -> uncertain(delay; alpha = law); after = "write")
    @test known(delay, code) == chosen(delay, :alpha => law)
    line = suggested(after = "Write") do
        @uncertain delay begin
            alpha = law
        end
    end
    @test settings_of(read_back(delay, [line])) == chosen(delay, :alpha => law)
    code = suggested(() -> uncertain(delay, pair); after = "as in")
    @test startswith(code, ":mu => ")
    @test same(last(run_code(code)), pair)

    path = suggested(after = "Write") do
        uncertain(parts, "delay.alpha" => law)
    end
    @test known(parts, "$path => $law") ==
        chosen(parts, (:delay, :alpha) => law)
    for name in ("log(x)", "a & b", "b[1]")
        obj = Named(Symbol(name))
        way = suggested(() -> read_back(obj, lines_of(obj)); after = "write")
        @test known(obj, "$way => $law") == chosen(obj, Symbol(name) => law)
    end
    path = suggested(after = "Write") do
        uncertain(terms, (:day, :monday) => law)
    end
    @test known(terms, "$path => $law") ==
        chosen(terms, Level(:day, :monday) => law)

    for p in ([0.2, 0.8], fill(1 / 3, 3, 2))
        such = suggested(after = "such as") do
            uncertain(Shares(p), :p => Normal())
        end
        @test size(run_code(such)) == size(p)
        @test last(only(chosen(Shares(p), :p => run_code(such)))) ==
            run_code(such)
    end
    code = suggested(after = "as in") do
        uncertain(parts, [(:delay, :alpha), (:risk, :intercept)] => pair)
    end
    given = replace(
        code, "mu" => "alpha", "sigma" => "theta", "law" => _law_text(pair)
    )
    @test same_settings(
        known(parts, given),
        chosen(parts, [(:delay, :alpha), (:delay, :theta)] => pair)
    )
    code = suggested(() -> uncertain(10.0); after = "write")
    @test settings_of(run_code(replace(code, "law" => "$law"))) ==
        chosen(10.0, law)
    code = suggested(() -> to_logdensity(delay, [1.0]); after = "with")
    @test settings_of(run_code(code)) == settings_of(uncertain(delay))
end
