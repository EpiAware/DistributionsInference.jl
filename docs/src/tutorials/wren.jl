# # [Sampling with Wren](@id wren-sampling)
#
# This tutorial fits a delay to data by sampling, and gets a distribution back.
# [`to_wren`](@ref InferenceAdapters.to_wren) builds the model from the distribution, so there is no model to write.

using InferenceAdapters, Distributions, Random
using InferenceAdapters: @uncertain, from_inference, priors, to_wren
using Wren, ForwardDiff
using Wren: @addloglikelihood, @wren
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
# ## Choose what to estimate
#
# [`@uncertain`](@ref InferenceAdapters.@uncertain) gives a prior with `~`, and a parameter with a prior is estimated.
# With `=` it would be a known value.

template = @uncertain Weibull(
    alpha ~ LogNormal(0.5, 0.5), theta ~ LogNormal(1.5, 0.5)
)
priors(template)

# ## Sample
#
# The data are 100 delays with a shape of 2 and a scale of 4.

delays = rand(Xoshiro(1), Weibull(2.0, 4.0), 100)

model = to_wren(template, delays)
chain = Wren.nuts(
    Xoshiro(1), model, 500, 1;
    adtype = Wren.AutoForwardDiff(), init = Xoshiro(1), progress = false
);

# `init = Xoshiro(1)` draws each chain's start from the priors until it finds one that the data allow.
# The first fit in a session compiles the gradient, which took 9 seconds here with ForwardDiff and 32 with Enzyme, the default.
# A second fit took a tenth of a second with either.
# For few parameters ForwardDiff is the quicker start, and for many Enzyme is faster at every step.
#
# The chain holds a parameter for each one estimated, here `θ.alpha` and `θ.theta`.

# ## Get distributions back
#
# [`from_inference`](@ref InferenceAdapters.from_inference) turns the chain into a distribution.
# With `each = true` it gives one for each draw, so the uncertainty can be plotted.

fits = from_inference(template, chain; each = true)

ts = collect(0.0:0.1:12.0)
at = [pdf.(fit, t) for t in ts, fit in fits]
band = (
    t = ts, lower = [quantile(row, 0.05) for row in eachrow(at)],
    upper = [quantile(row, 0.95) for row in eachrow(at)],
)
truth = (t = ts, density = pdf.(Weibull(2.0, 4.0), ts))
draw(
    data((; delays)) * mapping(:delays) *
        histogram(; bins = 0:1:12, normalization = :pdf) *
        visual(color = (:grey, 0.4)) +
        data(band) * mapping(:t, :lower, :upper) *
        visual(Band, color = (:steelblue, 0.5)) +
        data(truth) * mapping(:t, :density) *
        visual(Lines, linestyle = :dash);
    axis = (xlabel = "Delay (days)", ylabel = "Density")
)

# The band holds 90% of the fitted densities, and the dashed line is the distribution the data came from.
#
# A single summary of the draws gives a single distribution.

from_inference(template, chain, mean)

# ## Use one fit as the prior of another
#
# [`to_parameter_distribution`](@ref InferenceAdapters.to_parameter_distribution) gives the fitted parameters as one distribution, which keeps the correlation between them.
# [`uncertain`](@ref InferenceAdapters.uncertain) takes it as the prior of the parameters it names.

using Bijectors
using InferenceAdapters: to_parameter_distribution, uncertain

learned = to_parameter_distribution(template, chain)
updated = uncertain(template, learned)

# A second fit then starts from what the first one learned, without its data.

more_delays = rand(Xoshiro(3), Weibull(2.0, 4.0), 50)
updated_chain = Wren.nuts(
    Xoshiro(1), to_wren(updated, more_delays), 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
from_inference(updated, updated_chain, mean)

# The answer is close to a fit of both sets of delays together, as long as the first fit is close to a normal distribution on the unconstrained scale.
# For a group of effects fitted in the non-centred form it is not, and the result is too narrow, most of all for the spread of the group.
# Fit the centred form to pass a result on.

# ## Use your own likelihood
#
# `loglik` takes a function of the distribution and the data.
# Here each delay comes with the number of people who had it.

counts = [(1.5, 12.0), (2.0, 30.0), (3.2, 8.0), (1.8, 21.0), (2.6, 15.0)]
counted(d, records) = sum(n * logpdf(d, y) for (y, n) in records)

counted_chain = Wren.nuts(
    Xoshiro(1), to_wren(template, counts; loglik = counted), 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
)
from_inference(template, counted_chain, mean)

# ## Use it inside a larger model
#
# With no data, `to_wren` gives a part of a larger model.
# It draws the parameters from their priors and returns the distribution, for the model to use as it likes.
# Here two groups have delays of their own, and share a chance of being reported.

@wren function two_groups(part, ys, zs, reported, total)
    first_law = young ~ part
    second_law = old ~ part
    share ~ Beta(2.0, 2.0)
    @addloglikelihood sum(logpdf.(first_law, ys))
    @addloglikelihood sum(logpdf.(second_law, zs))
    @addloglikelihood logpdf(Binomial(total, share), reported)
end

older = rand(Xoshiro(2), Weibull(2.0, 8.0), 100)
larger_chain = Wren.nuts(
    Xoshiro(1), two_groups(to_wren(template), delays, older, 70, 100), 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
);

# `prefix` is the name of the part to read back.

from_inference(template, larger_chain, mean; prefix = :young)

#

from_inference(template, larger_chain, mean; prefix = :old)

# ## Why does my fit stop before it starts?
#
# Without `init`, Wren starts each chain from a single draw of the priors.
# A parameter without a prior of its own starts near its value in the template.
# If the data are impossible there, such as a delay longer than the longest one allowed, the fit stops with "Starting point has non-finite density".
# Pass `init = Xoshiro(1)`, which tries up to 100 draws for each chain.
#
# To choose the start yourself, give the value of every parameter:

start = Wren.@vnt begin
    θ.alpha := 1.8
    θ.theta := 4.5
end
own_start = Wren.nuts(
    Xoshiro(1), model, 100, 1;
    adtype = Wren.AutoForwardDiff(), init = start, progress = false
);

# A fit also stops, at its start or later, if your likelihood builds a distribution that refuses its parameters.
# A sampler tries extreme values, and the probability of a `NegativeBinomial` with a very large mean rounds to 0, which is an error.
# `NegativeBinomial(r, p; check_args = false)` gives a density of 0 there, and the sampler moves on.

# ## Next
#
# - [Fitting a composed distribution](@ref composed-distributions) fits a pathway of several delays.
# - [Fitting a custom distribution](@ref custom-distribution) shows how to fit a type of your own.
