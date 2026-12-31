# The README fit of a `Gamma`, up to the point where an optimiser or a sampler
# takes over, and the readback of draws. Left out of coverage: it runs at
# precompile time only.
# COV_EXCL_START
@setup_workload begin
    delay = Distributions.Gamma(2.0, 1.0)
    prior = Distributions.Exponential(1.0)
    data = [1.5, 2.0, 3.2]
    @compile_workload begin
        template = uncertain(delay, :alpha => prior, :theta => prior)
        sprint(show, MIME"text/plain"(), priors(template))
        prob = to_logdensity(template, data)
        logdensity(prob, [2.0, 1.0])
        chain = _draw_columns(template, [2.0 2.1; 1.0 1.1])
        from_inference(template, chain, Distributions.mean)
    end
end
# COV_EXCL_STOP
