# [LoweredDistributions extension](@id extension-lowered-distributions)

`DistributionsInferenceLoweredDistributionsExt` is loaded automatically when LoweredDistributions is available alongside DistributionsInference.
It makes lowered phase-type families fittable through their rates.
This covers `ErlangChain`, `Coxian`, `CTMC`, `PhaseType` and `PhaseTypeDist`.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(DistributionsInference, :DistributionsInferenceLoweredDistributionsExt)]
```
