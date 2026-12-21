module WarmupHMCReactiveKernelsPPLExt

# Gradients written into the chain's own vectors (snag `warmuphmc-evalua-1b399db6`,
# decision `1ihetpn`). LogDensityProblems has only the owning
# `logdensity_and_gradient`, which returns a new vector because its caller may
# keep every result. ReactiveKernelsPPL's `sampler_value_and_gradient!(target, g, x)`
# writes into `g` instead and returns `(value, g)`; it answers `-Inf` with a NaN
# gradient where a numerical method cannot evaluate the model. A
# ReactiveKernelsPPL `SamplerQuery` implements it, and so does any target that
# forwards it, such as BayesianRegressionModels' `rk_logdensity_problem` (0.3.105
# and later). WarmupHMC's samplers then write each leapfrog gradient into a
# vector of the chain's `GradientPool` (src/kinetic_energy.jl), reused once no
# trajectory point needs it. Every other target keeps the owning call.

import WarmupHMC
import ReactiveKernelsPPL

"How a target with a `sampler_value_and_gradient!` method writes its gradient."
struct SamplerValueAndGradient end

# Decided once per chain, on the target under WarmupHMC's pass-through wrappers.
# ReactiveKernelsPPL defines the call for its own query types only, so a target
# without its own method keeps LogDensityProblems' owning call.
in_place_gradient_call(target) =
    hasmethod(ReactiveKernelsPPL.sampler_value_and_gradient!,
              Tuple{typeof(target),Vector{Float64},Vector{Float64}}) ?
        SamplerValueAndGradient() : nothing

WarmupHMC._call_in_place!(::SamplerValueAndGradient, gradient, target, x) =
    first(ReactiveKernelsPPL.sampler_value_and_gradient!(target, gradient, x))

end
