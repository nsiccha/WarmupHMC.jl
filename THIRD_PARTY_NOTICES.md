# Third-party notices

WarmupHMC includes [the dual averaging source](src/texts/dual_averaging.jl)
from [ReactiveKernelMethods.jl](https://github.com/nsiccha/ReactiveKernelMethods.jl)
unchanged. Its header records the release and the digest of the body.
The [adaptive sampler](src/adaptive_stepsize.jl) averages proposed log steps.

The following notices accompany that source.

- [ReactiveKernelMethods.jl](LICENSES/ReactiveKernelMethods.txt) provides
  the Julia implementation under the MIT license.
- [DynamicHMC.jl](LICENSES/DynamicHMC.txt) supplies the MIT-licensed
  reference for dual averaging with proposed steps.
- [BlackJAX](LICENSES/BlackJAX.txt) provides the reference for the variant
  that averages steps already taken. ReactiveKernelMethods expresses this
  variant in Julia. The original is licensed under Apache 2.0.
