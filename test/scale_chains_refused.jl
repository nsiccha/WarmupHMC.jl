# `true` where WarmupHMC refuses a MarkovChain with scale-dependent controls: the
# Enzyme of this environment lacks the repair `boxed_constant_argument_slot`, as
# registered releases do, on any Julia. Test items that
# build such a chain are skipped there (`skip=include("scale_chains_refused.jl")`).
# A file, not a `@testmodule`: the runner evaluates `skip` before any setup.
import WarmupHMC, Enzyme
using DifferentiationInterface: AutoEnzyme
!isnothing(WarmupHMC._unsafe_scale_dependent_chains(AutoEnzyme()))
