# The navigation, for `make.jl` and `lint.jl`.
pages = [
    "Start" => ["WarmupHMC" => "index.md"],
    "Guides" => [
        "Sampling" => "guides/sampling.md",
        "Checkpoints" => "guides/checkpoints.md",
        "Reparametrization" => "guides/reparametrization.md",
        "Changing targets" => "guides/changing-targets.md",
    ],
    "Examples" => [
        "Gaussian calibration" => "examples/gaussian.md",
        "Changing Gaussian target" => "examples/changing-target.md",
    ],
    "Reference" => [
        "Adaptive sampling" => "reference/sampling.md",
        "Streams and transitions" => "reference/streams.md",
        "Transformations" => "reference/transformations.md",
        "Compatibility" => "reference/compatibility.md",
    ],
]
