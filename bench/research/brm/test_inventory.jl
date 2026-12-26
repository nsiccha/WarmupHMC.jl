# julia --startup-file=no --project=bench/research/brm bench/research/brm/test_inventory.jl
# Standalone, with tiny local tables. No data downloads or Stan compilation.
using Test, JSON, SHA
using DifferentiationInterface: AutoEnzyme

const DIR = mktempdir()
ENV["BRMI_INVENTORY_DIR"] = ENV["BRMI_DATA_CACHE"] = ENV["BRM_DATA_CACHE"] = DIR
ENV["BRMI_HIGH_K_OUT"] = joinpath(DIR, "high_k.json")

const BODY = "loc ~ 1 + x + (x | g)\nlog(sigma) ~ 1\ny .~ Normal.(loc, sigma)"
const VERBATIM = "already-expressible-verbatim"
const FINITE = "bridgestan-finite-density-gradient"
const ESCAPED = replace(BODY, "\n" => "\\n")
write(joinpath(DIR, "translations.tsv"), """
source	key	variant	translation_status	surface_support_class	current_brm_body	group_columns
demo	small	other	ready	$VERBATIM	ignored	g
demo	small	inferred-family	ready	$VERBATIM	$ESCAPED	g
demo	historical	inferred-family	blocked	gap		g
demo	generated	inferred-family	ready	$VERBATIM	(1 + x + z | g)	g
""")
write(joinpath(DIR, "model_matrix.tsv"), """
row_key	formula_claim	inferred_translation_status	inferred_surface_support_class	inferred_capability_tier	inferred_current_brm_body	dataset_claim	dataset_receipt_urls
demo:small	(x | g)	ready	$VERBATIM	$FINITE	$ESCAPED	local	synthetic
demo:historical	(x + I(x^2) || g:h)	blocked	gap	none		local	synthetic
demo:generated	(0 + x | g)	ready	$VERBATIM	none	(1 + x + z | g)	local	synthetic
""")

module Sampling
include("../run_brm_inventory_benchmark.jl")
end
module Preflight
include("../run_brm_high_k_preflight.jl")
end
module Catalogue
include("../run_brm_catalogue_benchmark.jl")
end

@testset "Adaptive centering uses the default Enzyme backend" begin
    @test Sampling.AD_BACKEND === AutoEnzyme()
    @test Catalogue.AD_BACKEND === AutoEnzyme()
end

function first_operation(row, groups)
    data = (; y=sin.(1:12), x=Float64.(1:12), g=repeat(1:3; inner=4))
    model = Sampling.materialize(row, data; centered_groups=groups)
    Sampling.brm_execute(model.descriptor, :transpile)
end

@testset "Inventory lookup and first lowering" begin
    spec(key) = (; source="demo", key)
    row, matrix = Sampling.inventory_row(spec("small"))
    @test row["current_brm_body"] == BODY
    @test_throws KeyError Sampling.inventory_row(spec("missing"))
    @test_throws ErrorException Sampling.inventory_row(spec("historical"))
    @test_throws ErrorException Sampling.inventory_row(spec("generated"))
    @test_throws ErrorException Sampling.unique_index(r -> r["key"], [row, row])
    noncentered = first_operation(row, Symbol[])
    centered = first_operation(row, [:g])
    @test occursin("parameters", noncentered)
    @test occursin("parameters", centered)
    @test noncentered != centered
    matrix["inferred_current_brm_body"] = "other"
    @test_throws ErrorException Sampling.inventory_row(spec("small"))

    path = joinpath(DIR, "invalid.tsv")
    for contents in ("a\tb\n1\n", "a\ta\n1\t2\n")
        write(path, contents)
        @test_throws ArgumentError Sampling.read_tsv(path)
    end
end

@testset "Full scan retains both width conventions and blocked cards" begin
    blocks = Sampling.effect_blocks(Sampling.generated_width,
        "(1 | g) + (0 + x || h) + (x | g:h)"; identifiers_only=true)
    @test [(b.k, b.group, b.correlated) for b in blocks] == [(1, "g", true), (1, "h", false)]
    @test JSON.parse(JSON.json(blocks))[2]["correlated"] == false
    Preflight.main()
    result = JSON.parsefile(Preflight.OUT)
    @test result["config"]["n_cards_scanned"] == 3
    a, b = result["candidates"]
    @test (a["historical_max_k"], a["generated_max_k"]) == (3, 0)
    @test (b["historical_max_k"], b["generated_max_k"]) == (1, 3)
    @test all(c -> !c["publishable_by_main_runner"], (a, b))
    @test all(c -> c["reached"] == "no-real-data-adapter", (a, b))
    @test result["config"]["helper_sha256"]["inventory.jl"] ==
          bytes2hex(open(sha256, joinpath(@__DIR__, "inventory.jl")))
end

@testset "Shared data and catalogue response scaling" begin
    write(joinpath(DIR, "sleepstudy.csv"), "Reaction,Days,Subject\n250,0,b\n300,1,a\n270,0,b\n")
    raw = Catalogue.rd("sleepstudy")
    cards = filter(s -> s.dataset == "sleepstudy", Sampling.SPECS)
    @test length(cards) == 2
    _, scaled = only(s for s in Catalogue.SPECS if s.key == "sleepstudy").make()
    @test scaled == (; Reaction=[2.5, 3.0, 2.7], Days=[0., 1., 0.], Subject=[2, 1, 2])
    for spec in cards
        data = spec.adapt(raw)
        @test data.Reaction == raw.Reaction == [250, 300, 270]
        @test data.Days == scaled.Days && data.Subject == scaled.Subject
    end
    write(joinpath(DIR, "radon.csv"), "log_radon,floor,county_code\n0.4,0,9\n0.6,1,7\n")
    floor, slope = [last(s.make()) for s in Catalogue.SPECS if s.dataset == "radon"]
    @test floor == slope == (; log_radon=[0.4, 0.6], floor=[0., 1.], county=[2, 1])
    @test floor.county !== slope.county
end

@testset "Data cache and shared diagnostics" begin
    @test Catalogue.dense_int(["b", "a", "b"]) == [2, 1, 2]
    path = joinpath(DIR, "sample.csv")
    write(path, "x\n1\n")
    digest = bytes2hex(open(sha256, path))
    @test Sampling.cached_download("sample.csv", ""; expected_sha256=digest) == path
    @test_throws ErrorException Sampling.cached_download("sample.csv", ""; expected_sha256="bad")
    @test Catalogue.finite_min([NaN, 4.0, Inf, 2.0]) == (2.0, 2)
    @test isempty(Sampling.ess_vec(ones(2, 5)))
    @test all(isfinite, Sampling.ess_vec(reshape(sin.(1:200), 2, 100)))
    @test isnothing(Preflight.sanitize(NaN))
end
