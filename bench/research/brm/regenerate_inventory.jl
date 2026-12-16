# Regenerate BRM's historical-inventory tables for the loaded BRM, outside its
# read-only package directory.
#
#   julia --startup-file=no --project=bench/research/brm \
#     bench/research/brm/regenerate_inventory.jl /path/to/inventory
#
# Then run the inventory runners with `BRMI_INVENTORY_DIR=/path/to/inventory`.
#
# BRM stopped tracking its generated inventory tables in `f3cdc39` (11 November
# 2026). This copies `research/historical_model_inventory` from the loaded BRM
# into the given directory and runs BRM's own producers there, in the order its
# README gives: `translate.jl`, `probe.jl --runtime` (one BridgeStan compile per
# unique ready program, most of the run's time) and `assemble.jl`.
#
# Their historical inputs cannot be produced again from public sources: the
# catalogue extraction reads a private Git object, and the receipts record
# timestamped retrievals. So they are taken as last tracked, from `f3cdc39`'s
# parent, each pinned by its sha256. The refresh/control scripts of BRM's README
# are not rerun; `assemble.jl` reads their tracked outputs.
#
# The directory gets `regeneration.json`, the receipt the runners check against
# the BRM they load (`provenance.jl`).

using BayesianRegressionModels, Dates, Downloads, JSON, SHA, StanBlocks

include(joinpath(@__DIR__, "provenance.jl"))

const BRM = BayesianRegressionModels
const HISTORICAL_COMMIT = "2404e8b8a1129bc0a93cd4907e7be5edff043f5a"
const HISTORICAL_INPUTS = [
    "historical_catalog.tsv" =>
        "b0faf7935bddd83c41a5a5e31c2de43a95f0e6bcc3a9c45894678807ec43c697",
    "family_audit.tsv" =>
        "4a60ccc4b1ab780c0ff31816125e501f8737d340a1cbc4e8c695eef1a413f217",
    "receipts/row_receipt_audit.tsv" =>
        "5268eb4a16cc97afea5cf6409f44f6023a59688f6bb1a703defba9fe04d403cb",
    "receipts/row_dataset_receipts.tsv" =>
        "1dde8f52eca1c722bb5a6688edf84027e637fba85212115b153fb1f4be3bc3ea",
]
const PRODUCERS = [["translate.jl"], ["probe.jl", "--runtime"], ["assemble.jl"]]

function fetch_input(dir, path, expected)
    url = "https://raw.githubusercontent.com/nsiccha/BayesianRegressionModels.jl/" *
          "$HISTORICAL_COMMIT/research/historical_model_inventory/$path"
    target = joinpath(dir, path)
    Downloads.download(url, target)
    actual = bytes2hex(open(sha256, target))
    actual == expected || error("$url has sha256 $actual, expected $expected")
    target
end

function regenerate(dir)
    # The producers run with `dir` as their working directory, so a relative
    # path would be resolved twice.
    dir = abspath(dir)
    source = joinpath(pkgdir_of(BRM), "research", "historical_model_inventory")
    isdir(source) || error("The loaded BRM has no $source")
    ispath(dir) && !isempty(readdir(dir)) && error("$dir exists and is not empty")
    brm, stanblocks = package_revision(BRM), package_revision(StanBlocks)
    mkpath(dirname(dir))
    # The package directory is read-only; its copies would be too.
    cp(source, dir; force=true)
    run(`chmod -R u+w $dir`)
    inputs = Dict(path => (fetch_input(dir, path, sha); sha) for (path, sha) in HISTORICAL_INPUTS)

    julia = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())`
    started = now()
    for args in PRODUCERS
        @info "running BRM's $(first(args))"
        run(Cmd(`$julia $(joinpath(dir, first(args))) $(args[2:end])`; dir))
    end

    receipt = Dict(
        "brm_sha" => brm.sha, "brm_tree_sha1" => brm.tree_sha1, "brm_source" => brm.source,
        "stanblocks_sha" => stanblocks.sha, "stanblocks_tree_sha1" => stanblocks.tree_sha1,
        "julia" => string(VERSION),
        "producers" => [join(args, " ") for args in PRODUCERS],
        "historical_inputs_commit" => HISTORICAL_COMMIT,
        "historical_inputs_sha256" => inputs,
        "tables_sha256" => Dict(t => bytes2hex(open(sha256, joinpath(dir, t)))
                                for t in INVENTORY_TABLES),
        "started_at" => string(started),
        "finished_at" => string(now()),
    )
    open(io -> JSON.print(io, receipt, 2), joinpath(dir, INVENTORY_RECEIPT), "w")
    @info "regenerated BRM inventory tables" dir brm=brm.sha
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) &&
    regenerate(length(ARGS) == 1 ? ARGS[1] :
               error("usage: regenerate_inventory.jl <empty or new directory>"))
