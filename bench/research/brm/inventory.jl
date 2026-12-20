# Shared inputs for the full high-K scan and the selected sampling benchmark.
include("provenance.jl")
record_helper(@__FILE__)
const DATA_CACHE = get(ENV, "BRMI_DATA_CACHE", joinpath(tempdir(), "brm-inventory-data"))
include("data.jl")

# Use the reader and escaping rules shipped with the loaded BRM. The directory
# supplied by BRMI_INVENTORY_DIR provides only data and its receipt.
module InventoryTSV
import BayesianRegressionModels
include(joinpath(pkgdir(BayesianRegressionModels), "research",
                 "historical_model_inventory", "gallery", "inventory_matrix.jl"))
end

# Read the underlying dictionaries so a missing required column still throws.
read_tsv(path) = [row.values for row in InventoryTSV.load_matrix(path)]

function unique_index(key, rows)
    index = Dict{String,eltype(rows)}()
    for row in rows
        k = key(row)
        haskey(index, k) && error("duplicate inventory row for $k")
        index[k] = row
    end
    index
end

const INVENTORY = inventory_tables(BRM)
const MATRIX_ROWS = read_tsv(INVENTORY.model_matrix)
const TRANSLATIONS = unique_index(
    r -> r["source"] * ":" * r["key"],
    filter(r -> r["variant"] == "inferred-family", read_tsv(INVENTORY.translations)))

# The preflight records this status for every candidate. Only the sampling
# runner enforces it and checks the corresponding translation and model body.
function matrix_issue(matrix)
    matrix["inferred_translation_status"] == "ready" || return "not ready"
    matrix["inferred_surface_support_class"] == "already-expressible-verbatim" ||
        return "not verbatim"
    matrix["inferred_capability_tier"] == "bridgestan-finite-density-gradient" ||
        return "no finite-gradient receipt"
    nothing
end

# A historical lme4/brms slope has an implicit intercept unless suppressed.
# BRM counts the literal terms, so (x | g) has widths two and one respectively.
function historical_width(terms)
    slopes = count(t -> !(t in ("0", "1", "-1")), terms)
    slopes + !any(t -> t in ("0", "-1"), terms)
end
generated_width(terms) = count(!=("0"), terms)

# Allow one nesting level in the terms for I(x^2) and protect(x^2). The
# preflight must count both | and ||, even for complex historical group names.
# The benchmark reconciles only group identifiers against the inventory.
const RE_BLOCK_PATTERN = r"\(([^()|]*(?:\([^()]*\)[^()|]*)*)\|(\|?)([^()]*)\)"

function effect_blocks(width, formula; identifiers_only=false)
    blocks = NamedTuple[]
    for m in eachmatch(RE_BLOCK_PATTERN, formula)
        lhs, second_bar, rhs = m.captures
        group = strip(rhs)
        identifiers_only && !occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", group) && continue
        terms = strip(lhs)
        k = width(filter(!isempty, strip.(split(terms, '+'))))
        push!(blocks, (; k, terms, group, correlated=isempty(second_bar)))
    end
    blocks
end

# Keep both arms in the conventional representation. BRM's automatic exact
# totals marginalize eligible intercepts, changing dimension and geometry for
# the non-centred arm. The preflight must probe the same representation.
inventory_stan_model(brmi, centered_groups=Symbol[]) =
    SBBRMI(brmi; mod=@__MODULE__, centered_groups, total_groups=())
