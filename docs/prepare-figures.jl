# Build inputs come from the locked packages. The copied adapter is a snapshot;
# never maintain a second figure lifecycle or AoV runtime in this repository.
using DocsFits
using AlgebraOfVega: write_vitepress_head

function prepare_figures(docs_dir=@__DIR__)
    site = joinpath(docs_dir, "src")
    DocsFits.vitepress_theme_install(joinpath(site, ".vitepress", "theme"))
    write_vitepress_head(joinpath(site, ".vitepress", "vega-runtime.mts"), joinpath(site, "public"))
end
