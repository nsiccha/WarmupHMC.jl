module WarmupHMCWeb

using HTMXObjects
using DynamicObjects
using Treebars
import PosteriorDB
using WarmupHMC
using LogDensityProblems
using MCMCDiagnosticTools
using Statistics
using BridgeStan, StanLogDensityProblems, JSON
using DifferentiationInterface
import Enzyme
using Random
using LinearAlgebra
using PrecompileTools: @setup_workload, @compile_workload

include("posteriordb_reparametrizations.jl")

"""
    reparam_backend() -> AutoEnzyme

The AD backend of the dashboard's reparametrized sampling: a bare `AutoEnzyme()`,
the backend the `ReparametrizedProblem` docstring recommends.

The dashboard serves requests on several threads, so a gradient can run while
another thread allocates. It therefore first requires the Enzyme repairs that keep
reverse gradients sound beside other threads and first derivative compiles free of
deadlocks (`concurrent_gc_safepoints`, `concurrent_compile`; enzyme-use, "Reverse
gradients beside other threads"). They are on Enzyme's `dogfood` line, which
`web/app/Project.toml` pins; registered Enzyme lacks them and is refused here.
"""
function reparam_backend()
    isdefined(Enzyme, :require_dogfood_repairs) || error(
        "The WarmupHMC dashboard takes Enzyme gradients beside other threads and needs " *
        "Enzyme's dogfood line (https://github.com/nsiccha/Enzyme.jl, branch `dogfood`, " *
        "pinned in web/app/Project.toml). This Enzyme $(pkgversion(Enzyme)), loaded from " *
        "$(pkgdir(Enzyme)), has no dogfood repair checks.")
    Enzyme.require_dogfood_repairs(:concurrent_gc_safepoints, :concurrent_compile;
        requester = "the WarmupHMC dashboard's reparametrized sampling")
    AutoEnzyme()
end

"""
    value_status(m) -> :ready, :failed or :unstarted

How the `value` of a method `m` (`compile`, `sample`, ...) stands: computed, in
memory or on disk; failed at its last run; or not run, a run in progress included.

A failed computation leaves no file, so `@cache_status` reads it as `:unstarted`.
DynamicObjects keeps the error in memory, where `materialization_state` finds it.
It lasts until the next run or a restart of the app.
"""
function value_status(m)
    state = materialization_state(m, :value)
    state in (:ready, :stored) ? :ready :
        # `:stored_partial` is an empty file, left by a run that was cut off.
        state in (:failed, :stored_partial) ? :failed : :unstarted
end

"""
    drop_statuses!(p)

Drop the posterior `p`'s memoized statuses and everything rendered from them:
`result` with what renders from it, and the reparam section, which reads its own
status. The sampler values themselves are kept, so another method's run still in
flight stores its result. The sort key `any_cached` is kept too: the row updates
where it is instead of jumping away from the reader, and the next page load
re-reads it (`index`).
"""
function drop_statuses!(p)
    DynamicObjects.clear_cache!(p, :result)
    DynamicObjects.clear_cache!(p.reparam, :section)
end

"""
    run_method!(p, method)

Compute `method`'s result for the posterior `p`, again if its last run failed.
"""
run_method!(p, method) = try
    p.result(method).force!()
finally
    drop_statuses!(p)
end

"""
    clear_method!(p, method)

Remove `method`'s result for the posterior `p`, from memory and from disk.
"""
clear_method!(p, method) = try
    p.result(method).clear!()
finally
    drop_statuses!(p)
end

"""
    run_failure(name, method, uid)

What the page shows for a failed request about `method` of the posterior `name`:
the id under which HTMXObjects logged the error.
"""
run_failure(name, method, uid) = h.article(
    h.header("Something went wrong with $method of $name"),
    h.p("Error ID: ", h.code(uid)); aria_invalid="true")

include(joinpath(@__DIR__, "..", "..", "bench", "research", "evidence_semantics.jl"))
const BenchmarkEvidence = WarmupHMCBenchmarkEvidence


# ============================================================
# Benchmark evidence — one JSON, one renderer, two presentations
# ============================================================
#
# The benchmark drivers under `bench/research/` write JSON into
# `bench/research/results/`. This app projects the shared semantic value defined
# in `bench/research/evidence_semantics.jl`; no evidence table is retyped.
#
# Adding evidence is therefore a one-file act: drop a JSON in, and it
# appears in the app with no change here. Everything below
# is deliberately schema-agnostic for that reason — see `benchmark_load`.

benchmark_results_dir() = BenchmarkEvidence.results_dir()

"""
    benchmark_key(relpath) -> String
    benchmark_path(key)    -> String

Round-trip a results file between its path under [`benchmark_results_dir`](@ref)
and its route segment. Results live one directory deep (`after/runs.json`), so
the separator is flattened to `~` — unreserved in RFC 3986, and absent from
every driver-emitted name (which use `-` and `_`).
"""
benchmark_key(relpath) = replace(replace(relpath, ".json" => ""), '/' => '~')
benchmark_path(key) = BenchmarkEvidence.benchmark_path(key)

"""
    benchmark_keys() -> Vector{String}

Every results JSON currently on disk, sorted. Recomputed on each call rather
than cached: the drivers write here while the app is running, and a stale
listing would silently omit fresh evidence. Returns empty if the directory is
absent (the package is usable without a docs checkout).
"""
benchmark_keys() = BenchmarkEvidence.benchmark_keys()

"""
    benchmark_table(rows) -> NamedTuple of vectors

Turn a JSON array of row objects into a Tables.jl-compatible table for
[`render_table`](@ref). Columns are the union over all rows — a driver that
adds a field mid-series still renders, with `""` where the field is absent —
ordered by `BENCHMARK_COLUMN_ORDER` then alphabetically.
"""
benchmark_table(rows) = BenchmarkEvidence.benchmark_table(rows)

"""
    benchmark_semantic(key) -> SemanticSection
    benchmark_index_semantic(link) -> SemanticSection

Build the evidence presentation ONCE, as HTMXObjects semantic nodes, so the app
and the documentation render the same value rather than two implementations of
the same table.

This is what makes the docs independent of the static-HTML recorder. A semantic
node carries peer HTML, Markdown and plain-text projections; `bench/evidence.jl`
asks the same semantic tree for Markdown at build time. The docs get real
markdown tables — searchable, diffable, and styled by VitePress — instead of an
`htmxo-embed` div loading a recorded fragment through a Vite proxy.

That matters beyond tidiness: `record!` cannot currently record a parameterised
route at all (every key collapses into one file named after the stringified
route descriptor — HTMXObjects snag `record-cannot-re-15d1af12`), which is also
why `docs/src/gallery.md`'s per-posterior recordings have never worked. Going
through the markdown projection needs none of that machinery.

`link` maps a results key to whatever a link should point at in the current
medium — a mounted route in the app, a relative markdown path in the docs.
"""
benchmark_semantic(key; max_rows=nothing) =
    BenchmarkEvidence.benchmark_semantic(key; max_rows)

benchmark_index_semantic(link=nothing) =
    BenchmarkEvidence.benchmark_index_semantic(link)

"""
    benchmark_load(key) -> (; provenance, tables)

Read one results JSON and split it into scalar provenance and named row tables.

Both shapes the drivers emit are handled without naming either: a bare array of
rows (`after/gradient_overhead.json`), and an object carrying scalar provenance
alongside one or more arrays of rows (`rows`, `runs`, `captures`). The rule is
structural — an array-of-objects field is a table, an object-valued field
contributes its entries to provenance, every other field is provenance — so a
new driver needs no change here. That is the point: this renderer must not become
a second place where a result's schema is written down.

The object rule is what lets a harness keep its metadata under `config` (the
preferred shape, since one copy of
`warmuphmc_sha` cannot disagree with a duplicate of itself) render identically to
the older flat shape, instead of collapsing into one mashed `k=v k=v` cell with
the SHA unreachable. The nested entry wins a name collision. It is stated as a rule about objects rather than about `config`, so
it holds for whatever the next harness calls its grouping.
"""
benchmark_load(key) = BenchmarkEvidence.benchmark_load(key)


# --- Web app ---

# ============================================================
# AppData — the global singleton holding all data + per-(model, method)
# computations. Long-running ops (Stan compile, MCMC sampling) live here
# so their per-key disk-cached results survive across per-request
# AppContext instances. `cache_type=:parallel` so the in-memory IP cache
# also dedupes concurrent requests for the same key.
# ============================================================

@dynamicstruct struct WhmcAppData

    __cache_path__ = get(
        ENV,
        "WHMC_CACHE_DIR",
        joinpath(dirname(dirname(@__DIR__)), "web", "cache"),
    )

    pdb = PosteriorDB.database()

    @cached posterior_names = sort([
        Symbol(name) for name in PosteriorDB.posterior_names(pdb)
        # `implementation(model, "stan")` is a lookup, not a predicate: it
        # throws `KeyError` for a model without Stan code. The catalog exposes
        # the supported predicate through `implementation_names`.
        if "stan" in PosteriorDB.implementation_names(
            PosteriorDB.model(PosteriorDB.posterior(pdb, name)),
        )
    ])

    # === Recording (mirrors AlgebraOfVegaGallery §2b canonical form) ===
    # Holding these on the cached AppData (rather than inline in the
    # `@include record_gallery`) keeps the canonical AoV/htmxo-gallery
    # shape and lets the path list be reused / inspected from outside the
    # AppContext (e.g. from `record!` directly, or from a docs script).
    recording_dir   = joinpath(dirname(dirname(@__DIR__)), "docs", "src", "public", "live-whmc")
    recording_base  = get(ENV, "RECORD_BASE_PREFIX", "/WarmupHMC.jl/dev/live-whmc")
    static_recording = get(ENV, "WHMC_STATIC_RECORDING", "") == "1"
    recording_paths = vcat(
        ["/", "/gallery"],
        ["/posteriors/$name" for name in posterior_names],
        ["/benchmarks"],
        # Enumerated from disk, not listed by hand: a benchmark driver that
        # writes a new results JSON gets recorded into the docs without anyone
        # editing this file. See the benchmark-evidence block at the top.
        ["/benchmark/$key" for key in benchmark_keys()],
    )

    @struct posterior(name::Symbol) = begin
        seed     = 42
        n_draws  = 100

        # `name` is a Symbol so it survives `cache_segment`'s `maybehash` as a
        # readable directory name. PosteriorDB still wants a String; convert
        # once here and reuse the underlying handle for everything below.
        pdb_posterior = PosteriorDB.posterior(pdb, String(name))
        problem = StanLogDensityProblems.StanProblem(
            PosteriorDB.path(PosteriorDB.implementation(PosteriorDB.model(pdb_posterior), "stan")),
            PosteriorDB.load(PosteriorDB.dataset(pdb_posterior), String);
            nan_on_error=true, make_args=["STAN_THREADS=TRUE"], warn=false)
        dimension = LogDensityProblems.dimension(problem)

        # === Per-method DOs ===

        @struct compile = begin
            label = "Compiles"
            @cached value = begin
                t0 = time()
                LogDensityProblems.dimension(problem)
                (elapsed = time() - t0,)
            end
            (; elapsed) = value
        end

        @struct sample = begin
            label = "WarmupHMC"
            rng   = Xoshiro(seed)
            @cached v"1" value = WarmupHMC.count_and_time(problem) do cp
                adaptive_warmup_mcmc(rng, cp; n_draws)
            end
            (; elapsed, n_evaluations) = value
            # `result` is renamed on the way in: `posterior` already has an indexed
            # `result(method)` property, and an inline `@struct` child sees its parent's
            # scope, so a bare `result` here would redefine it.
            sampler_result = value.result
            draws       = sampler_result.posterior_position
            n_divergent = sampler_result.n_divergent_samples
        end

        @struct dynamichmc = begin
            label = "DynamicHMC"
            rng   = Xoshiro(seed)
            @cached v"1" value = WarmupHMC.count_and_time(problem) do cp
                WarmupHMC.DynamicHMC.mcmc_with_warmup(rng, cp, n_draws;
                    reporter = WarmupHMC.DynamicHMC.NoProgressReport())
            end
            (; elapsed, n_evaluations) = value
            # `result` is renamed on the way in: `posterior` already has an indexed
            # `result(method)` property, and an inline `@struct` child sees its parent's
            # scope, so a bare `result` here would redefine it.
            sampler_result = value.result
            draws       = sampler_result.posterior_matrix
            n_divergent = count(s -> WarmupHMC.DynamicHMC.is_divergent(s.termination),
                                sampler_result.tree_statistics)
        end

        @struct reparam = begin
            label = "Reparam"
            rng   = Xoshiro(seed)

            # Delegate to the richer per-posterior reparametrization table in
            # posteriordb_reparametrizations.jl. The function takes a String
            # posterior name, the dimension, and the loaded Stan JSON data.
            # It always returns an IndexedReparametrization (empty for unknown
            # posteriors, non-empty when a spec exists). The dimension is passed
            # as a function: it builds the Stan model, which may fail, and the
            # detail must open without it.
            spec = reparametrization(String(name), () -> dimension,
                                     PosteriorDB.load(PosteriorDB.dataset(pdb_posterior)))
            no_spec = isempty(spec.pairs)

            # v"2": results cached before v"2" were sampled with ForwardDiff
            # gradients. v"3" stores the adapted centering.
            @cached v"3" value = begin
                rp   = ReparametrizedProblem(spec, problem, reparam_backend())
                init = WarmupHMC.initialize_mcmc(problem, missing; rng, progress=nothing)
                timed = WarmupHMC.count_and_time(rp) do cp
                    adaptive_warmup_mcmc(rng, cp; n_draws, init)
                end
                # Sampling adapts `spec` in place. A restarted app reads the draws
                # from disk but rebuilds `spec` with its starting centering.
                (; timed..., centering=[(idx, v.source.c) for (idx, v) in spec.pairs])
            end
            (; elapsed, n_evaluations, centering) = value
            # `result` is renamed on the way in: `posterior` already has an indexed
            # `result(method)` property, and an inline `@struct` child sees its parent's
            # scope, so a bare `result` here would redefine it.
            sampler_result = value.result
            draws       = sampler_result.posterior_position
            n_divergent = sampler_result.n_divergent_samples

            # Reparam-specific composed card: result html + centering line,
            # or a run link when there is no result, or "" when no spec exists.
            # The run answers with this section alone, so it replaces only
            # this section, not the detail around it. `uid` is the id of the
            # error that the answered run failed with.
            # A failed run is shown even without a spec, so that its request
            # never gets an empty answer.
            section(root, uid=nothing) = if value_status(__self__) != :failed && no_spec
                ""
            elseif value_status(__self__) != :ready
                # Nothing here may read `value`: a failed one would run again.
                failed = value_status(__self__) == :failed
                h.section(
                    h.p(h.strong("Reparam: "),
                        failed ? status_badge(:failed; label="FAIL") : "", " ",
                        h.a(failed ? "Run again" : "Run"; href="#",
                            hx_post=root/"posteriors/$name/result/reparam/run",
                            hx_target="closest section", hx_swap="outerHTML")),
                    isnothing(uid) ? "" : run_failure(name, :reparam, uid))
            else
                centering_info = !isempty(centering) ?
                    h.p(h.strong("Final centering: "),
                        join(["[$idx] = $(round(c; digits=3))" for (idx, c) in centering[1:min(8,end)]], ", "),
                        length(centering) > 8 ? ", ..." : "") : ""
                h.section(__parent__.result(:reparam).card(root), centering_info)
            end
        end

        # === Rendering ===

        @struct result(method::Symbol) = begin
            m      = getproperty(__parent__, method)
            status = value_status(m)
            label  = m.label
            run_url(root) = root/"posteriors/$name/result/$method/run"

            # The draws carry the dimension. `dimension` would build the Stan
            # model, which the table's summary cells must never need.
            ess_vals      = MCMCDiagnosticTools.ess(reshape(m.draws', (:, 1, size(m.draws, 1))))
            median_ess    = median(ess_vals)
            min_ess       = minimum(ess_vals)
            elapsed       = m.elapsed
            n_divergent   = m.n_divergent
            n_evaluations = m.n_evaluations

            # Encodes status into the cell text directly so the per-sampler
            # status column can be dropped: number on success, "FAIL" on
            # failure, "-" when unstarted.
            formatted(name::Symbol; digits=1, suffix="") =
                status == :ready   ? "$(round(getproperty(__self__, name); digits))$suffix" :
                status == :failed  ? "FAIL" : "-"

            # A cell that has not passed holds a run link. A link is a control
            # of the row's own, so clicking it runs this method instead of
            # toggling the row's detail. The run answers with the row's update
            # (`posterior_table` with `update_rows`), which replaces the row
            # in place and reloads its detail if open. The link targets its
            # row, which `posterior_table` marks live: during a slow run the
            # row keeps its cells, and the progress shows in a row of its own
            # below the row's detail until the update lands. The batch runner
            # (search Enter handler) clicks the same links, found through
            # `td[data-status]:not([data-status="success"]) a[hx-post]`.
            run_cell(text, root, data_status) = h.td(
                h.a(text; href="#", hx_post=run_url(root), hx_target="closest tr");
                data_status)

            # Compile-status cell (PASS/FAIL/-) for the "Compiles" column.
            status_cell(root) =
                status == :ready   ? h.td("PASS"; data_status="success") :
                status == :failed  ? run_cell("FAIL", root, "error") :
                                     run_cell("-", root, "muted")

            # Per-sampler metric cell: the value once ready, else a run link.
            metric_cell(text, root) =
                status == :ready   ? h.td(text) :
                status == :failed  ? run_cell(text, root, "error") :
                                     run_cell(text, root, "muted")

            # The 3 metric cells (min ESS, # grad, time) for a sampler row.
            metric_cells(root) = (
                metric_cell(formatted(:min_ess), root),
                metric_cell(formatted(:n_evaluations; digits=0), root),
                metric_cell(formatted(:elapsed; digits=2, suffix="s"), root),
            )

            # What the detail shows of this method. Only the card of a passed
            # compile reads `dimension`, which builds the Stan model.
            card(root) = if status == :unstarted
                ""
            elseif status == :failed
                h.section(
                    h.p(h.strong(label, ": "), status_badge(:failed; label="FAIL")),
                    h.p("Run it again from ", h.a("its table row"; href=root/"#$name"),
                        " to see the ID of its error."),
                )
            elseif method == :compile
                h.section(
                    h.p(h.strong(label, ": "), status_badge(:done; label="PASS")),
                    h.p(h.strong("Dimension: "), dimension),
                )
            else
                h.section(
                    h.p(h.strong(label, ": "), status_badge(:done; label="PASS")),
                    h.p(h.strong("Dimension: "), size(m.draws, 1)),
                    h.p(h.strong("Draws: "), size(m.draws, 2),
                        " | ", h.strong("Min ESS: "),    formatted(:min_ess),
                        " | ", h.strong("Median ESS: "), formatted(:median_ess),
                        " | ", h.strong("Time: "),       formatted(:elapsed; digits=2, suffix="s"),
                        " | ", h.strong("Divergent: "),  n_divergent),
                )
            end

            # Mutating actions on this method's cache.
            force!() = begin
                status == :failed && @clear_cache! m.value
                m.value
            end

            clear!() = begin
                @clear_cache! m.value
                "Cleared $method cache for $name"
            end
        end

        # The master row's cells in `AppContext.posterior_table`.
        # Layout: Posterior | Compiles | (ESS, # Grad, Time) × 2 samplers = 8 cols.
        # A cell whose method has not passed is that method's run link
        # (`result(method).run_cell`); the rest of the row toggles the detail.
        row_cells(root) = [
            h.td(name),
            result(:compile).status_cell(root),
            result(:sample).metric_cells(root)...,
            result(:dynamichmc).metric_cells(root)...,
        ]

        # The expanded detail: one posterior's results, loaded on demand
        # (`/posteriors/<name>/detail`) because it reads the stored draws, and
        # builds the Stan model for the card of a passed compile. A posterior
        # whose model does not build must still open.
        detail_body(root) = begin
            r_compile     = result(:compile)
            r_sample      = result(:sample)
            r_dynamichmc  = result(:dynamichmc)
            statuses = (r_compile.status, r_sample.status, r_dynamichmc.status)
            any_fail = any(==(:failed), statuses)
            all_pass_or_unstarted = all(s -> s in (:ready, :unstarted), statuses)
            banner_status = any_fail ? "error" :
                            all_pass_or_unstarted ? "success" :
                            "neutral"
            h.div(; class="htmxo-status-banner", data_status=banner_status)(
                h.h4(name),
                r_compile.card(root),
                r_sample.card(root),
                reparam.section(root),
                r_dynamichmc.card(root),
            )
        end

        # True iff any per-method `value` cache file exists for this posterior.
        # Used by `posterior_table` to float touched posteriors to the top.
        any_cached = @is_cached(compile.value) || @is_cached(sample.value) ||
                     @is_cached(dynamichmc.value)

        # Compact card for the `/gallery` view: title + per-method status
        # pills + deep link to `/posteriors/$name`. Cheap to render — only reads
        # `value_status` per method, never triggers compute.
        gallery_card(root) = let methods = (:compile, :sample, :dynamichmc, :reparam)
            h.article(
                h.h4(static_recording ? name : h.a(name; href=root/"posteriors/$name")),
                h.ul(
                    [let r = result(method); s = r.status
                        h.li(
                            h.span(r.label, ": "),
                            status_badge(s == :ready  ? :done   :
                                         s == :failed ? :failed : :info;
                                label = s == :ready  ? "PASS" :
                                        s == :failed ? "FAIL" : "-"))
                     end for method in methods]...,
                ),
                static_recording ? h.span() :
                    h.p(h.a("View detail →"; href=root/"posteriors/$name")),
            )
        end
    end
end

# The live app data. It is made when the package loads (`__init__`), never
# while the package image is written: the precompile workload at the end of
# this module memoizes on an instance of its own (the cache directory, every
# status it reads), and an image keeps whatever a module-level object holds.
const APPDATA = Ref{Union{Nothing,WhmcAppData}}(nothing)
function appdata()
    data = APPDATA[]
    data === nothing &&
        error("WarmupHMCWeb has no app data: `__init__` makes it when the package loads")
    data
end

# ============================================================
# AppContext — ephemeral per-request DO. Holds rendering / page chrome
# and routes; reads from `__appdata__` for everything data-side.
# ============================================================

@htmx struct AppContext
    __appdata__ = appdata()

    # NOTE: deliberately NOT destructuring `(; posterior, posterior_names) =
    # __appdata__` — that would bind the names as AppContext properties and
    # collide with any future `@get posterior(...)` / similar route. Reach
    # into `__appdata__.…` explicitly at the call site instead. (See the
    # corresponding note in StanBlocks/PosteriorDBWeb.jl.)

    # === Page (sidebar, page chrome) ===

    __page__(content) = htmx(
        app_layout(
            nav_sidebar(["Table" => "/", "Gallery" => "/gallery"]; prefix=string(__self__)),
            content,
        ),
        h.style(".htmxo-status-banner section { margin-bottom: 0.5rem; }");
        pico_version="2",
    )

    # ============================================================
    # === Routes ===
    # ============================================================

    # The posterior master/detail table. A row's detail loads on first
    # expand (`detail_url`), because building it compiles that posterior's
    # Stan model; rendering every detail up front made `/` compile the whole
    # PosteriorDB before its first byte. The rows themselves read only cache
    # status and cached results. `update_rows` names the posterior whose row a
    # run action returns in place of the table. Every master row is marked
    # live (`data-htmxo-live`), the update's row included, so each run shows
    # its progress in a row below the row's detail (HTMXObjects ≥ 0.1.255).
    posterior_table(update_rows) = master_detail_table(
        ["Posterior", "Compiles", "Min ESS", "# Grad", "Time", "Min ESS", "# Grad", "Time"],
        sort(__appdata__.posterior_names;
             by=name -> !__appdata__.posterior(name).any_cached);
        key=name -> String(name),
        master=name -> __appdata__.posterior(name).row_cells(__self__),
        master_attrs=_ -> (data_htmxo_live="",),
        detail=__appdata__.static_recording ?
            (_ -> h.em("Per-posterior details are available in the live dashboard.")) :
            nothing,
        detail_url=__appdata__.static_recording ? nothing :
            (name -> string(__self__/"posteriors/$name/detail")),
        update_rows,
        id="posterior-table",
        header_groups=["WarmupHMC" => 3:5, "DynamicHMC" => 6:8],
        searchable=true,
        column_menu=false,
    )

    # The table's sort key `any_cached` is memoized, and a run keeps it so
    # its row updates in place (a row whose sort position changed would move,
    # see `posterior_table`). Each page load reads it from disk again, so
    # the posteriors run since the last load float to the top.
    @get index() = begin
        for name in __appdata__.posterior_names
            DynamicObjects.clear_cache!(__appdata__.posterior(name), :any_cached)
        end
        h.div(
            h.h2("WarmupHMC PosteriorDB Dashboard ($(length(__appdata__.posterior_names)) posteriors)"),
            h.p(
                # Examples link disabled — example routes commented out during refactor.
                # hx_link("/examples")("Examples (progress demo)"),
                # " | ",
                h.a(href=__self__/"tests")("Tests"),
            ),
            posterior_table(nothing),
            # Enter in the table search runs the first method that has not passed
            # in every visible row, by clicking its run link; the shared table
            # search owns which rows are visible and never starts inference itself.
            _="""
            on keydown[key is 'Enter' and target.type is 'search']
                halt the event
                for row in <tr[id^='row-']/> in #posterior-table
                    if row matches ':not([hidden])'
                        set nextLink to null
                        for link in <td[data-status]:not([data-status='success']) a[hx-post]/> in row
                            if nextLink is null set nextLink to link end
                        end
                        if nextLink is not null send click to nextLink end
                    end
                end
            end
            """,
        )
    end

    # Card-grid view. Same posteriors as `/`, just laid out as compact
    # cards with status pills + deep-links instead of a sortable table.
    @get gallery() = h.div(
        h.h2("WarmupHMC Posterior Gallery ($(length(__appdata__.posterior_names)) posteriors)"),
        h.div(; class="htmxo-gallery")(
            [__appdata__.posterior(name).gallery_card(__self__)
             for name in __appdata__.posterior_names]...,
        ),
    )

    # GET `/benchmarks` — index of the evidence under `bench/research/results/`.
    # Enumerated from disk per request (not cached), so a driver run mid-session
    # shows up without restarting the app.
    #
    # The body is a semantic value, not hand-built markup: the same
    # `benchmark_index_semantic` call backs the generated documentation page
    # (`bench/evidence.jl`), so the app and the docs cannot show
    # different evidence. Only the breadcrumb — genuine app chrome, meaningless
    # in a docs page — is added here. `link` is what differs between the two
    # media, so it is a parameter rather than a branch inside the builder.
    @get benchmarks() = h.div(
        htmxo_breadcrumb([
            ("Table", string(__self__), string(__self__)),
            ("Benchmarks", nothing, nothing),
        ]),
        benchmark_index_semantic(key -> __self__/"benchmark/$key"),
    )

    # Per-file view: /benchmark/<key>, where <key> is the results path with
    # `/` flattened to `~` (see `benchmark_key`).
    #
    # DO NOT collapse `json_path` into its single use below. An INDEXED
    # `@include` whose body holds exactly one statement is unwrapped by
    # `_unwrap_short_form_body` (HTMXObjects.jl:773) and reinterpreted as the
    # short-form EXTERNAL mount `@include benchmark(key) = SomeChild(key)` —
    # the parser wraps a short-form method body in a `:block` too, so the head
    # alone cannot tell the two apart and the statement count is the only
    # signal. The lone `@get` is then spliced in as a call expression, and
    # precompilation dies with `UndefVarError: @get not defined`. Two
    # statements make it an inline sub-router, which is what this is. The
    # sibling `@include posteriors` / `@include results` escape it only by
    # happening to have more than one statement. Reported as a snag to
    # HTMXObjects.
    @include benchmark(key::Symbol) = begin
        json_path = benchmark_path(key)

        @get index() = h.div(
            htmxo_breadcrumb([("Table", string(__parent__), nothing),
                              ("Benchmarks", string(__parent__/"benchmarks"), nothing),
                              (String(key), nothing, nothing)]),
            # `SemanticUnavailable` rather than a 404: a stale link or a
            # hand-typed URL can outlive the file it names, and an empty state
            # says which file is missing where a 404 says only "no".
            isfile(json_path) ? benchmark_semantic(key) :
                SemanticUnavailable("No results file `$(key)` under bench/research/results/."),
        )
    end

    # Drop all in-memory caches on the singleton appdata when an explicit
    # refresh is needed. Not named `cache`: before DynamicObjects 0.5.86, every
    # struct's field `cache` hid a route of that name.
    @delete caches() = (clear_mem_caches!(__appdata__); "ok")

    # Per-posterior view: routes mounted under /posteriors/<name>/…
    # `__parent__` is the app root here; every link inside a posterior's
    # detail is built from it, as on `/`.
    @include posteriors(name::Symbol) = begin
        @get index() = h.div(
            htmxo_breadcrumb([
                ("Table", string(__parent__), string(__parent__)),
                (name, nothing, nothing),
            ]),
            __appdata__.posterior(name).detail_body(__parent__),
        )

        # GET /posteriors/<name>/detail — the table row's lazily loaded detail.
        @get detail() = __appdata__.posterior(name).detail_body(__parent__)

        # Per-(name, method) actions: /posteriors/<name>/result/<method>/{run,caches}
        @include result(method::Symbol) = begin
            # POST /posteriors/<name>/result/<method>/run — (re)compute that result.
            # `:reparam` returns its own section (its link sits in the detail);
            # the table's run links get their row back, which replaces the
            # row in place and reloads its detail if open.
            @post run() = begin
                root = __parent__.__parent__
                p = __appdata__.posterior(name)
                run_method!(p, method)
                method == :reparam ? p.reparam.section(root) :
                    root.posterior_table(String(name))
            end
            @delete caches() = clear_method!(__appdata__.posterior(name), method)

            # A failed run answers with the same row or section as a good one,
            # which now says FAIL, and with the error's id. HTMXObjects shows
            # what is no row below the row. Its `send_ahead` would not do: it
            # sends nothing for a run that fails before the first progress.
            __error__(err, uid) = begin
                root = __parent__.__parent__
                method == :reparam ? __appdata__.posterior(name).reparam.section(root, uid) :
                    h.div(root.posterior_table(String(name)), run_failure(name, method, uid))
            end
        end
    end

    # Per-method view: cross-posterior aggregates mounted under /results/<method>/…
    @include results(method::Symbol) = begin
        # Posteriors filtered by their `result(method).status`.
        matching(status_filter) = begin
            names = Symbol[]
            for name in __appdata__.posterior_names
                s = __appdata__.posterior(name).result(method).status
                ok = if     status_filter == "pass";      s == :ready
                     elseif status_filter == "fail";      s == :failed
                     elseif status_filter == "unchecked"; s == :unstarted
                     else;                                true
                     end
                ok && push!(names, name)
            end
            names
        end

        @get  posteriors(status="all") = join(matching(status), "\n")
        @post run(status="fail") = begin
            # One posterior that fails again does not keep the others from running.
            failed = Symbol[]
            for name in matching(status)
                try
                    run_method!(__appdata__.posterior(name), method)
                catch err
                    # A property's error arrives wrapped.
                    unwrap_error(err) isa InterruptException && rethrow()
                    @error "$method failed for $name" exception=(err, catch_backtrace())
                    push!(failed, name)
                end
            end
            isempty(failed) ? "ok" : "failed: $(join(failed, ", "))"
        end
    end

    @include structure = HTMXObjects.StructureRoutes(; root=AppContext)

    @include tests = TestRoutes(; project=pkgdir(WarmupHMC))

    # GET `/record_gallery` — drives `RECORDING_STATE.record` to dump
    # every route in `WhmcAppData.recording_paths` into
    # `docs/src/public/live-whmc/` as static HTML (full + HX shapes). The
    # docs build picks them up from there. Paths / dir / base live on
    # `WhmcAppData` to match the canonical AoV form (htmxo-gallery §2b).
    @include record_gallery = RecordingRoutes(;
        app_type    = AppContext,
        paths       = __appdata__.recording_paths,
        record_dir  = __appdata__.recording_dir,
        record_base = __appdata__.recording_base,
        label       = "Recording WHMC dashboard",
    )
end

function __init__()
    APPDATA[] = WhmcAppData()
    route!(AppContext())
end

# Compile what a page load needs while the package image is written, so the
# first `/` after a restart does not spend about 40 s compiling. The workload
# serves app data of its own over an empty temporary result cache and drops
# it afterwards, so the image holds no app data and the live cache is never
# touched.
@setup_workload begin
    @compile_workload begin
        mktempdir() do cache_dir
            withenv("WHMC_CACHE_DIR" => cache_dir) do
                APPDATA[] = WhmcAppData()
                try
                    route!(AppContext())
                    prewarm_workload!(AppContext; routes=["/"])
                finally
                    APPDATA[] = nothing
                end
            end
        end
    end
end

end # module WarmupHMCWeb
