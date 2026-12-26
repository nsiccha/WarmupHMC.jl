# Shared by the catalogue and both inventory runners. Each chooses DATA_CACHE.
using Downloads, SHA
record_helper(@__FILE__)

# Stable group codes keep the same design columns across seeds.
function dense_int(v)
    code = Dict(x => i for (i, x) in enumerate(sort(unique(v))))
    [code[x] for x in v]
end

const SLEEPSTUDY_URL = "https://vincentarelbundock.github.io/Rdatasets/csv/lme4/sleepstudy.csv"

# Return fresh columns. Only the catalogue rescales the response.
sleepstudy_data(df) = (; Reaction=Float64.(df.Reaction), Days=Float64.(df.Days),
                        Subject=dense_int(df.Subject))

function cached_download(filename, url; expected_sha256=nothing)
    mkpath(DATA_CACHE)
    path = joinpath(DATA_CACHE, filename)
    isfile(path) || Downloads.download(url, path)
    if !isnothing(expected_sha256)
        actual = bytes2hex(open(sha256, path))
        actual == expected_sha256 || error(
            "dataset checksum mismatch for $url: expected $expected_sha256, got $actual")
    end
    path
end

# JSON has no representation for failed, non-finite measurements.
sanitize(x) = x isa AbstractFloat && !isfinite(x) ? nothing : x
sanitize(x::AbstractDict) = Dict(k => sanitize(v) for (k, v) in x)
sanitize(x::AbstractVector) = [sanitize(v) for v in x]
