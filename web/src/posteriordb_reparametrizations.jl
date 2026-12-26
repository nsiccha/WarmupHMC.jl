# Model-specific reparametrization factories for PosteriorDB posteriors.
# Migrated from LocalScalesHMC.jl/julia/reparametrizations.jl

# Capture each coordinate as a function argument. Reassigning an index in
# several branches of one scope can box it on the gradient path.
_index_getter(i::Integer) = x -> x[i]

function _grouped_pairs(c, n, offset, location, log_scale)
    r = Reparametrization(PartiallyCentered(c), PartiallyCentered(c), location, log_scale)
    [(offset + i) => r for i in 1:n]
end

# The group effects are followed by their mean and log scale. Fixed effects
# can precede the group or separate it from those two hyperparameters.
function _normal_group(c, n; before=0, between=0)
    mean_index = before + n + between + 1
    _grouped_pairs(c, n, before, _index_getter(mean_index), _index_getter(mean_index+1))
end

_centered_pairs(::Val{:eight_schools}, c, data, dim) =
    _normal_group(c, isnothing(data) ? _dimension(dim) - 2 : data["J"])
_centered_pairs(::Val{:radon_partially_pooled}, c, data, dim) =
    _normal_group(c, data["J"])
_centered_pairs(::Val{:radon_variable_intercept}, c, data, dim) =
    _normal_group(c, data["J"]; between=1)
_centered_pairs(::Val{:radon_variable_slope}, c, data, dim) =
    _normal_group(c, data["J"]; before=1)
_centered_pairs(::Val{:radon_hierarchical_intercept}, c, data, dim) =
    _normal_group(c, data["J"]; between=2)

function _centered_pairs(::Val{:radon_variable_intercept_slope}, c, data, dim)
    # Three scales, two groups of J effects, then their two means.
    J = data["J"]
    mapreduce(vcat, 1:2) do k
        _grouped_pairs(c, J, 3 + (k-1)*J, _index_getter(3+2J+k), _index_getter(1+k))
    end
end

function _centered_pairs(::Val{:seeds}, c, data, dim)
    I = data["I"]
    _grouped_pairs(c, I, 4, 0., _index_getter(I+5))
end

# Most PosteriorDB models have no map.
_centered_pairs(::Val, c, data, dim) = Nothing[]

# Each accel_gp block declares an intercept, log SD and log length scale,
# then one coefficient per row of its frequency matrix. Stan's isotropic
# spectral density uses the squared row norm, fixed for the entire fit.
function _gp_pairs(offset, frequencies)
    d = size(frequencies, 2)
    map(axes(frequencies, 1)) do i
        norm2 = sum(abs2, view(frequencies, i, :))
        log_scale = function (x)
            log_sd, log_length = x[offset+2], x[offset+3]
            0.5 * (2log_sd + d * 0.5 * log(2pi) + d * log_length - 0.5 * exp(2log_length) * norm2)
        end
        (offset+3+i) => Reparametrization(PartiallyCentered(0.), PartiallyCentered(0.),
                                         0., log_scale)
    end
end

_dimension(dim::Integer) = dim
_dimension(dim) = dim()

"""
    reparametrization(posterior_name, dim, stan_jdata) -> IndexedReparametrization

Build the coordinate map from the posterior's Stan parameter layout and data.
An unknown model gets an empty map. A lazy `dim` avoids compiling Stan when
opening the dashboard. Only the synthetic funnel and a data-free schools
example need the dimension.
"""
function reparametrization(posterior_name, dim, stan_jdata)
    pairs = if startswith(posterior_name, "funnel")
        _grouped_pairs(1., _dimension(dim)-1, 1, 0., _index_getter(1))
    elseif endswith(posterior_name, "-accel_gp")
        mean_pairs = _gp_pairs(0, stan_jdata["slambda_1"])
        vcat(mean_pairs, _gp_pairs(3 + length(mean_pairs), stan_jdata["slambda_sigma_1"]))
    else
        m = match(r"-([^-]+)_(non)?centered(?:_model)?$", posterior_name)
        isnothing(m) && return IndexedReparametrization(Nothing[])
        model, non = m.captures
        _centered_pairs(Val(Symbol(model)), isnothing(non) ? 1. : 0., stan_jdata, dim)
    end
    IndexedReparametrization(pairs)
end
