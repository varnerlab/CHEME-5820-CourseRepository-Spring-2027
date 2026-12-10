# ======================================================================================== #
# Types.jl — Abstract type hierarchy and shared data structures
# ======================================================================================== #

"""
    AbstractCoagulationModel

Abstract supertype for all coagulation model variants.
Each concrete subtype must implement:
- `species_names(::Type)` → Vector{String}
- `num_species(::Type)` → Int
- `num_rates(::Type)` → Int
- `default_rate_constants(::Type)` → Vector{Float64}
- `default_initial_conditions(::Type; TF_concentration)` → Vector{Float64}
- `rhs!(du, u, p, t, ::Type)` → nothing
- `thrombin_indices(::Type)` → NamedTuple (idx_IIa, idx_mIIa)
"""
abstract type AbstractCoagulationModel end

"""
    TGAFeatures

Thrombin generation assay (TGA) feature struct returned by [`extract_tga_features`](@ref).

# Fields
- `lagtime::Float64` — time (s) to reach threshold thrombin (10 nM)
- `peak::Float64` — maximum total thrombin concentration (M)
- `tpeak::Float64` — time of peak (s)
- `max_rate::Float64` — maximum rate of thrombin generation (M/s)
- `etp::Float64` — endogenous thrombin potential, area under curve (M·s)
"""
Base.@kwdef struct TGAFeatures
    lagtime::Float64       # time (s) to reach threshold thrombin
    peak::Float64          # max thrombin concentration (M)
    tpeak::Float64         # time to peak (s)
    max_rate::Float64      # max rate of thrombin generation (M/s)
    etp::Float64           # endogenous thrombin potential (M·s), area under curve
end

# ======================================================================================== #
# Required interface — each model must implement these
# ======================================================================================== #

"""
    species_names(::Type{<:AbstractCoagulationModel})

Return the vector of species names for this model variant.
"""
function species_names end

"""
    num_species(::Type{<:AbstractCoagulationModel})

Return the number of species (ODE state variables) for this model variant.
"""
function num_species end

"""
    num_rates(::Type{<:AbstractCoagulationModel})

Return the number of rate constants for this model variant.
"""
function num_rates end

"""
    default_rate_constants(::Type{<:AbstractCoagulationModel})

Return the default (frozen literature) rate constants for this model variant.
"""
function default_rate_constants end

"""
    default_initial_conditions(::Type{<:AbstractCoagulationModel}; TF_concentration=25e-12)

Return the default initial condition vector for this model variant.
"""
function default_initial_conditions end

"""
    rhs!(du, u, p, t, ::Type{<:AbstractCoagulationModel})

ODE right-hand side for this model variant.
"""
function rhs! end

"""
    thrombin_indices(::Type{<:AbstractCoagulationModel})

Return a NamedTuple `(idx_IIa=..., idx_mIIa=...)` for computing total thrombin.
"""
function thrombin_indices end

# ======================================================================================== #
# Convenience: species_index works on any model
# ======================================================================================== #

"""
    species_index(::Type{<:AbstractCoagulationModel}, name::String)

Return the integer index for a given species name in this model variant.
"""
function species_index(::Type{M}, name::String) where {M <: AbstractCoagulationModel}
    names = species_names(M)
    idx = findfirst(==(name), names)
    isnothing(idx) && error("Unknown species '$name' in model $(M)")
    return idx
end
