# ------------------------------------------------------------------------------------------------ #
# HockinMannModel.jl: the Hockin–Mann model of the blood coagulation cascade, as a submodule
#
# This folder is a copy of the source of the HockinMannModel.jl package (version 0.1.0, MIT license,
# Jeffrey D. Varner, https://github.com/varnerlab/HockinMannModel.jl). The course package loads it as
# the submodule VLDataScienceMachineLearningPackage.HockinMannModel, so that the week 12 notebooks
# need no separate package. Two changes from the package: the ODE solver comes from
# OrdinaryDiffEqRosenbrock (the part of OrdinaryDiffEq that holds Rodas5P), and TGAFeatures is
# defined with Base.@kwdef in place of the Parameters package.
#
# A notebook calls the functions with the module name in front, for example
#   HockinMannModel.simulate(HockinMann2002; TF_concentration = 25e-12),
# because the course package has its own simulate(...) for the social-graph market.
# ------------------------------------------------------------------------------------------------ #
module HockinMannModel

# external packages
using OrdinaryDiffEqRosenbrock # ODEProblem, solve, and the stiff solver Rodas5P

# abstract type system and shared types
include("Types.jl")

# model variants
include("models/HockinMann2002.jl")
include("models/HockinMannTM.jl")
include("models/HockinMannBZ2012.jl")

# rate constant metadata and named access
include("RateConstants.jl")

# generic simulation infrastructure
include("Simulate.jl")

# --- Exports ---

# Types
export AbstractCoagulationModel, TGAFeatures

# Model variants
export HockinMann2002, HockinMannTM, HockinMannBZ2012

# Interface functions (dispatch on model type)
export species_names, species_index, num_species, num_rates
export default_rate_constants, default_initial_conditions, thrombin_indices

# Simulation
export simulate, build_ode_problem, total_thrombin, extract_tga_features

# Rate constant API
export RateConstantInfo, rate_constant_table, rate_names, rate_index, make_rate_constants

# Patient-specific API
export patient_initial_conditions, percent_nominal_to_molar

# --- Backward-compatible no-argument methods (default to HockinMann2002) ---
# These allow the old API: species_names(), default_rate_constants(), etc.
species_names() = species_names(HockinMann2002)
num_species() = num_species(HockinMann2002)
num_rates() = num_rates(HockinMann2002)
default_rate_constants() = default_rate_constants(HockinMann2002)
default_initial_conditions(; kwargs...) = default_initial_conditions(HockinMann2002; kwargs...)
species_index(name::String) = species_index(HockinMann2002, name)

end # module
