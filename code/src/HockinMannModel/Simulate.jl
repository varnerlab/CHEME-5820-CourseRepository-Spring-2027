# ======================================================================================== #
# Simulate.jl — Generic ODE solving and TGA feature extraction
# Works with any AbstractCoagulationModel subtype via dispatch.
# ======================================================================================== #

"""
    build_ode_problem(::Type{M}; TF_concentration=25e-12, tspan=(0.0, 1200.0), u0=nothing, p=nothing)

Construct an ODEProblem for model variant `M`.
"""
function build_ode_problem(::Type{M};
    TF_concentration::Float64 = 25e-12,
    tspan::Tuple{Float64,Float64} = (0.0, 1200.0),
    u0::Union{Nothing,Vector{Float64}} = nothing,
    p::Union{Nothing,Vector{Float64}} = nothing,
) where {M <: AbstractCoagulationModel}

    _u0 = isnothing(u0) ? default_initial_conditions(M; TF_concentration=TF_concentration) : u0
    _p = isnothing(p) ? default_rate_constants(M) : p

    # Create closure over model type for DifferentialEquations
    f! = (du, u, params, t) -> rhs!(du, u, params, t, M)
    return ODEProblem(f!, _u0, tspan, _p)
end

"""
    simulate(::Type{M}; TF_concentration=25e-12, tspan=(0.0, 1200.0), saveat=1.0, kwargs...)

Solve model variant `M` and return the ODE solution.

# Examples
```julia
sol = simulate(HockinMann2002; TF_concentration=5e-12)
sol = simulate(HockinMannTM; TF_concentration=5e-12)
```
"""
function simulate(::Type{M};
    TF_concentration::Float64 = 25e-12,
    tspan::Tuple{Float64,Float64} = (0.0, 1200.0),
    saveat::Float64 = 1.0,
    u0::Union{Nothing,Vector{Float64}} = nothing,
    p::Union{Nothing,Vector{Float64}} = nothing,
    solver_kwargs...
) where {M <: AbstractCoagulationModel}

    prob = build_ode_problem(M;
        TF_concentration = TF_concentration,
        tspan = tspan,
        u0 = u0,
        p = p,
    )

    sol = solve(prob, Rodas5P();
        saveat = saveat,
        abstol = 1e-16,
        reltol = 1e-10,
        maxiters = 1_000_000,
        solver_kwargs...
    )

    return sol
end

# ======================================================================================== #
# Patient-specific initial conditions
# ======================================================================================== #

# Standard plasma concentrations (M) for converting % nominal → molar
const _PLASMA_CONCENTRATION_M = (
    II   = 1.4e-6,    # prothrombin
    V    = 2.0e-8,    # Factor V
    VII  = 1.0e-8,    # Factor VII
    VIII = 7.0e-10,   # Factor VIII
    IX   = 9.0e-8,    # Factor IX
    X    = 1.6e-7,    # Factor X (paper says 160 nM, BZ2012 Table 1 says 170 nM)
    AT   = 3.4e-6,    # Antithrombin III
    PC   = 6.5e-8,    # Protein C (65 nM)
    TFPI = 2.5e-9,    # TFPI
)

"""
    patient_initial_conditions(::Type{M}; TF, II, V, VII, VIII, IX, X, AT, PC, TFPI, TM, kwargs...)

Build initial conditions for a patient with specified coagulation factor levels.

All factor concentrations are in **molar (M)**. Use `percent_nominal_to_molar` to
convert from % nominal (as reported in clinical assays).

# Arguments
All keyword arguments are optional and default to standard plasma concentrations.
- `TF::Float64`:   Tissue factor (M). Default 5e-12 (5 pM, standard TGA trigger).
- `II::Float64`:   Prothrombin (M). Default 1.4e-6.
- `V::Float64`:    Factor V (M). Default 2.0e-8.
- `VII::Float64`:  Factor VII (M). Default 1.0e-8.
- `VIII::Float64`: Factor VIII (M). Default 7.0e-10.
- `IX::Float64`:   Factor IX (M). Default 9.0e-8.
- `X::Float64`:    Factor X (M). Default 1.6e-7.
- `AT::Float64`:   Antithrombin III (M). Default 3.4e-6.
- `PC::Float64`:   Protein C (M). Default 6.5e-8. Only used by HockinMannTM/BZ2012.
- `TFPI::Float64`: TFPI (M). Default 2.5e-9.
- `TM::Float64`:   Thrombomodulin (M). Default 1.0e-9. Only used by HockinMannTM/BZ2012.

# Example
```julia
u0 = patient_initial_conditions(HockinMannBZ2012;
    TF = 5e-12,
    II = 1.2e-6,   # 86% nominal
    V  = 18e-9,    # 90% nominal
    VIII = 0.5e-9,  # 71% nominal
)
sol = simulate(HockinMannBZ2012; u0=u0)
```
"""
function patient_initial_conditions(::Type{M};
    TF::Float64   = 5e-12,
    II::Float64   = 1.4e-6,
    V::Float64    = 2.0e-8,
    VII::Float64  = 1.0e-8,
    VIII::Float64 = 7.0e-10,
    IX::Float64   = 9.0e-8,
    X::Float64    = 1.6e-7,
    AT::Float64   = 3.4e-6,
    PC::Float64   = 6.5e-8,
    TFPI::Float64 = 2.5e-9,
    TM::Float64   = 1.0e-9,
) where {M <: AbstractCoagulationModel}

    # start from default ICs (sets VIIa = 0.1 nM and all complexes to zero)
    u0 = default_initial_conditions(M; TF_concentration=TF)

    # override patient-specific factor levels
    u0[2]  = VII       # VII
    u0[8]  = X         # X
    u0[11] = IX        # IX
    u0[14] = II        # II (prothrombin)
    u0[15] = VIII      # VIII
    u0[21] = V         # V
    u0[26] = TFPI      # TFPI
    u0[29] = AT        # ATIII

    # TM and PC only exist in TM/BZ2012 variants (species indices 35, 37)
    n = num_species(M)
    if n >= 42  # HockinMannTM or HockinMannBZ2012
        u0[35] = TM
        u0[37] = PC
    end

    return u0
end

"""
    percent_nominal_to_molar(percent_nominal::Float64, factor::Symbol) -> Float64

Convert a coagulation factor level from % nominal to molar (M).

    concentration_M = (percent_nominal / 100) × plasma_concentration_M

# Example
```julia
II_molar = percent_nominal_to_molar(85.0, :II)   # → 1.19e-6 M
```
"""
function percent_nominal_to_molar(percent_nominal::Float64, factor::Symbol)::Float64
    haskey(pairs(_PLASMA_CONCENTRATION_M), factor) ||
        throw(ArgumentError("Unknown factor :$factor. Valid: $(keys(_PLASMA_CONCENTRATION_M))"))
    return (percent_nominal / 100.0) * getfield(_PLASMA_CONCENTRATION_M, factor)
end

"""
    percent_nominal_to_molar(; II, V, VII, VIII, IX, X, AT, PC, TFPI) -> NamedTuple

Batch convert coagulation factor levels from % nominal to molar (M).

# Example
```julia
factors = percent_nominal_to_molar(II=85.0, V=110.0, VII=95.0, VIII=120.0,
    IX=88.0, X=105.0, AT=90.0, PC=75.0, TFPI=100.0)
u0 = patient_initial_conditions(HockinMannBZ2012; factors...)
```
"""
function percent_nominal_to_molar(;
    II::Float64   = 100.0,
    V::Float64    = 100.0,
    VII::Float64  = 100.0,
    VIII::Float64 = 100.0,
    IX::Float64   = 100.0,
    X::Float64    = 100.0,
    AT::Float64   = 100.0,
    PC::Float64   = 100.0,
    TFPI::Float64 = 100.0,
)
    return (
        II   = (II   / 100.0) * _PLASMA_CONCENTRATION_M.II,
        V    = (V    / 100.0) * _PLASMA_CONCENTRATION_M.V,
        VII  = (VII  / 100.0) * _PLASMA_CONCENTRATION_M.VII,
        VIII = (VIII / 100.0) * _PLASMA_CONCENTRATION_M.VIII,
        IX   = (IX   / 100.0) * _PLASMA_CONCENTRATION_M.IX,
        X    = (X    / 100.0) * _PLASMA_CONCENTRATION_M.X,
        AT   = (AT   / 100.0) * _PLASMA_CONCENTRATION_M.AT,
        PC   = (PC   / 100.0) * _PLASMA_CONCENTRATION_M.PC,
        TFPI = (TFPI / 100.0) * _PLASMA_CONCENTRATION_M.TFPI,
    )
end

# --- Backward-compatible convenience methods (default to HockinMann2002) ---

build_ode_problem(; kwargs...) = build_ode_problem(HockinMann2002; kwargs...)

function simulate(; kwargs...)
    simulate(HockinMann2002; kwargs...)
end

"""
    total_thrombin(::Type{M}, sol)

Compute total thrombin (IIa + 1.2 × mIIa) from an ODE solution for model `M`.
"""
function total_thrombin(::Type{M}, sol) where {M <: AbstractCoagulationModel}
    idx = thrombin_indices(M)
    return sol[idx.idx_IIa, :] .+ 1.2 .* sol[idx.idx_mIIa, :]
end

# Backward-compatible: default to HockinMann2002
total_thrombin(sol) = total_thrombin(HockinMann2002, sol)

"""
    extract_tga_features(::Type{M}, sol; thrombin_threshold=10e-9)

Extract TGA features from an ODE solution for model variant `M`.

# Features
- `lagtime`: time (s) to first exceed `thrombin_threshold`
- `peak`: maximum total thrombin concentration (M)
- `tpeak`: time to peak thrombin (s)
- `max_rate`: maximum rate of thrombin generation (M/s)
- `etp`: endogenous thrombin potential — area under total thrombin curve (M·s)
"""
function extract_tga_features(::Type{M}, sol; thrombin_threshold::Float64=10e-9) where {M <: AbstractCoagulationModel}

    T = sol.t
    thrombin = total_thrombin(M, sol)
    n = length(T)

    # Peak thrombin and time to peak
    peak_idx = argmax(thrombin)
    peak = thrombin[peak_idx]
    tpeak = T[peak_idx]

    # Lag time: first time thrombin exceeds threshold
    lag_idx = findfirst(x -> x > thrombin_threshold, thrombin)
    lagtime = isnothing(lag_idx) ? T[end] : T[lag_idx]

    # Maximum rate of thrombin generation (finite differences)
    max_rate = 0.0
    for i in 2:n
        dt = T[i] - T[i-1]
        if dt > 0
            rate = (thrombin[i] - thrombin[i-1]) / dt
            if rate > max_rate
                max_rate = rate
            end
        end
    end

    # ETP: trapezoidal integration
    etp = 0.0
    for i in 2:n
        dt = T[i] - T[i-1]
        etp += 0.5 * (thrombin[i] + thrombin[i-1]) * dt
    end

    return TGAFeatures(
        lagtime = lagtime,
        peak = peak,
        tpeak = tpeak,
        max_rate = max_rate,
        etp = etp,
    )
end

# Backward-compatible: default to HockinMann2002
extract_tga_features(sol; kwargs...) = extract_tga_features(HockinMann2002, sol; kwargs...)
