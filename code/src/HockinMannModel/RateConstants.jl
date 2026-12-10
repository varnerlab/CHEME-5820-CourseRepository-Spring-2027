# ======================================================================================== #
# RateConstants.jl — Rate constant metadata, named access, and override API
#
# Provides a structured interface to rate constants so downstream code can:
#   1. Inspect what each p[i] controls (name, reaction, units)
#   2. Look up indices by name: rate_index(HockinMannBZ2012, :prothrombinase_kcat)
#   3. Build modified parameter vectors from named overrides:
#        p = make_rate_constants(HockinMannBZ2012; prothrombinase_kcat=30.0)
# ======================================================================================== #

"""
    RateConstantInfo

Metadata for a single rate constant.

# Fields
- `index::Int` — position in the parameter vector p[i]
- `name::Symbol` — short programmatic name (used in `rate_index` and `make_rate_constants`)
- `reaction::String` — human-readable reaction description
- `units::String` — rate constant units (e.g., "s⁻¹", "M⁻¹s⁻¹")
- `default_value::Float64` — literature default value
"""
struct RateConstantInfo
    index::Int
    name::Symbol
    reaction::String
    units::String
    default_value::Float64
end

"""
    rate_constant_table(::Type{M}) → Vector{RateConstantInfo}

Return metadata for all rate constants in model `M`.
"""
function rate_constant_table end

"""
    rate_names(::Type{M}) → Vector{Symbol}

Return the names of all rate constants for model `M`.
"""
function rate_names(::Type{M}) where {M <: AbstractCoagulationModel}
    return [rc.name for rc in rate_constant_table(M)]
end

"""
    rate_index(::Type{M}, name::Symbol) → Int

Return the integer index for a named rate constant.

# Example
```julia
i = rate_index(HockinMannBZ2012, :prothrombinase_kcat)  # → 31
p = default_rate_constants(HockinMannBZ2012)
p[i] = 30.0  # modify prothrombinase kcat
```
"""
function rate_index(::Type{M}, name::Symbol) where {M <: AbstractCoagulationModel}
    table = rate_constant_table(M)
    idx = findfirst(rc -> rc.name == name, table)
    isnothing(idx) && error("Unknown rate constant :$name in model $(M). " *
        "Valid names: $(join(rate_names(M), ", "))")
    return table[idx].index
end

"""
    make_rate_constants(::Type{M}; overrides...) → Vector{Float64}

Build a parameter vector starting from literature defaults, with named overrides.

# Example
```julia
p = make_rate_constants(HockinMannBZ2012;
    prothrombinase_kcat = 30.0,
    extrinsic_xase_kcat = 3.0,
)
sol = simulate(HockinMannBZ2012; p=p)
```
"""
function make_rate_constants(::Type{M}; overrides...) where {M <: AbstractCoagulationModel}
    p = default_rate_constants(M)
    for (name, value) in overrides
        i = rate_index(M, name)
        p[i] = Float64(value)
    end
    return p
end

# ======================================================================================== #
# HockinMann2002 rate constant metadata
# ======================================================================================== #

function rate_constant_table(::Type{HockinMann2002})
    return RateConstantInfo[
        # R1: TF + VII ↔ TF=VII
        RateConstantInfo(1,  :TF_VII_koff,             "TF + VII ↔ TF=VII (off)",                  "s⁻¹",     3.1e-3),
        RateConstantInfo(2,  :TF_VII_kon,              "TF + VII ↔ TF=VII (on)",                   "M⁻¹s⁻¹",  3.2e6),
        # R2: TF + VIIa ↔ TF=VIIa
        RateConstantInfo(3,  :TF_VIIa_koff,            "TF + VIIa ↔ TF=VIIa (off)",               "s⁻¹",     3.1e-3),
        RateConstantInfo(4,  :TF_VIIa_kon,             "TF + VIIa ↔ TF=VIIa (on)",                "M⁻¹s⁻¹",  2.3e7),
        # R3–R5: VII activation
        RateConstantInfo(5,  :TFVIIa_VII_k,            "TF=VIIa + VII → VIIa",                    "M⁻¹s⁻¹",  4.4e5),
        RateConstantInfo(6,  :Xa_VII_k,                "Xa + VII → VIIa",                          "M⁻¹s⁻¹",  1.3e7),
        RateConstantInfo(7,  :IIa_VII_k,               "IIa + VII → VIIa",                         "M⁻¹s⁻¹",  2.3e4),
        # R6: Extrinsic Xase (TF=VIIa + X → Xa)
        RateConstantInfo(8,  :extrinsic_xase_koff,     "TF=VIIa=X dissoc (off)",                   "s⁻¹",     1.05),
        RateConstantInfo(9,  :extrinsic_xase_kon,      "TF=VIIa + X (on)",                         "M⁻¹s⁻¹",  2.5e7),
        RateConstantInfo(10, :extrinsic_xase_kcat,     "TF=VIIa=X → Xa (kcat)",                    "s⁻¹",     6.0),
        # R7: Product inhibition (TF=VIIa + Xa ↔ TF=VIIa=Xa)
        RateConstantInfo(11, :TFVIIa_Xa_koff,          "TF=VIIa=Xa dissoc (off)",                  "s⁻¹",     19.0),
        RateConstantInfo(12, :TFVIIa_Xa_kon,           "TF=VIIa + Xa (on)",                        "M⁻¹s⁻¹",  2.2e7),
        # R8: IX activation by TF=VIIa
        RateConstantInfo(13, :TFVIIa_IX_koff,          "TF=VIIa=IX dissoc (off)",                  "s⁻¹",     2.4),
        RateConstantInfo(14, :TFVIIa_IX_kon,           "TF=VIIa + IX (on)",                        "M⁻¹s⁻¹",  1.0e7),
        RateConstantInfo(15, :TFVIIa_IX_kcat,          "TF=VIIa=IX → IXa (kcat)",                  "s⁻¹",     1.8),
        # R9: Xa + II → IIa (direct, slow)
        RateConstantInfo(16, :Xa_II_k,                 "Xa + II → IIa (direct)",                   "M⁻¹s⁻¹",  7.5e3),
        # R10: IIa + VIII → VIIIa
        RateConstantInfo(17, :IIa_VIII_k,              "IIa + VIII → VIIIa",                       "M⁻¹s⁻¹",  2.0e7),
        # R11: Intrinsic Xase assembly (IXa + VIIIa ↔ IXa=VIIIa)
        RateConstantInfo(18, :intrinsic_xase_koff,     "IXa=VIIIa dissoc (off)",                   "s⁻¹",     5.0e-3),
        RateConstantInfo(19, :intrinsic_xase_kon,      "IXa + VIIIa (on)",                         "M⁻¹s⁻¹",  1.0e7),
        # R12: Intrinsic Xase catalysis (IXa=VIIIa + X → Xa)
        RateConstantInfo(20, :intrinsic_xase_X_koff,   "IXa=VIIIa=X dissoc (off)",                 "s⁻¹",     1.0e-3),
        RateConstantInfo(21, :intrinsic_xase_X_kon,    "IXa=VIIIa + X (on)",                       "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(22, :intrinsic_xase_kcat,     "IXa=VIIIa=X → Xa (kcat)",                  "s⁻¹",     8.2),
        # R13: VIIIa A2 subunit dissociation
        RateConstantInfo(23, :VIIIa_A2_kon,            "VIIIa1_L + VIIIa2 → VIIIa (on)",          "M⁻¹s⁻¹",  2.2e4),
        RateConstantInfo(24, :VIIIa_A2_koff,           "VIIIa → VIIIa1_L + VIIIa2 (off)",         "s⁻¹",     6.0e-3),
        # R14–15: VIIIa dissociation from complexes
        RateConstantInfo(25, :VIIIa_dissoc_complex,    "VIIIa dissoc from IXa=VIIIa(=X)",          "s⁻¹",     1.0e-3),
        # R16: IIa + V → Va
        RateConstantInfo(26, :IIa_V_k,                 "IIa + V → Va",                             "M⁻¹s⁻¹",  2.0e7),
        # R17: Prothrombinase assembly (Xa + Va ↔ Xa=Va)
        RateConstantInfo(27, :prothrombinase_koff,     "Xa=Va dissoc (off)",                        "s⁻¹",     0.2),
        RateConstantInfo(28, :prothrombinase_kon,      "Xa + Va (on)",                              "M⁻¹s⁻¹",  4.0e8),
        # R18: Prothrombinase catalysis (Xa=Va + II → mIIa)
        RateConstantInfo(29, :prothrombinase_II_koff,  "Xa=Va=II dissoc (off)",                     "s⁻¹",     103.0),
        RateConstantInfo(30, :prothrombinase_II_kon,   "Xa=Va + II (on)",                           "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(31, :prothrombinase_kcat,     "Xa=Va=II → mIIa (kcat)",                    "s⁻¹",     63.5),
        # R19: mIIa → IIa conversion
        RateConstantInfo(32, :mIIa_conversion_k,       "mIIa + Xa=Va → IIa",                       "M⁻¹s⁻¹",  1.5e7),
        # R20: Xa + TFPI
        RateConstantInfo(33, :Xa_TFPI_koff,            "Xa=TFPI dissoc (off)",                      "s⁻¹",     3.6e-4),
        RateConstantInfo(34, :Xa_TFPI_kon,             "Xa + TFPI (on)",                            "M⁻¹s⁻¹",  9.0e5),
        # R21: TF=VIIa=Xa + TFPI
        RateConstantInfo(35, :TFVIIaXa_TFPI_koff,     "TF=VIIa=Xa=TFPI dissoc (off)",              "s⁻¹",     1.1e-4),
        RateConstantInfo(36, :TFVIIaXa_TFPI_kon,      "TF=VIIa=Xa + TFPI (on)",                    "M⁻¹s⁻¹",  3.2e8),
        # R22: TF=VIIa + Xa=TFPI
        RateConstantInfo(37, :TFVIIa_XaTFPI_k,        "TF=VIIa + Xa=TFPI → inhibited",             "M⁻¹s⁻¹",  5.0e7),
        # R23–R27: ATIII inhibition
        RateConstantInfo(38, :Xa_ATIII_k,              "Xa + ATIII → Xa=ATIII",                     "M⁻¹s⁻¹",  1.5e3),
        RateConstantInfo(39, :mIIa_ATIII_k,            "mIIa + ATIII → mIIa=ATIII",                 "M⁻¹s⁻¹",  7.1e3),
        RateConstantInfo(40, :IXa_ATIII_k,             "IXa + ATIII → IXa=ATIII",                   "M⁻¹s⁻¹",  4.9e2),
        RateConstantInfo(41, :IIa_ATIII_k,             "IIa + ATIII → IIa=ATIII",                   "M⁻¹s⁻¹",  7.1e3),
        RateConstantInfo(42, :TFVIIa_ATIII_k,          "TF=VIIa + ATIII → inhibited",               "M⁻¹s⁻¹",  2.3e2),
    ]
end

# ======================================================================================== #
# HockinMannTM rate constant metadata
# ======================================================================================== #

function rate_constant_table(::Type{HockinMannTM})

    # Base is identical to HM2002 (indices 1–42)
    base = rate_constant_table(HockinMann2002)
    table = copy(base)

    # TM/PC pathway extensions (43–53)
    # NOTE: HockinMannTM uses a different index order than BZ2012 for TM/PC rates
    append!(table, [
        RateConstantInfo(43, :TM_IIa_kon,              "IIa + TM → IIa=TM (on)",                    "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(44, :TM_IIa_koff,             "IIa=TM → IIa + TM (off)",                   "s⁻¹",     0.33),
        RateConstantInfo(45, :TM_IIa_PC_kon,           "IIa=TM + PC → IIa=TM=PC (on)",              "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(46, :TM_IIa_PC_koff,          "IIa=TM=PC → IIa=TM + PC (off)",             "s⁻¹",     100.0),
        RateConstantInfo(47, :PC_activation_kcat,       "IIa=TM=PC → APC (kcat)",                    "s⁻¹",     0.41),
        RateConstantInfo(48, :APC_Va_kon,              "APC + Va → APC=Va (on)",                     "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(49, :APC_Va_koff,             "APC=Va → APC + Va (off)",                    "s⁻¹",     0.7),
        RateConstantInfo(50, :APC_Va_kcat,             "APC=Va → Va_i (Arg506 kcat)",                "s⁻¹",     1.0),
        RateConstantInfo(51, :APC_VIIIa_k,             "APC + VIIIa → VIIIa_i (lumped)",             "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(52, :APC_XaVa_k,              "APC + Xa=Va → Xa + Va_i (lumped)",           "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(53, :APC_IXaVIIIa_k,          "APC + IXa=VIIIa → IXa + VIIIa_i (lumped)",  "M⁻¹s⁻¹",  1.0e8),
    ])

    return table
end

# ======================================================================================== #
# HockinMannBZ2012 rate constant metadata
# ======================================================================================== #

function rate_constant_table(::Type{HockinMannBZ2012})

    # Start from HM2002 base (indices 1–42), override BZ2012 modifications
    base = rate_constant_table(HockinMann2002)

    # BZ2012 modifications to base rate constants
    bz_overrides = Dict(
        27 => RateConstantInfo(27, :prothrombinase_koff,  "Xa=Va dissoc (off)",             "s⁻¹",     0.075),
        28 => RateConstantInfo(28, :prothrombinase_kon,   "Xa + Va (on)",                   "M⁻¹s⁻¹",  1.5e8),
        32 => RateConstantInfo(32, :mIIa_conversion_k,    "mIIa + Xa=Va → IIa",             "M⁻¹s⁻¹",  2.3e8),
        38 => RateConstantInfo(38, :Xa_ATIII_k,           "Xa + ATIII → Xa=ATIII",           "M⁻¹s⁻¹",  4.2e3),
    )

    table = RateConstantInfo[]
    for rc in base
        if haskey(bz_overrides, rc.index)
            push!(table, bz_overrides[rc.index])
        else
            push!(table, rc)
        end
    end

    # BZ2012 extensions (indices 43–64)
    append!(table, [
        # TM/PC pathway (43–48)
        RateConstantInfo(43, :TM_IIa_koff,             "TM=IIa / TM=mIIa dissoc (off)",            "s⁻¹",     0.33),
        RateConstantInfo(44, :TM_IIa_kon,              "TM + IIa/mIIa (on)",                        "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(45, :TM_IIa_PC_koff,          "TM=IIa=PC dissoc (off)",                    "s⁻¹",     100.0),
        RateConstantInfo(46, :TM_IIa_PC_kon,           "TM=IIa + PC (on)",                          "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(47, :PC_activation_kcat,       "TM=IIa=PC → APC (kcat)",                    "s⁻¹",     0.41),
        RateConstantInfo(48, :TM_IIa_ATIII_k,          "TM=IIa + ATIII → inhibited",                "M⁻¹s⁻¹",  7.1e3),

        # APC/Va pathway (49–53)
        RateConstantInfo(49, :APC_Va_koff,             "APC=Va dissoc (off)",                        "s⁻¹",     0.7),
        RateConstantInfo(50, :APC_Va_kon,              "APC + Va (on)",                              "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(51, :APC_Va_Arg506_kcat,      "APC=Va → Va5 (Arg506 kcat)",                 "s⁻¹",     1.0),
        RateConstantInfo(52, :APC_Va_Arg306_kcat,      "APC=Va → Va3 (Arg306 kcat)",                 "s⁻¹",     0.192),
        RateConstantInfo(53, :Va3_spontaneous_dissoc,   "Va3/Va53 → HCF + LCA1",                     "s⁻¹",     0.028),

        # Prothrombinase with cleaved Va (54–59)
        RateConstantInfo(54, :Xa_cleavedVa_koff,       "Xa + Va5/Va3/Va53 dissoc (off)",              "s⁻¹",     0.15),
        RateConstantInfo(55, :Xa_Va5_II_kcat,          "Xa=Va5=II → mIIa (kcat)",                    "s⁻¹",     10.3),
        RateConstantInfo(56, :Xa_Va3_II_kcat,          "Xa=Va3=II / Xa=Va53=II → mIIa (kcat)",       "s⁻¹",     10.3),
        RateConstantInfo(57, :Xa_Va5_mIIa_k,          "Xa=Va5 + mIIa → IIa",                        "M⁻¹s⁻¹",  4.6e7),
        RateConstantInfo(58, :Xa_Va3_mIIa_k,          "Xa=Va3/Va53 + mIIa → IIa",                   "M⁻¹s⁻¹",  4.6e7),
        RateConstantInfo(59, :Xa_cleavedVa_spont_dissoc, "Xa=Va3(=II)/Xa=Va53(=II) spontaneous dissoc", "s⁻¹", 0.0035),

        # Additional reactions (60–64)
        RateConstantInfo(60, :IXa_X_k,                 "IXa + X → Xa (Butenas)",                     "M⁻¹s⁻¹",  5.7e3),
        RateConstantInfo(61, :mIIa_V_k,               "mIIa + V → Va (Orfeo)",                      "M⁻¹s⁻¹",  3.0e6),
        RateConstantInfo(62, :II_Va_koff,              "II=Va dissoc (off)",                          "s⁻¹",     70.0),
        RateConstantInfo(63, :II_Va_kon,               "II + Va (on)",                                "M⁻¹s⁻¹",  1.0e8),
        RateConstantInfo(64, :Xa_Va5_APC_k,            "Xa=Va5 + APC → Xa=Va53 + APC",               "M⁻¹s⁻¹",  4.05e6),
    ])

    return table
end
