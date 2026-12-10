# ======================================================================================== #
# HockinMann2002.jl — Base Hockin/Mann (2002) coagulation model
# 34 species, 27 chemical expressions, 42 rate constants
# Reference: Hockin MF et al. J Biol Chem. 2002;277(21):18322-18333
#
# Rate constants p[i] correspond to Table II "Rate no. i" exactly.
# Paper convention for equilibria <n1-n2>: p[n1]=reverse, p[n2]=forward.
# ======================================================================================== #

"""
    HockinMann2002 <: AbstractCoagulationModel

Base Hockin/Mann (2002) model of TF-initiated coagulation.
34 species, 27 chemical expressions, 42 frozen literature rate constants.
Includes TFPI and AT-III inhibition. Does NOT include thrombomodulin/protein C or FXI.
"""
struct HockinMann2002 <: AbstractCoagulationModel end

# ======================================================================================== #
# Species
# ======================================================================================== #

const _HM2002_SPECIES = [
    "TF",               # 1  - Tissue Factor
    "VII",              # 2  - Factor VII
    "TF_VII",           # 3  - TF=VII complex
    "VIIa",             # 4  - Factor VIIa
    "TF_VIIa",          # 5  - TF=VIIa complex
    "Xa",               # 6  - Factor Xa
    "IIa",              # 7  - Thrombin (Factor IIa)
    "X",                # 8  - Factor X
    "TF_VIIa_X",        # 9  - TF=VIIa=X complex
    "TF_VIIa_Xa",       # 10 - TF=VIIa=Xa complex
    "IX",               # 11 - Factor IX
    "TF_VIIa_IX",       # 12 - TF=VIIa=IX complex
    "IXa",              # 13 - Factor IXa
    "II",               # 14 - Prothrombin (Factor II)
    "VIII",             # 15 - Factor VIII
    "VIIIa",            # 16 - Factor VIIIa
    "IXa_VIIIa",        # 17 - IXa=VIIIa (intrinsic factor Xase)
    "IXa_VIIIa_X",      # 18 - IXa=VIIIa=X complex
    "VIIIa1_L",         # 19 - VIIIa A1 subunit (with light chain)
    "VIIIa2",           # 20 - VIIIa A2 subunit
    "V",                # 21 - Factor V
    "Va",               # 22 - Factor Va
    "Xa_Va",            # 23 - Xa=Va (prothrombinase)
    "Xa_Va_II",         # 24 - Xa=Va=II complex
    "mIIa",             # 25 - Meizothrombin
    "TFPI",             # 26 - Tissue Factor Pathway Inhibitor
    "Xa_TFPI",          # 27 - Xa=TFPI complex
    "TF_VIIa_Xa_TFPI",  # 28 - TF=VIIa=Xa=TFPI complex
    "ATIII",            # 29 - Antithrombin III
    "Xa_ATIII",         # 30 - Xa=ATIII complex
    "mIIa_ATIII",       # 31 - mIIa=ATIII complex
    "IXa_ATIII",        # 32 - IXa=ATIII complex
    "IIa_ATIII",        # 33 - IIa=ATIII complex
    "TF_VIIa_ATIII",    # 34 - TF=VIIa=ATIII complex
]

species_names(::Type{HockinMann2002}) = _HM2002_SPECIES
num_species(::Type{HockinMann2002}) = 34
num_rates(::Type{HockinMann2002}) = 42
thrombin_indices(::Type{HockinMann2002}) = (idx_IIa=7, idx_mIIa=25)

# ======================================================================================== #
# Rate constants — Table II
# ======================================================================================== #

function default_rate_constants(::Type{HockinMann2002})::Vector{Float64}
    p = zeros(42)
    p[1]  = 3.1e-3;   p[2]  = 3.2e6        # Line 1: TF + VII <1-2> TF=VII
    p[3]  = 3.1e-3;   p[4]  = 2.3e7        # Line 2: TF + VIIa <3-4> TF=VIIa
    p[5]  = 4.4e5                            # Line 3: TF=VIIa + VII -> VIIa
    p[6]  = 1.3e7                            # Line 4: Xa + VII -> VIIa
    p[7]  = 2.3e4                            # Line 5: IIa + VII -> VIIa
    p[8]  = 1.05;     p[9]  = 2.5e7; p[10] = 6.0    # Line 6: extrinsic Xase
    p[11] = 19.0;     p[12] = 2.2e7                  # Line 7: product inhibition
    p[13] = 2.4;      p[14] = 1.0e7; p[15] = 1.8    # Line 8: IX activation
    p[16] = 7.5e3                            # Line 9: Xa + II -> IIa
    p[17] = 2.0e7                            # Line 10: IIa + VIII -> VIIIa
    p[18] = 5.0e-3;   p[19] = 1.0e7        # Line 11: intrinsic Xase assembly
    p[20] = 1.0e-3;   p[21] = 1.0e8; p[22] = 8.2    # Line 12: intrinsic Xase
    p[23] = 2.2e4;    p[24] = 6.0e-3                 # Line 13: VIIIa A2 dissociation
    p[25] = 1.0e-3                           # Lines 14-15: VIIIa dissoc from complexes
    p[26] = 2.0e7                            # Line 16: IIa + V -> Va
    p[27] = 0.2;      p[28] = 4.0e8                  # Line 17: prothrombinase assembly
    p[29] = 103.0;    p[30] = 1.0e8; p[31] = 63.5   # Line 18: prothrombinase catalysis
    p[32] = 1.5e7                            # Line 19: mIIa -> IIa
    p[33] = 3.6e-4;   p[34] = 9.0e5                  # Line 20: Xa + TFPI
    p[35] = 1.1e-4;   p[36] = 3.2e8                  # Line 21: TF=VIIa=Xa + TFPI
    p[37] = 5.0e7                            # Line 22: TF=VIIa + Xa=TFPI
    p[38] = 1.5e3                            # Line 23: Xa + ATIII
    p[39] = 7.1e3                            # Line 24: mIIa + ATIII
    p[40] = 4.9e2                            # Line 25: IXa + ATIII
    p[41] = 7.1e3                            # Line 26: IIa + ATIII
    p[42] = 2.3e2                            # Line 27: TF=VIIa + ATIII
    return p
end

# ======================================================================================== #
# Initial conditions — Table III
# ======================================================================================== #

function default_initial_conditions(::Type{HockinMann2002}; TF_concentration::Float64=25e-12)::Vector{Float64}
    u0 = zeros(34)
    u0[1]  = TF_concentration  # TF — varied
    u0[2]  = 1.0e-8            # VII = 10 nM
    u0[4]  = 1.0e-10           # VIIa = 0.1 nM
    u0[8]  = 1.6e-7            # X = 160 nM
    u0[11] = 9.0e-8            # IX = 90 nM
    u0[14] = 1.4e-6            # II = 1.4 µM
    u0[15] = 7.0e-10           # VIII = 0.7 nM
    u0[21] = 2.0e-8            # V = 20 nM
    u0[26] = 2.5e-9            # TFPI = 2.5 nM
    u0[29] = 3.4e-6            # ATIII = 3.4 µM
    return u0
end

# ======================================================================================== #
# ODE right-hand side
# ======================================================================================== #

function rhs!(du, u, p, t, ::Type{HockinMann2002})

    # --- Unpack state variables ---
    TF              = u[1]
    VII             = u[2]
    TF_VII          = u[3]
    VIIa            = u[4]
    TF_VIIa         = u[5]
    Xa              = u[6]
    IIa             = u[7]
    X               = u[8]
    TF_VIIa_X       = u[9]
    TF_VIIa_Xa      = u[10]
    IX              = u[11]
    TF_VIIa_IX      = u[12]
    IXa             = u[13]
    II              = u[14]
    VIII            = u[15]
    VIIIa           = u[16]
    IXa_VIIIa       = u[17]
    IXa_VIIIa_X     = u[18]
    VIIIa1_L        = u[19]
    VIIIa2          = u[20]
    V               = u[21]
    Va              = u[22]
    Xa_Va           = u[23]
    Xa_Va_II        = u[24]
    mIIa            = u[25]
    TFPI            = u[26]
    Xa_TFPI         = u[27]
    TF_VIIa_Xa_TFPI = u[28]
    ATIII           = u[29]

    # --- Reaction rates (p[i] = Table II rate no. i) ---
    r1f = p[2] * TF * VII;           r1r = p[1] * TF_VII
    r2f = p[4] * TF * VIIa;         r2r = p[3] * TF_VIIa
    r3  = p[5] * TF_VIIa * VII
    r4  = p[6] * Xa * VII
    r5  = p[7] * IIa * VII
    r6f = p[9] * TF_VIIa * X;       r6r = p[8] * TF_VIIa_X;        r6c = p[10] * TF_VIIa_X
    r7f = p[12] * TF_VIIa * Xa;     r7r = p[11] * TF_VIIa_Xa
    r8f = p[14] * TF_VIIa * IX;     r8r = p[13] * TF_VIIa_IX;      r8c = p[15] * TF_VIIa_IX
    r9  = p[16] * Xa * II
    r10 = p[17] * IIa * VIII
    r11f = p[19] * VIIIa * IXa;     r11r = p[18] * IXa_VIIIa
    r12f = p[21] * IXa_VIIIa * X;   r12r = p[20] * IXa_VIIIa_X;    r12c = p[22] * IXa_VIIIa_X
    r13f = p[24] * VIIIa;           r13r = p[23] * VIIIa1_L * VIIIa2
    r14  = p[25] * IXa_VIIIa_X
    r15  = p[25] * IXa_VIIIa
    r16  = p[26] * IIa * V
    r17f = p[28] * Xa * Va;          r17r = p[27] * Xa_Va
    r18f = p[30] * Xa_Va * II;       r18r = p[29] * Xa_Va_II;       r18c = p[31] * Xa_Va_II
    r19  = p[32] * mIIa * Xa_Va
    r20f = p[34] * Xa * TFPI;        r20r = p[33] * Xa_TFPI
    r21f = p[36] * TF_VIIa_Xa * TFPI; r21r = p[35] * TF_VIIa_Xa_TFPI
    r22  = p[37] * TF_VIIa * Xa_TFPI
    r23  = p[38] * Xa * ATIII
    r24  = p[39] * mIIa * ATIII
    r25  = p[40] * IXa * ATIII
    r26  = p[41] * IIa * ATIII
    r27  = p[42] * TF_VIIa * ATIII

    # --- Species balances ---
    du[1]  = -r1f + r1r - r2f + r2r                                          # TF
    du[2]  = -r1f + r1r - r3 - r4 - r5                                       # VII
    du[3]  = r1f - r1r                                                         # TF_VII
    du[4]  = -r2f + r2r + r3 + r4 + r5                                       # VIIa
    du[5]  = r2f - r2r - r6f + r6r + r6c - r7f + r7r - r8f + r8r + r8c - r22 - r27  # TF_VIIa
    du[6]  = r6c - r7f + r7r + r12c - r17f + r17r - r20f + r20r - r23        # Xa
    du[7]  = r9 + r19 - r26                                                    # IIa
    du[8]  = -r6f + r6r - r12f + r12r + r14                                   # X
    du[9]  = r6f - r6r - r6c                                                   # TF_VIIa_X
    du[10] = r7f - r7r - r21f + r21r                                           # TF_VIIa_Xa
    du[11] = -r8f + r8r                                                        # IX
    du[12] = r8f - r8r - r8c                                                   # TF_VIIa_IX
    du[13] = r8c - r11f + r11r + r14 + r15 - r25                             # IXa
    du[14] = -r9 - r18f + r18r                                                # II
    du[15] = -r10                                                              # VIII
    du[16] = r10 - r11f + r11r - r13f + r13r                                  # VIIIa
    du[17] = r11f - r11r - r12f + r12r + r12c - r15                           # IXa_VIIIa
    du[18] = r12f - r12r - r12c - r14                                          # IXa_VIIIa_X
    du[19] = r13f - r13r + r14 + r15                                           # VIIIa1_L
    du[20] = r13f - r13r + r14 + r15                                           # VIIIa2
    du[21] = -r16                                                              # V
    du[22] = r16 - r17f + r17r                                                 # Va
    du[23] = r17f - r17r - r18f + r18r + r18c                                 # Xa_Va
    du[24] = r18f - r18r - r18c                                                # Xa_Va_II
    du[25] = r18c - r19 - r24                                                  # mIIa
    du[26] = -r20f + r20r - r21f + r21r                                       # TFPI
    du[27] = r20f - r20r - r22                                                 # Xa_TFPI
    du[28] = r21f - r21r + r22                                                 # TF_VIIa_Xa_TFPI
    du[29] = -r23 - r24 - r25 - r26 - r27                                    # ATIII
    du[30] = r23                                                               # Xa_ATIII
    du[31] = r24                                                               # mIIa_ATIII
    du[32] = r25                                                               # IXa_ATIII
    du[33] = r26                                                               # IIa_ATIII
    du[34] = r27                                                               # TF_VIIa_ATIII

    return nothing
end
