# ======================================================================================== #
# HockinMannTM.jl — Hockin/Mann (2002) + Thrombomodulin / Protein C pathway (simplified)
# 42 species, 33 chemical expressions, 53 rate constants
#
# Extends the base HockinMann2002 model with:
#   R28: IIa + TM ↔ IIa_TM                       (thrombin–thrombomodulin complex)
#   R29: IIa_TM + PC → IIa_TM + APC               (protein C activation, catalytic)
#   R30: APC + Va → Va_i                            (free Va inactivation)
#   R31: APC + VIIIa → VIIIa_i                      (free VIIIa inactivation)
#   R32: APC + Xa_Va → Xa + Va_i                    (prothrombinase disruption)
#   R33: APC + IXa_VIIIa → IXa + VIIIa_i            (intrinsic tenase disruption)
#
# Rate constants for TM/PC from Brummel-Ziedins et al. (2012) PLoS ONE 7(9):e44378,
# Table S3 (Doyle/Cote refs 62-63 for TM binding, Bravo ref 42 for APC rates).
# Simplified: lumps detailed APC-mediated Va cleavage into single inactivation step.
# ======================================================================================== #

"""
    HockinMannTM <: AbstractCoagulationModel

Simplified Hockin/Mann (2002) + TM/protein C pathway.
42 species, 33 chemical expressions, 53 rate constants.
Two-step PC activation (IIa-TM binding then PC binding/catalysis) and explicit APC-Va
enzyme-substrate complex. VIIIa and complex inactivation lumped as second-order.
Rate constants from Brummel-Ziedins et al. (2012) Table S3.
For the full 70-reaction model with detailed Va cleavage intermediates, use HockinMannBZ2012.
"""
struct HockinMannTM <: AbstractCoagulationModel end

# ======================================================================================== #
# Species — base 34 + 6 new
# ======================================================================================== #

const _HMTM_SPECIES = [
    # --- Base HM2002 species (1–34, identical order) ---
    "TF",               # 1
    "VII",              # 2
    "TF_VII",           # 3
    "VIIa",             # 4
    "TF_VIIa",          # 5
    "Xa",               # 6
    "IIa",              # 7
    "X",                # 8
    "TF_VIIa_X",        # 9
    "TF_VIIa_Xa",       # 10
    "IX",               # 11
    "TF_VIIa_IX",       # 12
    "IXa",              # 13
    "II",               # 14
    "VIII",             # 15
    "VIIIa",            # 16
    "IXa_VIIIa",        # 17
    "IXa_VIIIa_X",      # 18
    "VIIIa1_L",         # 19
    "VIIIa2",           # 20
    "V",                # 21
    "Va",               # 22
    "Xa_Va",            # 23
    "Xa_Va_II",         # 24
    "mIIa",             # 25
    "TFPI",             # 26
    "Xa_TFPI",          # 27
    "TF_VIIa_Xa_TFPI",  # 28
    "ATIII",            # 29
    "Xa_ATIII",         # 30
    "mIIa_ATIII",       # 31
    "IXa_ATIII",        # 32
    "IIa_ATIII",        # 33
    "TF_VIIa_ATIII",    # 34
    # --- TM/PC pathway species (35–40) ---
    "TM",               # 35 - Thrombomodulin
    "IIa_TM",           # 36 - Thrombin–thrombomodulin complex
    "PC",               # 37 - Protein C
    "IIa_TM_PC",        # 38 - Thrombin–TM–PC ternary complex
    "APC",              # 39 - Activated protein C
    "APC_Va",           # 40 - APC–Va enzyme–substrate complex
    "Va_i",             # 41 - Inactivated factor Va (by APC)
    "VIIIa_i",          # 42 - Inactivated factor VIIIa (by APC)
]

species_names(::Type{HockinMannTM}) = _HMTM_SPECIES
num_species(::Type{HockinMannTM}) = 42
num_rates(::Type{HockinMannTM}) = 53
thrombin_indices(::Type{HockinMannTM}) = (idx_IIa=7, idx_mIIa=25)

# ======================================================================================== #
# Rate constants — Table II (1–42) + TM/PC pathway (43–49)
# ======================================================================================== #

function default_rate_constants(::Type{HockinMannTM})::Vector{Float64}
    p = zeros(53)

    # --- Base HM2002 rate constants (identical to HockinMann2002) ---
    p[1]  = 3.1e-3;   p[2]  = 3.2e6
    p[3]  = 3.1e-3;   p[4]  = 2.3e7
    p[5]  = 4.4e5
    p[6]  = 1.3e7
    p[7]  = 2.3e4
    p[8]  = 1.05;     p[9]  = 2.5e7; p[10] = 6.0
    p[11] = 19.0;     p[12] = 2.2e7
    p[13] = 2.4;      p[14] = 1.0e7; p[15] = 1.8
    p[16] = 7.5e3
    p[17] = 2.0e7
    p[18] = 5.0e-3;   p[19] = 1.0e7
    p[20] = 1.0e-3;   p[21] = 1.0e8; p[22] = 8.2
    p[23] = 2.2e4;    p[24] = 6.0e-3
    p[25] = 1.0e-3
    p[26] = 2.0e7
    p[27] = 0.2;      p[28] = 4.0e8
    p[29] = 103.0;    p[30] = 1.0e8; p[31] = 63.5
    p[32] = 1.5e7
    p[33] = 3.6e-4;   p[34] = 9.0e5
    p[35] = 1.1e-4;   p[36] = 3.2e8
    p[37] = 5.0e7
    p[38] = 1.5e3
    p[39] = 7.1e3
    p[40] = 4.9e2
    p[41] = 7.1e3
    p[42] = 2.3e2

    # --- TM/PC pathway rate constants (from BZ2012 Table S3) ---
    p[43] = 1.0e8     # R28 fwd: IIa + TM → IIa_TM        (association, M⁻¹s⁻¹, rate 44)
    p[44] = 0.33      # R28 rev: IIa_TM → IIa + TM         (dissociation, s⁻¹, rate 43)
    p[45] = 1.0e8     # R29 fwd: IIa_TM + PC → IIa_TM_PC   (association, M⁻¹s⁻¹, rate 46)
    p[46] = 100.0     # R29 rev: IIa_TM_PC → IIa_TM + PC   (dissociation, s⁻¹, rate 45)
    p[47] = 0.41      # R29 cat: IIa_TM_PC → IIa_TM + APC  (kcat, s⁻¹, rate 47)
    p[48] = 1.0e8     # R30: APC + Va → APC_Va              (association, M⁻¹s⁻¹, rate 50)
    p[49] = 0.7       # R30: APC_Va → APC + Va              (dissociation, s⁻¹, rate 49)
    p[50] = 1.0       # R30: APC_Va → APC + Va_i            (kcat Arg506 cleavage, s⁻¹, rate 51)
    p[51] = 1.0e8     # R31: APC + VIIIa → VIIIa_i          (lumped, M⁻¹s⁻¹)
    p[52] = 1.0e8     # R32: APC + Xa_Va → Xa + Va_i        (lumped, M⁻¹s⁻¹)
    p[53] = 1.0e8     # R33: APC + IXa_VIIIa → IXa + VIIIa_i (lumped, M⁻¹s⁻¹)

    return p
end

# ======================================================================================== #
# Initial conditions — Table III + TM/PC defaults
# ======================================================================================== #

function default_initial_conditions(::Type{HockinMannTM};
    TF_concentration::Float64 = 25e-12,
    TM_concentration::Float64 = 0.5e-9,
    PC_concentration::Float64 = 60e-9,
)::Vector{Float64}

    u0 = zeros(42)

    # --- Base HM2002 initial conditions (Table III) ---
    u0[1]  = TF_concentration  # TF
    u0[2]  = 1.0e-8            # VII = 10 nM
    u0[4]  = 1.0e-10           # VIIa = 0.1 nM
    u0[8]  = 1.6e-7            # X = 160 nM
    u0[11] = 9.0e-8            # IX = 90 nM
    u0[14] = 1.4e-6            # II = 1.4 µM
    u0[15] = 7.0e-10           # VIII = 0.7 nM
    u0[21] = 2.0e-8            # V = 20 nM
    u0[26] = 2.5e-9            # TFPI = 2.5 nM
    u0[29] = 3.4e-6            # ATIII = 3.4 µM

    # --- TM/PC pathway initial conditions ---
    u0[35] = TM_concentration  # TM — varied (default 0.5 nM)
    u0[37] = PC_concentration  # PC — physiological ~60 nM

    return u0
end

# ======================================================================================== #
# ODE right-hand side
# ======================================================================================== #

function rhs!(du, u, p, t, ::Type{HockinMannTM})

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
    # u[30]–u[34]: terminal products (Xa_ATIII, mIIa_ATIII, IXa_ATIII, IIa_ATIII, TF_VIIa_ATIII)
    TM              = u[35]
    IIa_TM          = u[36]
    PC              = u[37]
    IIa_TM_PC       = u[38]
    APC             = u[39]
    APC_Va          = u[40]
    # u[41]: Va_i,  u[42]: VIIIa_i — terminal products

    # --- Base HM2002 reaction rates (R1–R27, identical) ---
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

    # --- TM/PC pathway reaction rates (R28–R33) ---
    r28f = p[43] * IIa * TM;         r28r = p[44] * IIa_TM          # R28: IIa + TM ↔ IIa_TM
    r29f = p[45] * IIa_TM * PC;      r29r = p[46] * IIa_TM_PC       # R29 bind: IIa_TM + PC ↔ IIa_TM_PC
    r29c = p[47] * IIa_TM_PC                                         # R29 cat: IIa_TM_PC → IIa_TM + APC
    r30f = p[48] * APC * Va;          r30r = p[49] * APC_Va          # R30 bind: APC + Va ↔ APC_Va
    r30c = p[50] * APC_Va                                             # R30 cat: APC_Va → APC + Va_i
    r31  = p[51] * APC * VIIIa                                        # R31: APC + VIIIa → VIIIa_i (lumped)
    r32  = p[52] * APC * Xa_Va                                        # R32: APC + Xa_Va → Xa + Va_i (lumped)
    r33  = p[53] * APC * IXa_VIIIa                                    # R33: APC + IXa_VIIIa → IXa + VIIIa_i (lumped)

    # --- Species balances ---
    # Base species (modified where TM/PC pathway intersects)
    du[1]  = -r1f + r1r - r2f + r2r                                          # TF
    du[2]  = -r1f + r1r - r3 - r4 - r5                                       # VII
    du[3]  = r1f - r1r                                                         # TF_VII
    du[4]  = -r2f + r2r + r3 + r4 + r5                                       # VIIa
    du[5]  = r2f - r2r - r6f + r6r + r6c - r7f + r7r - r8f + r8r + r8c - r22 - r27  # TF_VIIa
    du[6]  = r6c - r7f + r7r + r12c - r17f + r17r - r20f + r20r - r23 + r32  # Xa (+r32: freed from Xa_Va)
    du[7]  = r9 + r19 - r26 - r28f + r28r                                    # IIa (−TM binding, +ATIII)
    du[8]  = -r6f + r6r - r12f + r12r + r14                                   # X
    du[9]  = r6f - r6r - r6c                                                   # TF_VIIa_X
    du[10] = r7f - r7r - r21f + r21r                                           # TF_VIIa_Xa
    du[11] = -r8f + r8r                                                        # IX
    du[12] = r8f - r8r - r8c                                                   # TF_VIIa_IX
    du[13] = r8c - r11f + r11r + r14 + r15 - r25 + r33                       # IXa (+r33: freed from IXa_VIIIa)
    du[14] = -r9 - r18f + r18r                                                # II
    du[15] = -r10                                                              # VIII
    du[16] = r10 - r11f + r11r - r13f + r13r - r31                            # VIIIa (−APC inactivation)
    du[17] = r11f - r11r - r12f + r12r + r12c - r15 - r33                     # IXa_VIIIa (−APC disruption)
    du[18] = r12f - r12r - r12c - r14                                          # IXa_VIIIa_X
    du[19] = r13f - r13r + r14 + r15                                           # VIIIa1_L
    du[20] = r13f - r13r + r14 + r15                                           # VIIIa2
    du[21] = -r16                                                              # V
    du[22] = r16 - r17f + r17r - r30f + r30r                                   # Va (−APC binding)
    du[23] = r17f - r17r - r18f + r18r + r18c - r32                           # Xa_Va (−APC disruption)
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

    # TM/PC pathway species
    du[35] = -r28f + r28r                                                      # TM
    du[36] = r28f - r28r - r29f + r29r + r29c                                 # IIa_TM
    du[37] = -r29f + r29r                                                      # PC
    du[38] = r29f - r29r - r29c                                                # IIa_TM_PC
    du[39] = r29c - r30f + r30r + r30c - r31 - r32 - r33                      # APC
    du[40] = r30f - r30r - r30c                                                # APC_Va
    du[41] = r30c + r32                                                        # Va_i (terminal product)
    du[42] = r31 + r33                                                         # VIIIa_i (terminal product)

    return nothing
end
