# ======================================================================================== #
# HockinMannBZ2012.jl — Full Brummel-Ziedins et al. (2012) coagulation model
# 58 species, 70 chemical expressions, 64 rate constants
#
# Reference: Brummel-Ziedins KE, Orfeo T, Callas PW, Gissel M, Mann KG, Bovill EG.
#   "The Prothrombotic Phenotypes in Familial Protein C Deficiency Are Differentiated
#    by Computational Modeling of Thrombin Generation."
#   PLoS ONE 7(9): e44378, 2012. doi:10.1371/journal.pone.0044378
#
# Extends HockinMann2002 (reactions 1–31, rate constants 1–42) with:
#   - TM/PC pathway: TM binding to IIa and mIIa, PC activation (Doyle/Cote refs)
#   - Detailed APC inactivation of Va: random-order cleavage at Arg506 and Arg306,
#     partially active intermediates Va5, Va3, Va53 (Bravo et al. 2012)
#   - Prothrombinase complexes with partially cleaved Va (reduced activity)
#   - Additional reactions: IXa+X→Xa, mIIa+V→Va, II+Va↔II=Va, APC cleaves Xa=Va5
#
# Rate constants 1–42 from Hockin et al. (2002), with modifications noted in Table S3.
# Rate constants 43–48 from Doyle et al. / Cote et al. (TM binding).
# Rate constants 49–59, 62–64 from Bravo et al. (2012) (APC pathway).
# Rate constant 60 from Butenas et al. (IXa activation of X).
# Rate constant 61 from Orfeo et al. (mIIa activation of V).
# ======================================================================================== #

"""
    HockinMannBZ2012 <: AbstractCoagulationModel

Full Brummel-Ziedins et al. (2012) coagulation model with protein C pathway.
58 species, 70 chemical expressions, 64 rate constants.
Includes detailed APC-mediated Va inactivation with random-order Arg506/Arg306
cleavage, partially active intermediates, and prothrombinase complexes with
cleaved Va species. Also includes TM binding to both IIa and mIIa.
"""
struct HockinMannBZ2012 <: AbstractCoagulationModel end

# ======================================================================================== #
# Species — 58 total
# ======================================================================================== #

const _BZ2012_SPECIES = [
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
    # --- TM/PC core species (35–40) ---
    "TM",               # 35
    "TM_IIa",           # 36 - TM=IIa complex
    "PC",               # 37
    "TM_IIa_PC",        # 38 - TM=IIa=PC ternary complex
    "APC",              # 39
    "TM_mIIa",          # 40 - TM=mIIa complex
    # --- APC/Va inactivation intermediates (41–52) ---
    "APC_Va",           # 41 - APC=Va enzyme-substrate complex
    "Va5",              # 42 - Va cleaved at Arg506 (partially active)
    "Va3",              # 43 - Va cleaved at Arg306 (partially active)
    "Va53",             # 44 - Va cleaved at both Arg506+Arg306
    "APC_Va5",          # 45 - APC=Va5 complex
    "APC_Va3",          # 46 - APC=Va3 complex
    "HCF",              # 47 - Heavy chain fragment (inactive)
    "LCA1",             # 48 - Light chain A1 fragment (inactive)
    "APC_LCA1",         # 49 - APC=LCA1 (product inhibition)
    "TM_IIa_APC",       # 50 - TM=IIa=APC complex
    "TM_mIIa_PC",       # 51 - TM=mIIa=PC ternary complex
    # --- Prothrombinase with partially cleaved Va (52–58) ---
    "Xa_Va5",           # 52 - Xa=Va5 (reduced prothrombinase)
    "Xa_Va3",           # 53 - Xa=Va3 (reduced prothrombinase)
    "Xa_Va5_II",        # 54 - Xa=Va5=II
    "Xa_Va3_II",        # 55 - Xa=Va3=II
    "Xa_Va53",          # 56 - Xa=Va53
    "Xa_Va53_II",       # 57 - Xa=Va53=II
    "II_Va",            # 58 - II=Va complex (prothrombin–Va)
]

species_names(::Type{HockinMannBZ2012}) = _BZ2012_SPECIES
num_species(::Type{HockinMannBZ2012}) = 58
num_rates(::Type{HockinMannBZ2012}) = 64
thrombin_indices(::Type{HockinMannBZ2012}) = (idx_IIa=7, idx_mIIa=25)

# ======================================================================================== #
# Rate constants — 64 total (Table S3)
# ======================================================================================== #

function default_rate_constants(::Type{HockinMannBZ2012})::Vector{Float64}
    p = zeros(64)

    # --- Base HM2002 rate constants (1–42), with BZ2012 modifications ---
    p[1]  = 3.1e-3;   p[2]  = 3.2e6        # R1: TF + VII ↔ TF=VII
    p[3]  = 3.1e-3;   p[4]  = 2.3e7        # R2: TF + VIIa ↔ TF=VIIa
    p[5]  = 4.4e5                            # R3: TF=VIIa + VII → VIIa
    p[6]  = 1.3e7                            # R4: Xa + VII → VIIa
    p[7]  = 2.3e4                            # R5: IIa + VII → VIIa
    p[8]  = 1.05;     p[9]  = 2.5e7; p[10] = 6.0    # R6: extrinsic Xase
    p[11] = 19.0;     p[12] = 2.2e7                  # R7: product inhibition
    p[13] = 2.4;      p[14] = 1.0e7; p[15] = 1.8    # R8: IX activation
    p[16] = 7.5e3                            # R9: Xa + II → IIa
    p[17] = 2.0e7                            # R10: IIa + VIII → VIIIa
    p[18] = 5.0e-3;   p[19] = 1.0e7        # R11: intrinsic Xase assembly
    p[20] = 1.0e-3;   p[21] = 1.0e8; p[22] = 8.2    # R12: intrinsic Xase
    p[23] = 2.2e4;    p[24] = 6.0e-3                 # R13: VIIIa A2 dissociation
    p[25] = 1.0e-3                           # R14-15: VIIIa dissoc from complexes
    p[26] = 2.0e7                            # R16: IIa + V → Va
    # NOTE: BZ2012 modified prothrombinase assembly rates vs original HM2002
    p[27] = 0.075;    p[28] = 1.5e8                  # R17: Xa + Va ↔ Xa=Va (BZ2012: 0.075/1.5e8)
    p[29] = 103.0;    p[30] = 1.0e8; p[31] = 63.5   # R18: prothrombinase catalysis
    # NOTE: BZ2012 modified mIIa conversion rate
    p[32] = 2.3e8                            # R19: mIIa + Xa=Va → IIa (BZ2012: 2.3e8)
    p[33] = 3.6e-4;   p[34] = 9.0e5                  # R20: Xa + TFPI
    p[35] = 1.1e-4;   p[36] = 3.2e8                  # R21: TF=VIIa=Xa + TFPI
    p[37] = 5.0e7                            # R22: TF=VIIa + Xa=TFPI
    # NOTE: BZ2012 modified ATIII rates
    p[38] = 4.2e3                            # R23: Xa + ATIII (BZ2012: 4.2e3)
    p[39] = 7.1e3                            # R24: mIIa + ATIII
    p[40] = 4.9e2                            # R25: IXa + ATIII
    p[41] = 7.1e3                            # R26: IIa + ATIII
    p[42] = 2.3e2                            # R27: TF=VIIa + ATIII

    # --- TM/PC pathway (43–48, from Doyle/Cote) ---
    p[43] = 0.33                             # R32/R59: TM=IIa/TM=mIIa dissoc (s⁻¹)
    p[44] = 1.0e8                            # R32/R59: TM + IIa/mIIa assoc (M⁻¹s⁻¹)
    p[45] = 100.0                            # R33/R60: TM=IIa=PC / TM=mIIa=PC dissoc (s⁻¹)
    p[46] = 1.0e8                            # R33/R60: TM=IIa + PC assoc (M⁻¹s⁻¹)
    p[47] = 0.41                             # R34/R61: TM=IIa=PC → APC kcat (s⁻¹)
    p[48] = 7.1e3                            # R35/R62: TM=IIa + ATIII (M⁻¹s⁻¹)

    # --- APC/Va pathway (49–53, from Bravo et al.) ---
    p[49] = 0.7                              # R36–R45: APC=Va(species) dissoc (s⁻¹)
    p[50] = 1.0e8                            # R36–R45: APC + Va(species) assoc (M⁻¹s⁻¹)
    p[51] = 1.0                              # R37/R41: APC=Va → Va5 / APC=Va3 → Va53 kcat (s⁻¹, Arg506)
    p[52] = 0.192                            # R38/R42: APC=Va → Va3 / APC=Va5 → Va53 kcat (s⁻¹, Arg306)
    p[53] = 0.028                            # R43-44: Va3/Va53 → HCF + LCA1 spontaneous dissoc (s⁻¹)

    # --- Prothrombinase with cleaved Va (54–59) ---
    p[54] = 0.15                             # R47-48/R63: Xa + Va5/Va3/Va53 dissoc (s⁻¹)
    # p[28] reused for Xa + Va5/Va3/Va53 assoc (1.5e8 M⁻¹s⁻¹, same as R17)
    p[55] = 10.3                             # R50: Xa=Va5=II → mIIa kcat (s⁻¹)
    p[56] = 10.3                             # R52/R65: Xa=Va3=II / Xa=Va53=II → mIIa kcat (s⁻¹)
    p[57] = 4.6e7                            # R53: Xa=Va5 + mIIa → IIa (M⁻¹s⁻¹)
    p[58] = 4.6e7                            # R54/R66: Xa=Va3/Va53 + mIIa → IIa (M⁻¹s⁻¹)
    p[59] = 0.0035                           # R55-56/R67-68: Xa=Va3(=II) / Xa=Va53(=II) spontaneous dissoc (s⁻¹)

    # --- Additional reactions (60–64) ---
    p[60] = 5.7e3                            # R57: IXa + X → Xa (M⁻¹s⁻¹, Butenas)
    p[61] = 3.0e6                            # R58: mIIa + V → Va (M⁻¹s⁻¹, Orfeo)
    p[62] = 70.0                             # R69: II=Va dissoc (s⁻¹)
    p[63] = 1.0e8                            # R69: II + Va assoc (M⁻¹s⁻¹)
    p[64] = 4.05e6                           # R70: Xa=Va5 + APC → Xa=Va53 + APC (M⁻¹s⁻¹)

    return p
end

# ======================================================================================== #
# Initial conditions
# ======================================================================================== #

function default_initial_conditions(::Type{HockinMannBZ2012};
    TF_concentration::Float64 = 5e-12,
    TM_concentration::Float64 = 1.0e-9,
    PC_concentration::Float64 = 65e-9,
)::Vector{Float64}

    u0 = zeros(58)

    # --- Base HM2002 initial conditions (Table III / BZ2012 Table 1 physiological mean) ---
    u0[1]  = TF_concentration  # TF — BZ2012 uses 5 pM default
    u0[2]  = 1.0e-8            # VII = 10 nM
    u0[4]  = 1.0e-10           # VIIa = 0.1 nM
    u0[8]  = 1.6e-7            # X = 160 nM
    u0[11] = 9.0e-8            # IX = 90 nM
    u0[14] = 1.4e-6            # II = 1.4 µM
    u0[15] = 7.0e-10           # VIII = 0.7 nM
    u0[21] = 2.0e-8            # V = 20 nM
    u0[26] = 2.5e-9            # TFPI = 2.5 nM
    u0[29] = 3.4e-6            # ATIII = 3.4 µM (note: BZ2012 Table 1 says 3.6 µM physiol.)

    # --- TM/PC pathway ---
    u0[35] = TM_concentration  # TM (default 1 nM, paper estimate for medium veins)
    u0[37] = PC_concentration  # PC = 65 nM (BZ2012 Table 1 physiological mean)

    return u0
end

# ======================================================================================== #
# ODE right-hand side — 70 reactions
# ======================================================================================== #

function rhs!(du, u, p, t, ::Type{HockinMannBZ2012})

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
    # u[30]–u[34]: ATIII complexes (terminal)
    TM              = u[35]
    TM_IIa          = u[36]
    PC              = u[37]
    TM_IIa_PC       = u[38]
    APC             = u[39]
    TM_mIIa         = u[40]
    APC_Va          = u[41]
    Va5             = u[42]
    Va3             = u[43]
    Va53            = u[44]
    APC_Va5         = u[45]
    APC_Va3         = u[46]
    HCF             = u[47]
    LCA1            = u[48]
    APC_LCA1        = u[49]
    TM_IIa_APC      = u[50]
    TM_mIIa_PC      = u[51]
    Xa_Va5          = u[52]
    Xa_Va3          = u[53]
    Xa_Va5_II       = u[54]
    Xa_Va3_II       = u[55]
    Xa_Va53         = u[56]
    Xa_Va53_II      = u[57]
    II_Va           = u[58]

    # =================================================================================== #
    # Reaction rates
    # =================================================================================== #

    # --- R1–R27: Base HM2002 reactions (using BZ2012 rate constants) ---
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

    # --- R32: TM + IIa ↔ TM=IIa ---
    r32f = p[44] * TM * IIa;         r32r = p[43] * TM_IIa

    # --- R33: TM=IIa + PC ↔ TM=IIa=PC ---
    r33f = p[46] * TM_IIa * PC;      r33r = p[45] * TM_IIa_PC

    # --- R34: TM=IIa=PC → TM=IIa + APC ---
    r34 = p[47] * TM_IIa_PC

    # --- R35: TM=IIa + ATIII → IIa=ATIII + TM ---
    r35 = p[48] * TM_IIa * ATIII

    # --- R36: APC + Va ↔ APC=Va ---
    r36f = p[50] * APC * Va;          r36r = p[49] * APC_Va

    # --- R37: APC=Va → APC + Va5 (Arg506 cleavage) ---
    r37 = p[51] * APC_Va

    # --- R38: APC=Va → APC + Va3 (Arg306 cleavage) ---
    r38 = p[52] * APC_Va

    # --- R39: APC + Va5 ↔ APC=Va5 ---
    r39f = p[50] * APC * Va5;         r39r = p[49] * APC_Va5

    # --- R40: APC + Va3 ↔ APC=Va3 ---
    r40f = p[50] * APC * Va3;         r40r = p[49] * APC_Va3

    # --- R41: APC=Va3 → APC + Va53 (Arg506 cleavage of Va3) ---
    r41 = p[51] * APC_Va3

    # --- R42: APC=Va5 → APC + Va53 (Arg306 cleavage of Va5) ---
    r42 = p[52] * APC_Va5

    # --- R43: Va3 → HCF + LCA1 (spontaneous dissociation) ---
    r43 = p[53] * Va3

    # --- R44: Va53 → HCF + LCA1 (spontaneous dissociation) ---
    r44 = p[53] * Va53

    # --- R45: APC + LCA1 ↔ APC=LCA1 (product inhibition) ---
    r45f = p[50] * APC * LCA1;        r45r = p[49] * APC_LCA1

    # --- R46: APC + TM=IIa ↔ TM=IIa=APC ---
    r46f = p[46] * APC * TM_IIa;      r46r = p[45] * TM_IIa_APC

    # --- R47: Xa + Va5 ↔ Xa=Va5 ---
    r47f = p[28] * Xa * Va5;           r47r = p[54] * Xa_Va5

    # --- R48: Xa + Va3 ↔ Xa=Va3 ---
    r48f = p[28] * Xa * Va3;           r48r = p[54] * Xa_Va3

    # --- R49: Xa=Va5 + II ↔ Xa=Va5=II ---
    r49f = p[30] * Xa_Va5 * II;        r49r = p[29] * Xa_Va5_II

    # --- R50: Xa=Va5=II → Xa=Va5 + mIIa ---
    r50 = p[55] * Xa_Va5_II

    # --- R51: Xa=Va3 + II ↔ Xa=Va3=II ---
    r51f = p[30] * Xa_Va3 * II;        r51r = p[29] * Xa_Va3_II

    # --- R52: Xa=Va3=II → Xa=Va3 + mIIa ---
    r52 = p[56] * Xa_Va3_II

    # --- R53: Xa=Va5 + mIIa → IIa + Xa=Va5 ---
    r53 = p[57] * Xa_Va5 * mIIa

    # --- R54: Xa=Va3 + mIIa → IIa + Xa=Va3 ---
    r54 = p[58] * Xa_Va3 * mIIa

    # --- R55: Xa=Va3 → HCF + LCA1 + Xa (spontaneous dissociation) ---
    r55 = p[59] * Xa_Va3

    # --- R56: Xa=Va3=II → HCF + LCA1 + Xa + II ---
    r56 = p[59] * Xa_Va3_II

    # --- R57: IXa + X → IXa + Xa ---
    r57 = p[60] * IXa * X

    # --- R58: mIIa + V → mIIa + Va ---
    r58 = p[61] * mIIa * V

    # --- R59: TM + mIIa ↔ TM=mIIa ---
    r59f = p[44] * TM * mIIa;         r59r = p[43] * TM_mIIa

    # --- R60: TM=mIIa + PC ↔ TM=mIIa=PC ---
    r60f = p[46] * TM_mIIa * PC;      r60r = p[45] * TM_mIIa_PC

    # --- R61: TM=mIIa=PC → TM=mIIa + APC ---
    r61 = p[47] * TM_mIIa_PC

    # --- R62: TM=mIIa + ATIII → mIIa=ATIII + TM ---
    r62 = p[48] * TM_mIIa * ATIII

    # --- R63: Xa + Va53 ↔ Xa=Va53 ---
    r63f = p[28] * Xa * Va53;          r63r = p[54] * Xa_Va53

    # --- R64: Xa=Va53 + II ↔ Xa=Va53=II ---
    r64f = p[30] * Xa_Va53 * II;       r64r = p[29] * Xa_Va53_II

    # --- R65: Xa=Va53=II → Xa=Va53 + mIIa ---
    r65 = p[56] * Xa_Va53_II

    # --- R66: Xa=Va53 + mIIa → IIa + Xa=Va53 ---
    r66 = p[58] * Xa_Va53 * mIIa

    # --- R67: Xa=Va53 → HCF + LCA1 + Xa ---
    r67 = p[59] * Xa_Va53

    # --- R68: Xa=Va53=II → HCF + LCA1 + Xa + II ---
    r68 = p[59] * Xa_Va53_II

    # --- R69: II + Va ↔ II=Va ---
    r69f = p[63] * II * Va;            r69r = p[62] * II_Va

    # --- R70: Xa=Va5 + APC → Xa=Va53 + APC (catalytic) ---
    r70 = p[64] * Xa_Va5 * APC

    # =================================================================================== #
    # Species balances
    # =================================================================================== #

    # TF (1)
    du[1] = -r1f + r1r - r2f + r2r

    # VII (2)
    du[2] = -r1f + r1r - r3 - r4 - r5

    # TF_VII (3)
    du[3] = r1f - r1r

    # VIIa (4)
    du[4] = -r2f + r2r + r3 + r4 + r5

    # TF_VIIa (5)
    du[5] = r2f - r2r - r6f + r6r + r6c - r7f + r7r - r8f + r8r + r8c - r22 - r27

    # Xa (6) — freed from Xa=Va3/Va53 dissoc, prothrombinase disruption
    du[6] = (r6c - r7f + r7r + r12c - r17f + r17r - r20f + r20r - r23
             - r47f + r47r - r48f + r48r - r63f + r63r
             + r55 + r56 + r57 + r67 + r68)

    # IIa (7) — from Xa+II, mIIa conversion via all prothrombinase variants; sinks: ATIII, TM binding
    du[7] = r9 + r19 + r53 + r54 + r66 - r26 - r32f + r32r

    # X (8)
    du[8] = -r6f + r6r - r12f + r12r + r14 - r57

    # TF_VIIa_X (9)
    du[9] = r6f - r6r - r6c

    # TF_VIIa_Xa (10)
    du[10] = r7f - r7r - r21f + r21r

    # IX (11)
    du[11] = -r8f + r8r

    # TF_VIIa_IX (12)
    du[12] = r8f - r8r - r8c

    # IXa (13)
    du[13] = r8c - r11f + r11r + r14 + r15 - r25

    # II (14) — bound by all prothrombinase variants + II=Va complex
    du[14] = -r9 - r18f + r18r - r49f + r49r - r51f + r51r - r64f + r64r + r56 + r68 - r69f + r69r

    # VIII (15)
    du[15] = -r10

    # VIIIa (16)
    du[16] = r10 - r11f + r11r - r13f + r13r

    # IXa_VIIIa (17)
    du[17] = r11f - r11r - r12f + r12r + r12c - r15

    # IXa_VIIIa_X (18)
    du[18] = r12f - r12r - r12c - r14

    # VIIIa1_L (19)
    du[19] = r13f - r13r + r14 + r15

    # VIIIa2 (20)
    du[20] = r13f - r13r + r14 + r15

    # V (21) — activated by both IIa and mIIa
    du[21] = -r16 - r58

    # Va (22) — complex formation, APC binding, II=Va binding
    du[22] = r16 + r58 - r17f + r17r - r36f + r36r - r69f + r69r

    # Xa_Va (23)
    du[23] = r17f - r17r - r18f + r18r + r18c

    # Xa_Va_II (24)
    du[24] = r18f - r18r - r18c

    # mIIa (25) — produced by all prothrombinase variants, consumed by TM, ATIII, conversion
    du[25] = r18c + r50 + r52 + r65 - r19 - r53 - r54 - r66 - r24 - r59f + r59r

    # TFPI (26)
    du[26] = -r20f + r20r - r21f + r21r

    # Xa_TFPI (27)
    du[27] = r20f - r20r - r22

    # TF_VIIa_Xa_TFPI (28)
    du[28] = r21f - r21r + r22

    # ATIII (29) — consumed by all ATIII reactions including TM complexes
    du[29] = -r23 - r24 - r25 - r26 - r27 - r35 - r62

    # Xa_ATIII (30)
    du[30] = r23

    # mIIa_ATIII (31) — from free mIIa and TM=mIIa
    du[31] = r24 + r62

    # IXa_ATIII (32)
    du[32] = r25

    # IIa_ATIII (33) — from free IIa and TM=IIa
    du[33] = r26 + r35

    # TF_VIIa_ATIII (34)
    du[34] = r27

    # TM (35) — released when TM=IIa/TM=mIIa react with ATIII
    du[35] = -r32f + r32r - r59f + r59r + r35 + r62

    # TM_IIa (36)
    du[36] = r32f - r32r - r33f + r33r + r34 - r35 - r46f + r46r

    # PC (37)
    du[37] = -r33f + r33r - r60f + r60r

    # TM_IIa_PC (38)
    du[38] = r33f - r33r - r34

    # APC (39)
    du[39] = (r34 + r61 - r36f + r36r + r37 + r38
              - r39f + r39r + r41 + r42
              - r40f + r40r
              - r45f + r45r - r46f + r46r)

    # TM_mIIa (40)
    du[40] = r59f - r59r - r60f + r60r + r61 - r62

    # APC_Va (41)
    du[41] = r36f - r36r - r37 - r38

    # Va5 (42)
    du[42] = r37 - r39f + r39r - r47f + r47r

    # Va3 (43)
    du[43] = r38 - r40f + r40r - r43 - r48f + r48r

    # Va53 (44)
    du[44] = r41 + r42 - r44 - r63f + r63r

    # APC_Va5 (45)
    du[45] = r39f - r39r - r42

    # APC_Va3 (46)
    du[46] = r40f - r40r - r41

    # HCF (47) — terminal fragment
    du[47] = r43 + r44 + r55 + r56 + r67 + r68

    # LCA1 (48)
    du[48] = r43 + r44 + r55 + r56 + r67 + r68 - r45f + r45r

    # APC_LCA1 (49)
    du[49] = r45f - r45r

    # TM_IIa_APC (50)
    du[50] = r46f - r46r

    # TM_mIIa_PC (51)
    du[51] = r60f - r60r - r61

    # Xa_Va5 (52) — reduced prothrombinase
    du[52] = r47f - r47r - r49f + r49r + r50 - r70

    # Xa_Va3 (53) — reduced prothrombinase
    du[53] = r48f - r48r - r51f + r51r + r52 - r55

    # Xa_Va5_II (54)
    du[54] = r49f - r49r - r50

    # Xa_Va3_II (55)
    du[55] = r51f - r51r - r52 - r56

    # Xa_Va53 (56)
    du[56] = r63f - r63r - r64f + r64r + r65 + r70 - r67

    # Xa_Va53_II (57)
    du[57] = r64f - r64r - r65 - r68

    # II_Va (58)
    du[58] = r69f - r69r

    return nothing
end
