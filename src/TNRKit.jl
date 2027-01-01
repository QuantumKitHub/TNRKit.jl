module TNRKit
using TensorKit, LinearAlgebra
using TensorKitSectors
using MatrixAlgebraKit
using MatrixAlgebraKit: TruncationStrategy
using LoggingExtras, Printf
using KrylovKit
using OptimKit, Zygote
using DocStringExtensions
using SpecialFunctions
using FastGaussQuadrature
using QuadGK
using Roots
using Base.Threads
using Combinatorics: permutations
import TensorKitTensors.SpinOperators as SO
import TensorKitTensors.FermionOperators as FO

# stop criteria
include("utility/stopping.jl")
export maxiter, convcrit
export trivial_convcrit

# schemes
include("schemes/tnrscheme.jl")
include("schemes/trg.jl")
include("schemes/btrg.jl")
include("schemes/hotrg.jl")
include("schemes/hotrg3d.jl")
include("schemes/atrg.jl")
include("schemes/atrg3d.jl")
include("schemes/gilttnr.jl")

# CTM methods
include("schemes/ctm/utility.jl")
include("schemes/ctm/c4vctm.jl")
include("schemes/ctm/rctm.jl")
include("schemes/ctm/ctm_trg.jl")
include("schemes/ctm/ctm_hotrg.jl")
include("schemes/ctm/onesite_ctm.jl")
include("schemes/ctm/sublattice_ctm.jl")
include("schemes/ctm/triangular.jl")
include("schemes/ctm/ctm_triangular.jl")
include("schemes/ctm/c6vctm_triangular.jl")
include("schemes/ctm/honeycomb.jl")
include("schemes/ctm/ctm_honeycomb.jl")
include("schemes/ctm/c3vctm_honeycomb.jl")

# Impurity methods
include("schemes/impuritytrg.jl")
include("schemes/impurityhotrg.jl")
include("schemes/impurityhotrg3d.jl")

# Correlation methods
include("schemes/correlationhotrg.jl")

#Thermal TNR
include("schemes/ttnr.jl")

# Loop Methods
include("schemes/looptnr.jl")
include("schemes/symmetric_looptnr.jl")
export classical_ising_inv # Ising model with all legs in codomain

export TNRScheme

export TRG
export BTRG
export HOTRG
export HOTRG_3D
export ATRG
export ATRG_3D
export GILTTNR
export ThermalTNR

export CTM
export Sublattice_CTM
export c4vCTM
export rCTM
export ctm_TRG
export ctm_HOTRG
export lnz
export c6vCTM_triangular
export CTM_triangular
export c3vCTM_honeycomb
export CTM_honeycomb

export ImpurityTRG
export ImpurityHOTRG
export ImpurityHOTRG_3D

export CorrelationHOTRG

export LoopTNR, LoopParameters
export SLoopTNR

export run!

# models
include("models/ising.jl")
include("models/ising_triangular.jl")
include("models/ising_honeycomb.jl")
include("models/ising_plaquette.jl")
export classical_ising, ising_βc, f_onsager, ising_cft_exact,
    ising_βc_3D, classical_ising_3D, ising_3D_free_energy_htse,
    classical_ising_impurity, classical_ising_3D_impurity, ising_anisotropic_βc, f_onsager_anisotropic,
    classical_ising_triangular, ising_βc_triangular, f_onsager_triangular,
    classical_ising_honeycomb, ising_βc_honeycomb, f_onsager_honeycomb,
    classical_ising_plaquette, classical_ising_plaquette_impurity, classical_ising_plaquette_energy_impurity

include("models/gross-neveu.jl")
export gross_neveu_start

include("models/sixvertex.jl")
export sixvertex

include("models/eightvertex.jl")
export eightvertex

include("models/sixteenvertex.jl")
export sixteenvertex, vertex_polarization_impurity, vertex_energy_impurity

include("models/potts.jl")
export classical_potts, potts_βc, classical_potts_impurity, classical_potts_plaquette_energy_impurity

include("models/clock.jl")
export classical_clock, ZN_gauge_theory_dual

include("models/XY.jl")
export classical_XY, XY_βc

include("models/blume-emery-griffiths.jl")
export classical_blume_capel, classical_blume_emery_griffiths, blume_capel_βt, blume_capel_Δt

include("models/phi4_real.jl")
export phi4_real, phi4_real_imp, phi4_real_imp1, phi4_real_imp2

include("models/phi4_complex.jl")
export phi4_complex, phi4_complex_imp, phi4_complex_impϕ, phi4_complex_impϕdag, phi4_complex_impϕabs, phi4_complex_impϕ2, phi4_complex_all

include("models/quantum_1D.jl")
export gate_to_tensor, vertical_stack_exp, vertical_stack_linear
export quantum_ising_chain, kitaev_chain

# utility functions
include("utility/free_energy.jl")
export free_energy

include("utility/observables.jl")
export impurity_moment, binder_ratio, binder_cumulant

include("utility/structuredvector.jl")

include("utility/transfer_matrix.jl")
include("utility/cft.jl")
export CFTData, extract_tau_and_c

include("utility/gs_degeneracy.jl")
export ground_state_degeneracy, gu_wen_ratio

include("utility/finalize.jl")
export Finalizer, two_by_two_Finalizer, finalize!, finalize_two_by_two!, finalize_cftdata!, finalize_central_charge!,
    finalize_groundstatedegeneracy!, CFT_Finalizer, GSDegeneracy_Finalizer, guwenratio_Finalizer

include("utility/cdl.jl")
export cdl_tensor

include("utility/projectors.jl")
include("utility/entropies.jl")
export VN_entropy, loop_entropy

include("utility/blocking.jl")
export block_tensors

include("utility/network_value.jl")

end
