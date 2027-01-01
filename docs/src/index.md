# TNRKit

**Your one-stop-shop for Tensor Network Renormalization.**

# Package summary
TNRKit.jl aims to provide as many Tensor Network Renormalization methods as possible. Several models like the classical Ising, Potts and Six Vertex models are provided.

You can use TNRKit for calculating:
1. Partition functions (classical & quantum)
2. CFT data
3. Central charges

Many common TNR schemes have already been implemented:

**2D square tensor networks**
* [`TRG`](@ref) (Levin and Nave's Tensor Renormalization Group)
* [`BTRG`](@ref) (bond-weighted TRG)
* [`LoopTNR`](@ref) (entanglement filtering + loop optimization)
* [`SLoopTNR`](@ref) (c4 & inversion symmetric LoopTNR)
* [`GILTTNR`](@ref) (graph-independent local truncations + TRG)
* [`HOTRG`](@ref) (higher order TRG)
* [`ATRG`](@ref) (anisotropic TRG)

**2D square CTM methods**
* [`CTM`](@ref) (Corner Transfer Matrix)
* [`c4vCTM`](@ref) (c4v symmetric CTM)
* [`rCTM`](@ref) (reflection symmetric CTM)
* [`ctm_TRG`](@ref) (Corner Transfer Matrix environment + TRG)
* [`ctm_HOTRG`](@ref) (Corner Transfer Matrix environment + HOTRG)

**2D triangular CTM methods**
* [`c6vCTM_triangular`](@ref) (c6v symmetric CTM on the triangular lattice)
* [`CTM_triangular`](@ref) (CTM on the triangular lattice)

**2D honeycomb CTM methods**
* [`c3vCTM_honeycomb`](@ref) (c3v symmetric CTM on the honeycomb lattice)
* [`CTM_honeycomb`](@ref) (CTM on the honeycomb lattice)

**Impurity Methods**
* [`ImpurityTRG`](@ref)
* [`ImpurityHOTRG`](@ref) (moments of arbitrary order, see [Impurity methods: moments of the order parameter](@ref))
* [`ImpurityHOTRG_3D`](@ref) (moments of arbitrary order with 3D HOTRG, see [Impurity methods: moments of the order parameter](@ref))

**3D cubic tensor networks**
* [`ATRG_3D`](@ref) (anisotropic TRG)
* [`HOTRG_3D`](@ref) (higher order TRG)
* [`ThermalTNR`](@ref) (thermal TNR)

# Quick Start Guide
1. Choose a (TensorKit!) tensor that respects the leg-convention (see below)
2. Choose a TNR scheme
3. Choose a truncation scheme
4. Choose a stopping criterion

For example:
```julia
using TNRKit, TensorKit

T = classical_ising(ising_βc) # partition function of classical Ising model at the critical point
scheme = BTRG(T) # Bond-weighted TRG (excellent choice)
data = run!(scheme, truncrank(16), maxiter(25)) # max bond-dimension of 16, for 25 iterations
```
`data` now contains 26 norms of the tensor, 1 for every time the tensor was normalized. (By default there is a normalization step before the first coarse-graining step wich can be turned off by changing the kwarg `run!(...; finalize_beginning=false)`)

Using these norms you could, for example, calculate the free energy of the critical classical Ising model:
```Julia
f = free_energy(data, ising_βc) # -2.1096504926141826902647832
```
You could even compare to the exact value, as calculated by the [Onsager solution](https://en.wikipedia.org/wiki/Ising_model#:~:text=Onsager%27s%20exact%20solution):

```julia-repl
julia> abs((f - f_onsager) / f_onsager)
3.1e-07
```
Pretty impressive for a calculation that takes about 0.3s on a laptop.

## Impurity methods: moments of the order parameter
With [`ImpurityHOTRG`](@ref) the moments ``⟨m^k⟩`` of the (lattice averaged) order parameter can be calculated up to any order,
following [Morita et al. (2018)](@cite morita2019). Provide the impurity tensors of order 1 up to the highest order you need:
```julia
using TNRKit, TensorKit

β = 0.5
T = classical_ising(Trivial, β) # impurity methods need tensors without symmetry
T_imps = [classical_ising_impurity(β; order = k) for k in 1:4] # σ, σ², σ³, σ⁴
scheme = ImpurityHOTRG(T, T_imps)
data = run!(scheme, truncrank(16), maxiter(25))

m2 = impurity_moment(data, 2)  # ⟨m²⟩
m4 = impurity_moment(data, 4)  # ⟨m⁴⟩
U4 = binder_ratio(data)          # ⟨m⁴⟩ / ⟨m²⟩²
UL = binder_cumulant(data)       # 1 - ⟨m⁴⟩ / (3⟨m²⟩²)
```
Two impurity operators ``A`` and ``B`` can be used: the impurity tensors are then labelled by `(a, b)` for ``A^a B^b`` and given as a `Dict`, see [`ImpurityHOTRG`](@ref).
Then `impurity_moment(data, (a, b))` gives ``⟨A^a B^b⟩``. Often ``B`` is the complex conjugate of ``A``, e.g. ``A = ϕ`` and ``B = ϕ^†`` for a complex order parameter (complex ϕ⁴ or Potts), but ``A`` and ``B`` can be any two (unrelated) operators.
For a complex order parameter with ``B = A^*``, use `binder_ratio(data; conjugate = true)` and `binder_cumulant(data; conjugate = true)`.

The same works on the 3D cubic lattice with [`ImpurityHOTRG_3D`](@ref), e.g. for the 3D Ising model:
```julia
β = 0.22
T = classical_ising_3D(Trivial, β)
T_imps = [classical_ising_3D_impurity(β; order = k) for k in 1:4]
data = run!(ImpurityHOTRG_3D(T, T_imps), truncrank(6), maxiter(10))
U4 = binder_ratio(data)
```

## Verbosity
There are 3 levels of verbosity implemented in TNRKit:
- Level 0: no TNRKit messages whatsoever.
- Level 1: Info at beginning and end of the simulations (including information on why the simulation stopped, how long it took and how many iterations were performed).
- Level 2: Level 1 + info at every iteration about the last generated finalize output and the iteration number.
  
to choose the verbosity level, simply use `run!(...; verbosity=n)`. The default is `verbosity=1`.

## Included Models on the square lattice
TNRKit includes several common models out of the box.
- Ising model in 2D: `classical_ising(S, β; h=0)` where `S` can be `Trivial` or `Z2Irrep` to specify the symmetry.
- Ising model in 2D with impurities: `classical_ising_impurity(β; h=0, order=1)` (σ^order impurity).
- Ising model in 2D in the plaquette (spin) basis: `classical_ising_plaquette(β; h=0, Jx=1, Jy=1)`, with impurities `classical_ising_plaquette_impurity(β; order=1, staggered=false)` (m^order, or the staggered m_s^order) and `classical_ising_plaquette_energy_impurity(β; order=1)` (e^order). The legs are the spins, so every entry is a Boltzmann weight: `J < 0` (antiferromagnet) gives a real, non-negative tensor, and every impurity, including the staggered magnetisation, is a uniform on-site insertion.
- Ising model in 3D: `classical_ising_3D(S, β; h=0)` where `S` can be `Trivial` or `Z2Irrep` to specify the symmetry.
- Ising model in 3D with impurities: `classical_ising_3D_impurity(β; order=1)` (σ^order impurity, for `ImpurityHOTRG_3D`).
- Potts model in 2D: `classical_potts(S, q, β)`, where `S` can be `Trivial` or `ZNIrrep{q}` to specify the symmetry.
- Potts model in 2D with impurities: `classical_potts_impurity(q, β, k1, k2)` (m^k1 (m*)^k2 impurity).
- Potts model in 2D with an energy impurity: `classical_potts_plaquette_energy_impurity(q, β; order=1)` (e^order impurity).
- Six Vertex model: `sixvertex(S; T=Float64, a=1.0, b=1.0, c=1.0)` where `S` can be `Trivial`, `U1Irrep` or `CU1Irrep` to specify the symmetry and `T` can be any number type (default is `Float64`).
- Eight Vertex model: `eightvertex(S; T=Float64, a=1.0, b=1.0, c=1.0, d=1.0)` where `S` can be `Trivial`, `Z2Irrep` or `D4Irrep` to specify the symmetry and `T` can be any number type (default is `Float64`).
- Sixteen Vertex model: `sixteenvertex(S; T=Float64, a=1.0, b=1.0, c=1.0, d=1.0, e=1.0, f=1.0, g=1.0, h=1.0)` where `S` can be `Trivial` or `Z2Irrep` to specify the symmetry and `T` can be any number type (default is `Float64`).
- Vertex models with impurities: `vertex_polarization_impurity(; order=(1, 0), staggered=false, a, ..., h)` (p_x^nx p_y^ny, or the staggered polarisation) and `vertex_energy_impurity(; order=1, a, ..., h)` (ε^order with ε = -ln w).
- Clock model: `classical_clock(S, q, β)` where `S` can be `Trivial`, `ZNIrrep{q}` or `DNIrrep{q}` to specify the symmetry.
- ZN Gauge theory in 3D: `ZN_gaugetheory_dual(N, β)` where `N` is the order of the gauge group.
- XY model in 2D: `classical_XY(S, β, charge_trunc)` where `S` can be `U1Irrep` or `CU1Irrep` to specify the symmetry.
- Blume-Capel model: `classical_blume_capel(S, β, Δ; h=0)` where `S` can be `Trivial` or `Z2Irrep` to specify the symmetry. Defaults to the tricritical point `(blume_capel_βt, blume_capel_Δt)`.
- Blume-Emery-Griffiths model: `classical_blume_emery_griffiths(S, β, K, Δ; h=0)` where `S` can be `Trivial` or `Z2Irrep` to specify the symmetry.
- Real $\phi^4$ model: `phi4_real(S, K, μ0, λ, h)` where `S` can be `Trivial` or `Z2Irrep` to specify the symmetry.
- Real $\phi^4$ model with impurities: `phi4_real_imp(S, K, μ0, λ, n, h)` (ϕ^n impurity), `phi4_real_imp1(S, K, μ0, λ, h)` and `phi4_real_imp2(S, K, μ0, λ, h)` where `S` is `Trivial`.
- Complex $\phi^4$ model: `phi4_complex(S, K, μ0, λ)` where `S` can be `Trivial`, `Z2Irrep ⊠ Z2Irrep`, `U1Irrep` or `CU1Irrep` (O(2)) to specify the symmetry.
- Complex $\phi^4$ model with impurities: `phi4_complex_imp(S, K, μ0, λ, a, b)` (ϕ^a (ϕ†)^b impurity) where `S` is `Trivial`.
- Gross-Neveu model: `gross_neveu_start(S, μ, m, g)` where `S` can be `FermionParity` to specify the symmetry.

## Included Models on the triangular lattice
TNRKit includes several common models out of the box.
- Ising model: `classical_ising_triangular(S, β; h=0)` where `S` can be `Trivial` or `Z2Irrep` to specify the symmetry.

## Included Models on the honeycomb lattice
TNRKit includes several common models out of the box.
- Ising model: `classical_ising_honeycomb(S, β; h=0)` where `S` can be `Trivial` or `Z2Irrep` to specify the symmetry.
  
If you want to implement your own model you must respect the leg-convention assumed by all TNRKit schemes.

## Leg-convention
All the schemes assume that the input tensor lives in the space $V_1 \otimes V_2 \leftarrow V_3 \otimes V_4$ and that the legs are ordered in the following way:
```
     3
     |
     v
     |
1-<--┼--<-4
     |
     v
     |
     2
```

The 3D scheme(s) assume that the input tensor lives in the space $V_{\text{D}} \otimes V_{\text{U}} \prime \leftarrow V_{\text{N}} \otimes V_{\text{E}} \otimes V_{\text{S}} \prime \otimes V_{\text{W}} \prime$.

Where D, U, N, E, S, W stand for Down, Up, North, East, South and West.