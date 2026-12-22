"""
    blume_capel_βt

Inverse temperature of the tricritical point of the 2D square lattice Blume-Capel model with `J = 1`.

# References
* [Qian et al. Phys. Rev. E 72, 056132 (2005)](@cite qian2005) (original determination)
* [Blöte and Deng Phys. Rev. E 99, 062133 (2019)](@cite blote2019)

See also: [`blume_capel_Δt`](@ref), [`classical_blume_capel`](@ref).
"""
const blume_capel_βt = 1.6431759

"""
    blume_capel_Δt

Crystal field of the tricritical point of the 2D square lattice Blume-Capel model with `J = 1`.

# References
* [Qian et al. Phys. Rev. E 72, 056132 (2005)](@cite qian2005) (original determination)
* [Blöte and Deng Phys. Rev. E 99, 062133 (2019)](@cite blote2019)

See also: [`blume_capel_βt`](@ref), [`classical_blume_capel`](@ref).
"""
const blume_capel_Δt = 3.2301797 / 1.6431759

# Dense partition function tensor of the spin-1 Blume-Emery-Griffiths model, obtained from
# the character expansion of the bond weight in the basis f₀(s) = 1, f₂(s) = s², f₁(s) = s:
#   exp(βJ s s' + βK s² s'²) = Σₙ λₙ fₙ(s) fₙ(s').
# Each leg carries √|λₙ| and the sign of λₙ is put on the domain legs (3 and 4) only,
# such that every bond gets it exactly once and the tensor stays real.
# The basis is ordered as (n = 0, 2, 1): the even ℤ₂ sectors first, then the odd sector.
function blume_emery_griffiths_tensor(β::Real, J::Real, K::Real, Δ::Real, h::Real; T::Type{<:Number} = Float64)
    ns = (0, 2, 1)
    λ = Dict(0 => 1.0, 1 => exp(β * K) * sinh(β * J), 2 => exp(β * K) * cosh(β * J) - 1)

    A = zeros(T, 3, 3, 3, 3)
    for I in CartesianIndices(A)
        n = map(i -> ns[i], Tuple(I))
        p = count(==(1), n)
        w = 2 * exp(-β * Δ) * (iseven(p) ? cosh(β * h) : sinh(β * h)) + all(iszero, n)
        A[I] = w * prod(sqrt(abs(λ[m])) for m in n) * sign(λ[n[3]]) * sign(λ[n[4]])
    end
    return A
end

"""
    classical_blume_emery_griffiths(β::Real, K::Real, Δ::Real; kwargs...)
    classical_blume_emery_griffiths(::Type{Trivial}, β::Real, K::Real, Δ::Real; T::Type{<:Number} = Float64, J = 1.0, h = 0.0)
    classical_blume_emery_griffiths(::Type{Z2Irrep}, β::Real, K::Real, Δ::Real; T::Type{<:Number} = Float64, J = 1.0, h = 0.0)

Constructs the partition function tensor for a 2D square lattice
for the classical spin-1 Blume-Emery-Griffiths model with inverse temperature `β`,
biquadratic coupling `K`, crystal field `Δ` and external magnetic field `h`:

```math
H = -J \\sum_{⟨i,j⟩} s_i s_j - K \\sum_{⟨i,j⟩} s_i^2 s_j^2 + Δ \\sum_i s_i^2 - h \\sum_i s_i, \\qquad s_i ∈ \\{-1, 0, 1\\}.
```

Compatible with no symmetry for `h ≠ 0` or with explicit ℤ₂ symmetry for `h = 0`.
Defaults to ℤ₂ symmetry if the symmetry type is not provided.

For `K = 0` this reduces to the Blume-Capel model, see [`classical_blume_capel`](@ref).

### Examples
```julia
    classical_blume_emery_griffiths(1.0, 0.5, 1.0)                     # ℤ₂ symmetric
    classical_blume_emery_griffiths(Trivial, 1.0, 0.5, 1.0; h = 0.1)   # no symmetry, with magnetic field
```

See also: [`classical_blume_capel`](@ref).
"""
function classical_blume_emery_griffiths(β::Real, K::Real, Δ::Real; kwargs...)
    return classical_blume_emery_griffiths(Z2Irrep, β, K, Δ; kwargs...)
end
function classical_blume_emery_griffiths(::Type{Trivial}, β::Real, K::Real, Δ::Real; T::Type{<:Number} = Float64, J = 1.0, h = 0.0)
    A = blume_emery_griffiths_tensor(β, J, K, Δ, h; T = T)
    V = ℂ^3
    return TensorMap(A, V ⊗ V ← V ⊗ V)
end
function classical_blume_emery_griffiths(::Type{Z2Irrep}, β::Real, K::Real, Δ::Real; T::Type{<:Number} = Float64, J = 1.0, h = 0.0)
    @assert h == 0.0 "External magnetic field is not compatible with ℤ₂ symmetry"
    A = blume_emery_griffiths_tensor(β, J, K, Δ, h; T = T)
    V = ℤ₂Space(0 => 2, 1 => 1)
    return TensorMap(A, V ⊗ V ← V ⊗ V)
end

"""
    classical_blume_capel(; kwargs...)
    classical_blume_capel(β::Real, Δ::Real; kwargs...)
    classical_blume_capel(::Type{Trivial}, β::Real, Δ::Real; T::Type{<:Number} = Float64, J = 1.0, h = 0.0)
    classical_blume_capel(::Type{Z2Irrep}, β::Real, Δ::Real; T::Type{<:Number} = Float64, J = 1.0, h = 0.0)

Constructs the partition function tensor for a 2D square lattice
for the classical spin-1 Blume-Capel model with inverse temperature `β`,
crystal field `Δ` and external magnetic field `h`:

```math
H = -J \\sum_{⟨i,j⟩} s_i s_j + Δ \\sum_i s_i^2 - h \\sum_i s_i, \\qquad s_i ∈ \\{-1, 0, 1\\}.
```

Compatible with no symmetry for `h ≠ 0` or with explicit ℤ₂ symmetry for `h = 0`.
Defaults to ℤ₂ symmetry and the tricritical point `(β, Δ) = (blume_capel_βt, blume_capel_Δt)` if the symmetry type and parameters are not provided.

This is the Blume-Emery-Griffiths model with `K = 0`, see [`classical_blume_emery_griffiths`](@ref).

### Examples
```julia
    classical_blume_capel()                              # default: ℤ₂ symmetric at the tricritical point
    classical_blume_capel(Trivial)                       # no symmetry at the tricritical point
    classical_blume_capel(Trivial, 1.0, 1.0; h = 0.1)    # no symmetry, with magnetic field
```

See also: [`blume_capel_βt`](@ref), [`blume_capel_Δt`](@ref).
"""
function classical_blume_capel(β::Real, Δ::Real; kwargs...)
    return classical_blume_capel(Z2Irrep, β, Δ; kwargs...)
end
classical_blume_capel(; kwargs...) = classical_blume_capel(blume_capel_βt, blume_capel_Δt; kwargs...)
classical_blume_capel(S::Type{<:Sector}; kwargs...) = classical_blume_capel(S, blume_capel_βt, blume_capel_Δt; kwargs...)
function classical_blume_capel(S::Type{<:Sector}, β::Real, Δ::Real; kwargs...)
    return classical_blume_emery_griffiths(S, β, 0.0, Δ; kwargs...)
end
