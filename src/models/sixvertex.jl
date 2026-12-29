"""
    sixvertex(; kwargs...)
    sixvertex(::Type{Trivial}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0)
    sixvertex(::Type{U1Irrep}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0)
    sixvertex(::Type{CU1Irrep}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0)

Constructs the partition function tensor for the six-vertex model with a given symmetry type and coupling constants `a`, `b`, and `c`.
Compatible with no symmetry, U(1) symmetry, or CU(1) symmetry on each of its spaces.

# Vertices
Each leg carries an arrow: index 1 (`+`) points right/up, index 2 (`-`) points left/down.
The signs below each vertex are the arrows on legs `(1, 2, 3, 4)` of `T[1 2; 3 4]`.
```
   legs                  a                           b                           c

     3             ↑           ↓               ↑           ↓               ↑           ↓
     |             |           |               |           |               |           |
 1 --┼-- 4      →--┼--→     ←--┼--←         ←--┼--←     →--┼--→         →--┼--←     ←--┼--→
     |             |           |               |           |               |           |
     2             ↑           ↓               ↑           ↓               ↓           ↑

                (++++)      (----)          (-++-)      (+--+)          (+-+-)      (-+-+)
```
- `a`, `b`: both lines pass straight through, with equal (`a`) or opposite (`b`) signs.
- `c`: both lines reverse direction.

Every vertex has two arrows in and two arrows out (the ice rule).

# Defaults
    - T: Float64
    - symmetry: CU1Irrep
    - a: 1.0
    - b: 1.0
    - c: 1.0

# Examples
```julia
    sixvertex() # Default symmetry is `CU1Irrep`, coupling constants are `a = 1.0`, `b = 1.0`, `c = 1.0`.
    sixvertex(Trivial) # No symmetry with default coupling constants.
    sixvertex(ComplexF64, U1Irrep; a = 2.0, b = 3.0, c = 4.0) # U1 symmetry with custom coupling constants and element type.
```

Note: The free energy density can depend on the boundary conditions, because the ice rule lets the boundary constrain the bulk.
For example, at `a = b = c = 1` it is `-3/2 * log(4/3) ≈ -0.432` for periodic boundary conditions,
but `-log(3√3/4) ≈ -0.262` for domain-wall boundary conditions.
"""
function sixvertex(; kwargs...)
    return sixvertex(CU1Irrep; kwargs...)
end
function sixvertex(::Type{Trivial}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0)
    T_arr = T[
        a 0 0 0
        0 c b 0
        0 b c 0
        0 0 0 a
    ]
    return TensorMap(T_arr, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)
end
function sixvertex(::Type{U1Irrep}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0)
    pspace = U1Space(-1 // 2 => 1, 1 // 2 => 1)
    mpo = zeros(T, pspace ⊗ pspace, pspace ⊗ pspace)
    block(mpo, Irrep[U₁](0)) .= [c b; b c]
    block(mpo, Irrep[U₁](1)) .= reshape([a], (1, 1))
    block(mpo, Irrep[U₁](-1)) .= reshape([a], (1, 1))
    return mpo
end
function sixvertex(::Type{CU1Irrep}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0)
    pspace = CU1Space(1 // 2 => 1)
    mpo = zeros(T, pspace ⊗ pspace, pspace ⊗ pspace)
    block(mpo, Irrep[CU₁](0, 0)) .= reshape([b + c], (1, 1))
    block(mpo, Irrep[CU₁](0, 1)) .= reshape([-b + c], (1, 1))
    block(mpo, Irrep[CU₁](1, 2)) .= reshape([a], (1, 1))
    return mpo
end
