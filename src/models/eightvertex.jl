"""
    eightvertex(; kwargs...)
    eightvertex(::Type{Trivial}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0, d = 1.0)
    eightvertex(::Type{Z2Irrep}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0, d = 1.0)
    eightvertex(::Type{D4Irrep}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0, d = 1.0)

Constructs the partition function tensor for the eight-vertex model with a given symmetry type and coupling constants `a`, `b`, `c` and `d`.
Compatible with no symmetry, Z2 symmetry, or D4 symmetry (for the Z2 x Z2 symmetry of the tensor) on each of its spaces.

# Vertices
Each leg carries an arrow: value 1 (`+`) points right/up, value 2 (`-`) points left/down.
The signs below each vertex are the arrows on legs `(1, 2, 3, 4)` of `T[1 2; 3 4]`.
```
   legs                  a                           b

     3             ↑           ↓               ↑           ↓
     |             |           |               |           |
 1 --┼-- 4      →--┼--→     ←--┼--←         ←--┼--←     →--┼--→
     |             |           |               |           |
     2             ↑           ↓               ↑           ↓

                (++++)      (----)          (-++-)      (+--+)

                         c                           d
                                              (sink)     (source)
                   ↑           ↓               ↓           ↑
                   |           |               |           |
                →--┼--←     ←--┼--→         →--┼--←     ←--┼--→
                   |           |               |           |
                   ↓           ↑               ↑           ↓

                (+-+-)      (-+-+)          (++--)      (--++)
```
- `a`, `b`: both horizontal and vertical lines pass straight through, with equal (`a`) or opposite (`b`) signs.
- `c`: two arrows in, two out, with both horizontal and vertical lines reversing direction.
- `d`: all four arrows in (sink) or all four out (source). Setting `d = 0` gives the six-vertex model.

# Defaults
    - T: Float64
    - symmetry: D4Irrep
    - a: 1.0
    - b: 1.0
    - c: 1.0
    - d: 1.0

# Examples
```julia
    eightvertex() # Default symmetry is `D4Irrep`, coupling constants are `a = 1.0`, `b = 1.0`, `c = 1.0` and `d = 1.0`.
    eightvertex(Trivial) # No symmetry with default coupling constants.
    eightvertex(D4Irrep; T = ComplexF64, a = 2.0, b = 3.0, c = 4.0, d = 5.0) # D4 symmetry with custom coupling constants and element type.
```

Note: The free energy density does not depend on the boundary conditions if all weights are strictly positive.
It can when some weights vanish, e.g. in the six-vertex limit `d = 0` (see [`sixvertex`](@ref)).
"""
function eightvertex(; kwargs...)
    return eightvertex(D4Irrep; kwargs...)
end
function eightvertex(::Type{Trivial}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0, d = 1.0)
    T_arr = T[
        a 0 0 d
        0 c b 0
        0 b c 0
        d 0 0 a
    ]
    return TensorMap(T_arr, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)
end
function eightvertex(::Type{Z2Irrep}; T::Type{<:Number} = Float64, a = 1.0, b = 1.0, c = 1.0, d = 1.0)
    pspace = Z2Space([0 => 1, 1 => 1])
    T_arr = T[
        a 0 0 d
        0 c b 0
        0 b c 0
        d 0 0 a
    ]

    return TensorMap(T_arr, pspace ⊗ pspace ← pspace ⊗ pspace)
end
function eightvertex(
        ::Type{D4Irrep}; T::Type{<:Number} = Float64,
        a = 1.0, b = 1.0, c = 1.0, d = 1.0
    )
    # each leg: the 2-dim irrep (j = 1), basis (v⁺, v⁻) = (arrow +, arrow −)
    pspace = Vect[D4Irrep](D4Irrep(1) => 1)
    mpo = zeros(T, pspace ⊗ pspace ← pspace ⊗ pspace)

    # E ⊗ E = A₁ ⊕ A₂ ⊕ B₁ ⊕ B₂, every block 1×1
    block(mpo, D4Irrep(0, false)) .= c + b   # (|+−⟩ + |−+⟩)/√2
    block(mpo, D4Irrep(0, true)) .= c - b   # (|+−⟩ − |−+⟩)/√2
    block(mpo, D4Irrep(2, false)) .= a + d   # (|++⟩ + |−−⟩)/√2
    block(mpo, D4Irrep(2, true)) .= a - d   # (|++⟩ − |−−⟩)/√2
    return mpo
end
