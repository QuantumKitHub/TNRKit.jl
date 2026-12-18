# Observables computed from the output of impurity methods, e.g. `run!(::ImpurityHOTRG, ...)`.
# Every element of `data` is a NamedTuple `(norm = n, moments = Dict((a, b) => ⟨Āᵃ B̄ᵇ⟩))`,
# with Ā and B̄ the lattice averages of the two impurity operators A and B (see `ImpurityHOTRG`).

# Allowed values of the `iteration` keyword: one iteration, all iterations (`:`) or a selection (e.g. `5:10`)
const IterationIndex = Union{Integer, Colon, AbstractVector{<:Integer}}

"""
$(SIGNATURES)

Takes the output `data` of `run!` for an [`ImpurityHOTRG`](@ref) scheme and returns the
expectation value of the moment of order `order` of the (lattice averaged) impurity operators ``A`` and ``B``.

- `order::Integer = k` gives ``⟨A^k⟩`` (one impurity, i.e. order `(k, 0)`).
- `order::NTuple{2, Integer} = (a, b)` gives ``⟨A^a B^b⟩`` (two impurities, often ``B = A^*``, e.g. ϕ and ϕ†).

By default the value after the last iteration is returned. Use the keyword `iteration` to select
another iteration (`iteration = 1` is the initial state if `finalize_beginning = true`),
or `iteration = :` to obtain the values of all iterations (useful to check convergence).

!!! info
    The value is returned with the scalar type of the tensors. For complex tensors the imaginary
    part of physically real moments (e.g. ``⟨|ϕ|^2⟩ = ⟨ϕϕ^†⟩``) should vanish up to numerical precision.

# Examples
```julia
data = run!(ImpurityHOTRG(T, [T1, T2]), truncrank(16), maxiter(25))
impurity_moment(data, 1)                  # ⟨m⟩
impurity_moment(data, 2)                  # ⟨m²⟩
impurity_moment(data, 2; iteration = :)   # ⟨m²⟩ for every iteration
impurity_moment(data, (1, 1))             # ⟨A B⟩, e.g. ⟨|m|²⟩ if B = A* (if this order was computed)
```

See also: [`binder_ratio`](@ref), [`binder_cumulant`](@ref), [`free_energy`](@ref).
"""
function impurity_moment(data::AbstractVector{<:ImpurityHOTRG_Output}, order::NTuple{2, Integer}; iteration::IterationIndex = lastindex(data))
    return _impurity_moment(data[iteration], order)
end
impurity_moment(data::AbstractVector{<:ImpurityHOTRG_Output}, order::Integer; kwargs...) = impurity_moment(data, (order, 0); kwargs...)

# Single iteration
function _impurity_moment(d::ImpurityHOTRG_Output, order::NTuple{2, Integer})
    # ⟨A⁰ B⁰⟩ = Tr T / Tr T = 1
    order == (0, 0) && return one(valtype(d.moments))
    haskey(d.moments, order) || throw(
        ArgumentError(
            "The moment of order $order was not computed. Available orders: $(sort!(collect(keys(d.moments))))"
        )
    )
    return d.moments[order]
end
# Multiple iterations
_impurity_moment(ds::AbstractVector{<:ImpurityHOTRG_Output}, order::NTuple{2, Integer}) = map(d -> _impurity_moment(d, order), ds)

"""
$(SIGNATURES)

Takes the output `data` of `run!` for an [`ImpurityHOTRG`](@ref) scheme and computes the Binder ratio
```math
U_4 = \\frac{⟨m^4⟩}{⟨m^2⟩^2}
```
as defined in [Morita et al. (2018)](@cite morita2019).

- `conjugate = false` (default): real order parameter ``m = A``, using the orders `(4, 0)` and `(2, 0)`.
- `conjugate = true`: complex order parameter ``m = A`` with ``B = A^*``, such that
  ``U_4 = ⟨|m|^4⟩/⟨|m|^2⟩^2`` is computed from the orders `(2, 2)` and `(1, 1)`.
  It is up to the user to make sure that the second impurity is the complex conjugate of the first one.

Limits: for a real scalar order parameter (e.g. Ising) ``U_4 → 3`` in the disordered phase and ``U_4 → 1``
in the ordered phase. For a complex order parameter (e.g. Potts with ``q > 2``, complex ϕ⁴) ``U_4 → 2``
in the disordered phase.

The keyword `iteration` works as in [`impurity_moment`](@ref).

See also: [`binder_cumulant`](@ref), [`impurity_moment`](@ref).
"""
function binder_ratio(data::AbstractVector{<:ImpurityHOTRG_Output}; iteration::IterationIndex = lastindex(data), conjugate::Bool = false)
    return _binder_ratio(data[iteration], conjugate)
end

function _binder_ratio(d::ImpurityHOTRG_Output, conjugate::Bool)
    order2, order4 = conjugate ? ((1, 1), (2, 2)) : ((2, 0), (4, 0))
    return _impurity_moment(d, order4) / _impurity_moment(d, order2)^2
end
_binder_ratio(ds::AbstractVector{<:ImpurityHOTRG_Output}, conjugate::Bool) = map(d -> _binder_ratio(d, conjugate), ds)

"""
$(SIGNATURES)

Takes the output `data` of `run!` for an [`ImpurityHOTRG`](@ref) scheme and computes the Binder cumulant
```math
U_L = 1 - \\frac{U_4}{c}
```
with ``U_4`` the [`binder_ratio`](@ref) and ``c`` the value of ``U_4`` in the disordered phase, such that
``U_L → 0`` in the disordered phase.

By default `c = 3` for `conjugate = false` (real order parameter, e.g. Ising: ``U_L = 1 - ⟨m^4⟩/(3⟨m^2⟩^2)``, ``U_L → 2/3`` in the ordered phase)
and `c = 2` for `conjugate = true` (complex order parameter with ``B = A^*``: ``U_L = 1 - ⟨|m|^4⟩/(2⟨|m|^2⟩^2)``, ``U_L → 1/2`` in the ordered phase).
It can be set manually with the keyword `c`.

The keyword `iteration` works as in [`impurity_moment`](@ref) and `conjugate` as in [`binder_ratio`](@ref).

See also: [`binder_ratio`](@ref), [`impurity_moment`](@ref).
"""
function binder_cumulant(
        data::AbstractVector{<:ImpurityHOTRG_Output};
        iteration::IterationIndex = lastindex(data), conjugate::Bool = false, c::Real = conjugate ? 2 : 3
    )
    return 1 .- binder_ratio(data; iteration, conjugate) ./ c
end
