@inline rdot(a, b) = real(dot(a, b))
@inline rnorm(a) = sqrt(clamp(rdot(a, a), 0, Inf))

"""
    _gram!(C, V) -> C

`C ← V V'` for a `d×r` factor `V`. The dominant per-iteration cost of the
factor-based trust-region solvers at large qubit counts, where `r = d` makes
it `O(d³)` and everything else is lower order.
"""
@inline _gram!(C::Matrix{ComplexF64}, V::Matrix{ComplexF64}) = mul!(C, V, adjoint(V))
