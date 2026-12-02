"""
    project_tangent!(g, u)

Project `g` onto the tangent space of the unit Frobenius sphere at `u`:
`g ← g - Re⟨u,g⟩ u`.
"""
@inline function project_tangent!(g::AbstractMatrix{ComplexF64}, u::Matrix{ComplexF64})
    axpy!(-real(dot(u, g)), u, g)
    return g
end
