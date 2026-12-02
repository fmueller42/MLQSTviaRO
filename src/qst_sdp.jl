"""
    qst_sdp(y, Ms; solver = SCS.Optimizer, silent = true)

Quantum state tomography by semidefinite programming.
"""
function qst_sdp(
    y::Vector{Float64},
    Ms::Vector{Matrix{ComplexF64}};
    solver = SCS.Optimizer,
    silent::Bool = true,
)
    m = length(Ms)
    @assert length(y) == m "Length of y must match number of measurement operators."

    d = size(Ms[1], 1)
    @assert all(size(M) == (d, d) for M in Ms) "All measurement operators must be d × d."
    @assert all(norm(M - M') ≤ 1e-8 for M in Ms) "All measurement operators must be Hermitian."

    model = Model(solver)
    if silent
        set_silent(model)
    end

    @variable(model, X[1:d, 1:d], Symmetric)
    @variable(model, Y[1:d, 1:d])

    @constraint(model, [i = 1:d], Y[i, i] == 0)
    @constraint(model, [i = 1:d, j = i+1:d], Y[i, j] + Y[j, i] == 0)

    @constraint(model, [X -Y; Y X] in PSDCone())

    @constraint(model, sum(X[i, i] for i in 1:d) == 1)

    @expression(model, p[k = 1:m],
        sum(
            real(Ms[k][i, j]) * X[j, i] -
            imag(Ms[k][i, j]) * Y[j, i]
            for i in 1:d, j in 1:d
            if !iszero(Ms[k][i, j])
        )
    )

    @expression(model, r[k = 1:m], p[k] - y[k])

    @variable(model, t >= 0)
    @constraint(model, [t; r] in SecondOrderCone())
    @objective(model, Min, t)

    optimize!(model)

    Xv = JuMP.value.(X)
    Yv = JuMP.value.(Y)

    rho_hat = ComplexF64.(Xv, Yv)

    rho_hat = 0.5 * (rho_hat + rho_hat')
    rho_hat ./= real(tr(rho_hat))

    iters = solver_iterations(model, solver)

    return rho_hat, iters
end

function solver_iterations(model, solver)
    try
        return Int(MOI.get(model, SCS.ADMMIterations()))
    catch
    end

    try
        return Int(MOI.get(model, MOI.BarrierIterations()))
    catch
    end

    return 0
end

"""
    qst_qmt_sdp(p, nq; spec = BinaryPauliPOVM(), mIdx = nothing, solver = SCS.Optimizer, silent = true)

`qst_sdp` against a QMT measurement family: the binary-Pauli fast path
(`BinaryPauliPOVM()`) or a `ProductPOVM` (tetrahedral / local-Pauli). Builds
that family's explicit effect operators and hands them to `qst_sdp` as `Ms`.
"""
function qst_qmt_sdp(
    p::QMTData,
    nq::Integer;
    spec::QMTPOVM = BinaryPauliPOVM(),
    mIdx::Union{Nothing,AbstractVector{<:Integer}} = nothing,
    solver = SCS.Optimizer,
    silent::Bool = true,
)
    if p isa WeightedQMTData
        y, Ms = _qmt_weighted_ls_system(mIdx === nothing ? p : qmt_weighted(p, mIdx))
        return qst_sdp(y, Ms; solver = solver, silent = silent)
    end

    if spec isa BinaryPauliPOVM
        size(p, 1) == 2 || throw(ArgumentError(
            "p must be a 2 x 4^nq matrix (as returned by qmt_probabilities) for the binary-Pauli path."
        ))

        Ms = binary_pauli_povms(nq).povms
        y = vec(p[:, 2:end])

        if mIdx !== nothing
            outidx = reduce(vcat, ([2i - 3, 2i - 2] for i in mIdx))
            Ms = Ms[outidx]
            y = y[outidx]
        end
    else
        Ms = product_effects(spec, nq)
        y = Float64.(vec(p))

        if mIdx !== nothing
            work = ProductQMTWorkspace(ComplexF64, spec, nq)
            outidx = PauliQMT._product_selection!(work, spec, nq, collect(Int, mIdx))
            Ms = Ms[outidx]
            y = y[outidx]
        end
    end

    return qst_sdp(y, Ms; solver = solver, silent = silent)
end
