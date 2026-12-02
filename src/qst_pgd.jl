@inline function hermitianize!(A::AbstractMatrix{ComplexF64})
    n = size(A, 1)

    @inbounds for j in 1:n
        A[j, j] = complex(real(A[j, j]), 0.0)

        for i in j+1:n
            z = 0.5 * (A[i, j] + conj(A[j, i]))
            A[i, j] = z
            A[j, i] = conj(z)
        end
    end

    return A
end

@inline function normalize_trace!(A::AbstractMatrix{ComplexF64})
    t = real(tr(A))
    A ./= t
    return A
end

@inline function inner_h_diff(
    G::AbstractMatrix{ComplexF64},
    A::AbstractMatrix{ComplexF64},
    B::AbstractMatrix{ComplexF64},
)
    s = 0.0

    @inbounds for j in axes(G, 2), i in axes(G, 1)
        s += real(conj(G[i, j]) * (A[i, j] - B[i, j]))
    end

    return s
end

function spectral_reconstruct!(
    A::Matrix{ComplexF64},
    V::Matrix{ComplexF64},
    vals::Vector{Float64},
    tmp::Matrix{ComplexF64},
)
    n = size(V, 1)

    @inbounds for j in 1:n
        λ = vals[j]
        for i in 1:n
            tmp[j, i] = λ * conj(V[i, j])
        end
    end

    mul!(A, V, tmp)
    hermitianize!(A)

    return A
end

function qst_qmt_pgd(
    p::QMTData,
    σ0::Matrix{ComplexF64};
    η0::Float64 = 1.0,
    kmax::Int = 10_000,
    g_tol::Float64 = 1e-9,
    f_reltol::Float64 = 1e-15,
    f_abstol::Float64 = 1e-15,
    f_abs::Float64 = 0.0,
    backtracking::Bool = true,
    β::Float64 = 0.5,
    c::Float64 = 1e-4,
    min_η::Float64 = 1e-14,
    grad_norm = Inf,
    verbose::Bool = false,
    spec::QMTPOVM = BinaryPauliPOVM(),
    trace::Union{Nothing,IterationTrace} = nothing,
    t0::Float64 = time(),
)
    σ = copy(σ0)
    σcand = similar(σ)

    _, nq = PauliQMT._check_square_power2(σ)
    work = _qmt_workspaceH(spec, ComplexF64, nq, p; aliased = true)

    @inline ll(s) = _qmt_kl(spec, s, p; work=work)
    @inline egrad!(rg, s) = _qmt_egrad!(spec, rg, s, p; work=work)

    grad = similar(σ)

    A = similar(σ)
    tmp = similar(σ)

    loss_old = ll(σ)
    loss_new = loss_old

    absf_step = Inf
    relf_step = Inf

    Ffac = similar(σ)
    sfac = Vector{Float64}(undef, size(σ, 1))
    @inline function _factor!(F, s)
        λ, u = eigen(Hermitian(s))
        clamp!(λ, 0, 1)
        sfac .= sqrt.(λ)
        mul!(F, u, Diagonal(sfac))
        return F
    end

    if trace !== nothing
        _factor!(Ffac, σ)
        record!(trace, 0, time() - t0, loss_old, Ffac)
    end

    k = 1
    try
    while k <= kmax
        egrad!(grad, σ)

        hermitianize!(grad)

        ng = norm(grad, grad_norm)

        if ng < g_tol || absf_step < f_abstol || relf_step < f_reltol || loss_old < f_abs
            break
        end

        η = η0
        accepted = false

        while η >= min_η
            try
                project_density_step!(σcand, σ, grad, η, A, tmp)

                loss_new = ll(σcand)

                if !backtracking
                    accepted = true
                    break
                end

                armijo_rhs = loss_old + c * inner_h_diff(grad, σcand, σ)

                if loss_new <= armijo_rhs
                    accepted = true
                    break
                end

            catch err
            end

            η *= β
        end

        if !accepted
            if verbose
                println("Stopped at iteration $k: line search failed.")
            end
            break
        end

        absf_step = abs(loss_new - loss_old)
        relf_step = absf_step / max(1.0, loss_old)

        copyto!(σ, σcand)
        hermitianize!(σ)
        normalize_trace!(σ)

        loss_old = loss_new

        if trace !== nothing
            _factor!(Ffac, σ)
            record!(trace, k, time() - t0, loss_old, Ffac)
        end

        if verbose
            println(
                "iter = ", lpad(k, 4),
                "  loss = ", loss_old,
                "  η = ", η,
                "  grad_norm = ", ng,
            )
        end

        k += 1
    end
    finally
        trace !== nothing && trace_result(trace)
    end

    return σ, k - 1
end

"""
    project_density_step!(σnext, σ, grad, η, A, tmp)

`σnext .= Proj_D(σ - η*grad)`, the Euclidean (Frobenius) projection of the
gradient step onto `D = {Hermitian, PSD, unit trace}`.
"""
function project_density_step!(
    σnext::Matrix{ComplexF64},
    σ::Matrix{ComplexF64},
    grad::Matrix{ComplexF64},
    η::Float64,
    A::Matrix{ComplexF64},
    tmp::Matrix{ComplexF64},
)
    @. A = σ - η * grad
    hermitianize!(A)

    E = eigen(Hermitian(A))
    vals = real.(E.values)
    project_simplex!(vals)

    spectral_reconstruct!(σnext, E.vectors, vals, tmp)

    return σnext
end

"""
    project_simplex!(v)

Euclidean projection of `v` onto the probability simplex `{x : x >= 0, sum(x)
== 1}`, in place. Exact `O(n log n)` algorithm (Duchi, Shalev-Shwartz, Singer
& Chandra 2008): sort `v` descending, find the largest `ρ` such that the
`ρ`-th sorted entry stays positive after subtracting the running average
excess, then threshold every entry by that excess.
"""
function project_simplex!(v::Vector{Float64})
    n = length(v)
    u = sort(v; rev = true)
    css = cumsum(u)

    ρ = n
    τ = (css[n] - 1.0) / n

    for i in 1:n
        t = (css[i] - 1.0) / i
        if u[i] - t > 0
            ρ = i
            τ = t
        end
    end

    @. v = max(v - τ, 0.0)

    return v
end
