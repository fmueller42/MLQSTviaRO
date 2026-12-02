function update_lbfgs!(
    mem::MemorySLBFGS;
    svd_rtol::Float64 = 1e-4,
    k_pinv_rtol::Float64 = 1e-4,
)
    if mem.m == 0
        mem.γ = mem.γ0
        mem.r = 0
        return mem
    end

    update_scaling!(mem)

    build_K_G!(mem)

    build_spectral_representation!(mem; svd_rtol = svd_rtol, k_pinv_rtol = k_pinv_rtol)
    return mem
end

function update_lbfgs!(
    mem::MemorySLBFGS,
    γ0::Float64;
    svd_rtol::Float64 = 1e-4,
    k_pinv_rtol::Float64 = 1e-4
)
    mem.γ0 = γ0
    return update_lbfgs!(mem; svd_rtol = svd_rtol, k_pinv_rtol = k_pinv_rtol)
end

function build_A_C!(
    Abuf::StridedMatrix{Float64},
    Cbuf::StridedMatrix{ComplexF64},
    G::StridedMatrix{Float64};
    rtol::Float64 = 1e-12,
)
    p = size(G, 1)

    F = eigen!(Symmetric(G))

    λ = F.values
    Q = F.vectors

    λmax = max(abs(λ[1]), abs(λ[p]))

    if λmax == 0.0 || !isfinite(λmax)
        return 0
    end

    tol = rtol * λmax
    r = 0

    @inbounds for j in p:-1:1
        λj = λ[j]

        if λj > tol
            r += 1

            σj = sqrt(λj)
            invσj = 1.0 / σj

            @simd for k in 1:p
                qkj = Q[k, j]
                Abuf[r, k] = σj * qkj
                Cbuf[k, r] = ComplexF64(qkj * invσj, 0.0)
            end
        end
    end

    return r
end

function update_scaling!(mem::MemorySLBFGS)
    n = size(mem.S, 1)
    m = mem.mc

    sy = 0.0
    yy = 0.0

    @inbounds @simd for i in 1:n
        si = mem.S[i, m]
        yi = mem.Y[i, m]

        sr = real(si)
        sim = imag(si)
        yr = real(yi)
        yim = imag(yi)

        sy += sr * yr + sim * yim
        yy += yr * yr + yim * yim
    end

    if !isfinite(sy) || !isfinite(yy) || sy <= 0.0 || yy <= 0.0
        mem.γ = mem.γ0
    else
        mem.γ = clamp(yy / sy, 1e-14, 1e14)
    end

    return mem
end

@inline function logidx(p::Int, mc::Int, m::Int)
    k = p - mc
    return k <= 0 ? k + m : k
end

@inline function physidx(l::Int, mc::Int, m::Int)
    k = l + mc
    return k > m ? k - m : k
end

function build_K_G!(mem::MemorySLBFGS)
    m = mem.m
    mc = mem.mc
    γ::Float64 = mem.γ

    fill!(mem.K, zero(Float64))

    γ2::Float64 = γ * γ

    @inbounds for j in 1:m
        @simd for i in 1:m
            ssij = mem.SS[i, j]
            mem.K[i, j] = -γ * ssij
            mem.G[i, j] = γ2 * ssij
        end
    end

    @inbounds for j in 1:m
        @simd for i in 1:m
            val = γ * mem.SY[i, j]
            mem.G[i, m+j] = val
            mem.G[m+j, i] = val
        end
    end

    @inbounds for j in 1:m
        @simd for i in 1:m
            mem.G[m+i, m+j] = mem.YY[i, j]
        end
    end

    @inbounds for j in 1:m
        lj = logidx(j, mc, m)

        mem.K[m+j, m+j] = mem.SY[j, j]

        @simd for li in lj+1:m
            i  = physidx(li, mc, m)

            val = -mem.SY[i, j]
            mem.K[m+j, i] = val
            mem.K[i, m+j] = val
        end
    end
end

function build_P_direct!(
    P::StridedMatrix{ComplexF64},
    S::StridedMatrix{ComplexF64},
    Y::StridedMatrix{ComplexF64},
    Crot::StridedMatrix{ComplexF64},
    γ::Float64,
)
    m = size(S, 2)
    r = size(P, 2)
    p = 2m

    C1 = @view Crot[1:m, 1:r]
    C2 = @view Crot[m+1:p, 1:r]

    mul!(P, S, C1, ComplexF64(γ, 0.0), zero(ComplexF64))

    mul!(P, Y, C2, one(ComplexF64), one(ComplexF64))

    return P
end

function build_spectral_representation!(
    mem::MemorySLBFGS;
    svd_rtol::Float64 = 1e-4,
    k_pinv_rtol::Float64 = 1e-4,
)
    m = mem.m
    two_m = 2m
    γ::Float64 = mem.γ

    S = @view mem.S[:,1:m]
    Y = @view mem.Y[:,1:m]

    K  = @view mem.K[1:two_m, 1:two_m]
    G  = @view mem.G[1:two_m, 1:two_m]

    Abuf = @view mem.A[1:two_m, 1:two_m]
    Cbuf = @view mem.C[1:two_m, 1:two_m]

    r = build_A_C!(Abuf, Cbuf, G; rtol = svd_rtol)
    mem.r = r

    if r == 0
        return mem
    end

    A = @view mem.A[1:r, 1:two_m]
    C = @view mem.C[1:two_m, 1:r]

    Kwork = @view mem.Kwork[1:two_m, 1:two_m]
    X = @view mem.Xwork[1:two_m, 1:r]

    copyto!(Kwork, K)

    @inbounds for j in 1:r
        @simd for i in 1:two_m
            X[i, j] = A[j, i]
        end
    end

    solve_ok = true
    try
        F = bunchkaufman!(Symmetric(Kwork))
        ldiv!(F, X)
    catch
        solve_ok = false
    end

    if !solve_ok
        copyto!(Kwork, K)
        X .= pinv(Symmetric(Kwork); rtol = k_pinv_rtol) * adjoint(A)
    end

    Twork = @view mem.Twork[1:r, 1:r]
    mul!(Twork, A, X)

    @inbounds for j in 1:r
        Twork[j, j] = real(Twork[j, j])

        for i in j+1:r
            val = 0.5 * (Twork[i, j] + Twork[j, i])
            Twork[i, j] = val
            Twork[j, i] = val
        end
    end

    E = eigen!(Symmetric(Twork))

    @inbounds @simd for i in 1:r
        mem.Λ[i] = γ + E.values[i]
    end

    Crot = @view mem.Crot[1:two_m, 1:r]
    mul!(Crot, C, E.vectors)

    P = @view mem.P[:, 1:r]

    build_P_direct!(P, S, Y, Crot, γ)
end
