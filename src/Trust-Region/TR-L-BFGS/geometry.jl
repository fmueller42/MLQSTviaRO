@inline function exp_map!(un::Matrix{ComplexF64}, u::Matrix{ComplexF64}, η::Matrix{ComplexF64})
    n = length(η)

    nη2 = 0.0

    @inbounds @simd for i in 1:n
        z = η[i]
        zr = real(z)
        zi = imag(z)
        nη2 += zr * zr + zi * zi
    end

    if nη2 == 0.0
        copyto!(un, u)
        return un
    end

    nη = sqrt(nη2)
    a = cos(nη)
    b = sinc(nη / π)

    nun2 = 0.0

    @inbounds @simd for i in 1:n
        ui = u[i]
        ηi = η[i]

        ur = real(ui)
        uu = imag(ui)

        ηr = real(ηi)
        ηu = imag(ηi)

        xr = a * ur + b * ηr
        xi = a * uu + b * ηu

        un[i] = ComplexF64(xr, xi)

        nun2 += xr * xr + xi * xi
    end

    sca = inv(sqrt(nun2))

    @inbounds @simd for i in 1:n
        z = un[i]
        un[i] = ComplexF64(real(z) * sca, imag(z) * sca)
    end

    return un
end

@inline function exp_map_approx!(un::Matrix{ComplexF64}, u::Matrix{ComplexF64}, η::Matrix{ComplexF64})
    n = length(η)

    nun2 = 0.0
    @inbounds @simd for i in 1:n
        ui = u[i]
        ηi = η[i]

        ur = real(ui)
        uu = imag(ui)

        ηr = real(ηi)
        ηu = imag(ηi)

        xr = ur + ηr
        xi = uu + ηu

        un[i] = ComplexF64(xr, xi)

        nun2 += xr * xr + xi * xi
    end

    sca = inv(sqrt(nun2))

    @inbounds @simd for i in 1:n
        z = un[i]
        un[i] = ComplexF64(real(z) * sca, imag(z) * sca)
    end

    return un
end

@inline function transport_sphere!(
    Y::AbstractArray{ComplexF64},
    u::AbstractArray{ComplexF64},
    V::AbstractArray{ComplexF64},
    un::AbstractArray{ComplexF64},
)
    n = length(u)

    qv = 0.0
    pq = 0.0

    @inbounds @simd for i in 1:n
        qi = un[i]
        vi = V[i]
        pi = u[i]

        qr = real(qi)
        qi_im = imag(qi)

        vr = real(vi)
        vi_im = imag(vi)

        pr = real(pi)
        pi_im = imag(pi)

        qv += qr * vr + qi_im * vi_im
        pq += pr * qr + pi_im * qi_im
    end

    denom = 1.0 + pq

    α = qv / denom

    @inbounds @simd for i in 1:n
        vi = V[i]
        pi = u[i]
        qi = un[i]

        Y[i] = ComplexF64(
            real(vi) - α * (real(pi) + real(qi)),
            imag(vi) - α * (imag(pi) + imag(qi)),
        )
    end

    return Y
end
