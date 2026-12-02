function pauli_P(::Type{T}=ComplexF64) where {T}
    I2 = T[1 0;
           0 1]

    sigmax = T[0 1;
               1 0]

    sigmay = T[0 -im;
               im  0]

    sigmaz = T[1  0;
               0 -1]

    return hcat(vec(I2), vec(sigmax), vec(sigmay), vec(sigmaz))
end
