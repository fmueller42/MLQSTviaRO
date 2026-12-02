@inline function _pdag_butterfly!(v::AbstractVector, i0::Integer, s::Integer)
    i1 = i0 + s
    i2 = i1 + s
    i3 = i2 + s

    @inbounds begin
        a = v[i0]
        b = v[i1]
        c = v[i2]
        d = v[i3]

        v[i0] = a + d
        v[i1] = b + c
        v[i2] = im * (c - b)
        v[i3] = a - d
    end

    return nothing
end

@inline function _p_butterfly!(v::AbstractVector, i0::Integer, s::Integer)
    i1 = i0 + s
    i2 = i1 + s
    i3 = i2 + s

    @inbounds begin
        I = v[i0]
        X = v[i1]
        Y = v[i2]
        Z = v[i3]

        v[i0] = I + Z
        v[i1] = X + im * Y
        v[i2] = X - im * Y
        v[i3] = I - Z
    end

    return nothing
end
