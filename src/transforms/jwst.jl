# Transforms of the JWST pipeline (stdatamodels `jwst_pipeline` tags), which NIRSpec spectroscopic WCSs use.

# Python's square roots of a negative number give NaN, which marks a coordinate without a result.
@inline _jwst_sqrt(value) = value < 0 ? oftype(value, NaN) : sqrt(value)

"""
    Unitless2DirCos()

The transform from the unitless slopes `(x, y)` of the vector `(x, y, 1)` to its direction cosines, each component
divided by `sqrt(1 + x^2 + y^2)`. Its inverse is [`DirCos2Unitless`](@ref).

Python equivalent: `stdatamodels.jwst.transforms.models.Unitless2DirCos`.
"""
struct Unitless2DirCos <: AbstractTransform{2,3} end

@inline function (::Unitless2DirCos)(coords::StaticVector{2})
    T = _evaluation_type(eltype(coords))
    x, y = T(coords[1]), T(coords[2])
    length = sqrt(1 + x^2 + y^2)
    return SVector(x / length, y / length, 1 / length)
end

inverse_transform(::Unitless2DirCos) = DirCos2Unitless()

"""
    DirCos2Unitless()

The transform from direction cosines `(x, y, z)` to the unitless slopes `(x / z, y / z)`. Its inverse is
[`Unitless2DirCos`](@ref).

Python equivalent: `stdatamodels.jwst.transforms.models.DirCos2Unitless`.
"""
struct DirCos2Unitless <: AbstractTransform{3,2} end

@inline function (::DirCos2Unitless)(coords::StaticVector{3})
    T = _evaluation_type(eltype(coords))
    x, y, z = T(coords[1]), T(coords[2]), T(coords[3])
    return SVector(x / z, y / z)
end

inverse_transform(::DirCos2Unitless) = Unitless2DirCos()
transform_dependencies(::DirCos2Unitless) = SMatrix{2,3,Bool}(true, false, false, true, true, true)

"""
    Rotation3DToGWA(angles, axes_order)

The JWST rotation of direction cosines `(x, y, z)` through the rotations about the axes named by `axes_order`, a string
of `'x'`, `'y'`, and `'z'`, by the `angles` in degrees, applied in order. Unlike [`Rotation3D`](@ref), it is not a
rotation matrix: after each axis rotation it recomputes `z = sqrt(1 - x^2 - y^2)`, so it assumes unit vectors with
`z > 0`, and its rotation about `x` has the opposite sense of those about `y` and `z`. `z` is `NaN` where
`x^2 + y^2 > 1`. Its inverse applies the negated angles in reverse order, which inverts it exactly only for unit
vectors that keep `z > 0`. Mismatched lengths or an axis other than `'x'`, `'y'`, or `'z'` throw an `ArgumentError`.

Python equivalent: `stdatamodels.jwst.transforms.models.Rotation3DToGWA`.
"""
struct Rotation3DToGWA{N,T<:AbstractFloat} <: AbstractTransform{3,3}
    angles::NTuple{N,T}
    axes_order::NTuple{N,Char}
    sincos::NTuple{N,Tuple{T,T}}

    function Rotation3DToGWA{N,T}(angles, axes_order) where {N,T}
        length(angles) == length(axes_order) == N || throw(ArgumentError("Rotation3DToGWA needs one angle per axis, got $(length(angles)) angles and axes_order $(repr(axes_order))"))
        values = NTuple{N,T}(angles)
        axes = NTuple{N,Char}(Tuple(collect(axes_order)))
        all(in(('x', 'y', 'z')), axes) || throw(ArgumentError("Rotation3DToGWA axes_order must contain only 'x', 'y', and 'z', got $(repr(axes_order))"))
        all(isfinite, values) || throw(ArgumentError("Rotation3DToGWA angles must be finite"))
        return new{N,T}(values, axes, map(angle -> sincos(deg2rad(angle)), values))
    end
end

Rotation3DToGWA(angles, axes_order) = Rotation3DToGWA{length(angles),float(mapreduce(typeof, promote_type, angles; init=Bool))}(angles, axes_order)

@inline function (transform::Rotation3DToGWA)(coords::StaticVector{3})
    T = _evaluation_type(promote_type(eltype(coords), eltype(transform.angles)))
    x, y, z = T(coords[1]), T(coords[2]), T(coords[3])
    for (axis, (s, c)) in zip(transform.axes_order, transform.sincos)
        if axis == 'x'
            y = y * T(c) + z * T(s)
        elseif axis == 'y'
            x = x * T(c) - z * T(s)
        else
            x, y = x * T(c) + y * T(s), -x * T(s) + y * T(c)
        end
        z = _jwst_sqrt(1 - x^2 - y^2)
    end
    return SVector(x, y, z)
end

inverse_transform(transform::Rotation3DToGWA) = Rotation3DToGWA(reverse(map(-, transform.angles)), String(collect(reverse(transform.axes_order))))

"""
    JWSTWavelengthFromGratingEquation(groove_density, order)

The JWST grating equation solved for the wavelength: inputs `(alpha_in, beta_in, alpha_out)`, the incident and
diffracted direction cosines, give `-(alpha_in + alpha_out) / (groove_density * order)`. `beta_in` is unused. It has
no inverse.

Python equivalent: `stdatamodels.jwst.transforms.models.WavelengthFromGratingEquation`, which differs from
`gwcs.spectroscopy.WavelengthFromGratingEquation` in its inputs and sign.
"""
struct JWSTWavelengthFromGratingEquation{T<:AbstractFloat} <: AbstractTransform{3,1}
    groove_density::T
    order::T
end

JWSTWavelengthFromGratingEquation(groove_density, order) = JWSTWavelengthFromGratingEquation{float(promote_type(typeof(groove_density), typeof(order)))}(groove_density, order)

@inline function (transform::JWSTWavelengthFromGratingEquation)(coords::StaticVector{3})
    T = _evaluation_type(promote_type(eltype(coords), typeof(transform.order)))
    return SVector(-(T(coords[1]) + T(coords[3])) / (T(transform.groove_density) * T(transform.order)))
end

transform_dependencies(::JWSTWavelengthFromGratingEquation) = SMatrix{1,3,Bool}(true, false, true)

"""
    JWSTAngleFromGratingEquation(groove_density, order)

The JWST grating equation solved for the diffracted direction cosines: inputs `(lam, alpha_in, beta_in, z)` give
`alpha_out = -alpha_in - groove_density * order * lam`, `beta_out = -beta_in`, and
`zout = sqrt(1 - alpha_out^2 - beta_out^2)`, which is `NaN` when the argument is negative. `z` is unused. It has no
inverse.

Python equivalent: `stdatamodels.jwst.transforms.models.AngleFromGratingEquation`.
"""
struct JWSTAngleFromGratingEquation{T<:AbstractFloat} <: AbstractTransform{4,3}
    groove_density::T
    order::T
end

JWSTAngleFromGratingEquation(groove_density, order) = JWSTAngleFromGratingEquation{float(promote_type(typeof(groove_density), typeof(order)))}(groove_density, order)

@inline function (transform::JWSTAngleFromGratingEquation)(coords::StaticVector{4})
    T = _evaluation_type(promote_type(eltype(coords), typeof(transform.order)))
    lam, alpha, beta = T(coords[1]), T(coords[2]), T(coords[3])
    x = -alpha - T(transform.groove_density) * T(transform.order) * lam
    y = -beta
    return SVector(x, y, _jwst_sqrt(1 - x^2 - y^2))
end

transform_dependencies(::JWSTAngleFromGratingEquation) = SMatrix{3,4,Bool}(true, false, true, true, false, true, false, true, true, false, false, false)

"""
    Logical(condition, compareto, value)

The one-input transform that returns `value` where `x` compared to `compareto` satisfies `condition`, and `x` otherwise.
`condition` is `:GT`, `:LT`, `:EQ`, or `:NE` (or a case-insensitive string). A `NaN` input stays `NaN`, even for
`:NE`. It has no inverse. Another condition throws an `ArgumentError`.

Python equivalent: `stdatamodels.jwst.transforms.models.Logical`, which also accepts arrays for `compareto` and
`value`, applied element by element to an input array; those have no meaning for a single coordinate and are not
supported.
"""
struct Logical{T<:Real} <: AbstractTransform{1,1}
    condition::Symbol
    compareto::T
    value::T

    function Logical{T}(condition, compareto, value) where {T}
        symbol = Symbol(uppercase(String(condition)))
        symbol in (:GT, :LT, :EQ, :NE) || throw(ArgumentError("Logical condition must be GT, LT, EQ, or NE, got $(repr(condition))"))
        return new{T}(symbol, compareto, value)
    end
end

Logical(condition, compareto, value) = Logical{float(promote_type(typeof(compareto), typeof(value)))}(condition, compareto, value)

@inline function (transform::Logical)(coords::StaticVector{1})
    T = _evaluation_type(promote_type(eltype(coords), typeof(transform.value)))
    x = T(coords[1])
    isnan(x) && return SVector(x)
    compareto = transform.compareto
    condition = transform.condition
    matched = condition === :GT ? x > compareto : condition === :LT ? x < compareto : condition === :EQ ? x == compareto : x != compareto
    return SVector(matched ? T(transform.value) : x)
end
