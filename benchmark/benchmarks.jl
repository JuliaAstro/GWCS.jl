"""
Comparative scalar benchmarks for equivalent FITSWCS.jl and GWCS.jl transforms.

Usage:
    julia --project=benchmark benchmark/benchmarks.jl
"""

using BenchmarkTools
using FITSWCS
using GWCS
using GWCS: AffineTransform, AiryProjection, ArrayLabelMapper, BilinearLookupTable, BonneProjection, BoundingBox, COBESphericalCube,
            CallableTransform, CartesianToSpherical, CelestialFrame, CompoundBoundingBox, ConicEqualArea, ConicEquidistant, ConicOrthomorphic,
            ConicPerspective, ConstantTransform, CoordinateFrame, CylindricalEqualArea, CylindricalPerspective, FITSTabularTable,
            FITSTabularTransform, Frame2D, GnomonicProjection, HEALPixPolarProjection, HEALPixProjection, HammerAitoffProjection, IdentityTransform,
            IntermediateToNative, MercatorProjection, MollweideProjection, NativeToCelestial, NativeToIntermediate, ParabolicProjection,
            PlateCarreeProjection, PolyconicProjection, Polynomial2D, QuadrilateralizedSphericalCube, RegionSelector, RemapAxes, Rotation3D,
            SansonFlamsteedProjection, Scale, Shift, SlantOrthographic, SlantZenithalPerspective, SphericalToCartesian, Step,
            StereographicProjection, TangentialSphericalCube, WithInverse, ZenithalEqualArea, ZenithalEquidistant, ZenithalPerspective,
            ZenithalPolynomial, compose, fix_inputs, grid_from_bounding_box, insert_frame, inverse_transform, map_label, parallel, remove_frame,
            set_transform, transform_jacobian
using PrettyTables
using StaticArrays

function flatten_results(group)
    flat = Dict{String,Any}()
    _flatten_results!(flat, group, "")
    return flat
end

function _flatten_results!(flat, group, prefix)
    for (key, value) in group
        name = isempty(prefix) ? string(key) : "$prefix/$key"
        value isa BenchmarkGroup ? _flatten_results!(flat, value, name) : flat[name] = value
    end
    return flat
end

function show_benchmarks(results)
    sorted = sort(collect(flatten_results(results)); by=first)
    trials = Dict(sorted)
    ratios = map(sorted) do (name, value)
        endswith(name, "/GWCS") || return ""
        fits_name = replace(name, r"/GWCS$" => "/FITSWCS")
        haskey(trials, fits_name) || return ""
        return string(round(median(value).time / median(trials[fits_name]).time; digits=2), "x")
    end
    times = [BenchmarkTools.prettytime(median(value).time) for (key, value) in sorted]
    memory = [BenchmarkTools.prettymemory(median(value).memory) for (key, value) in sorted]
    allocations = [median(value).allocs for (key, value) in sorted]
    data = hcat(first.(sorted), times, memory, allocations, ratios)
    pretty_table(data; column_labels=["Benchmark", "Median Time", "Memory", "Allocs", "GWCS/FITSWCS"], alignment=[:l, :r, :r, :r, :r])
end

const PIXEL_FRAME = Frame2D(name="detector", axes_names=("x", "y"), unit=("pixel", "pixel"))
const WORLD_FRAME = CelestialFrame(name="world")
const LINEAR_FRAME = CoordinateFrame{2}(name="linear", axes_names=("x", "y"))

function affine_wcs(crpix, crval, matrix)
    transform = AffineTransform(matrix, crval - matrix * crpix)
    return GWCS.WCS(Step(PIXEL_FRAME, transform), Step(LINEAR_FRAME))
end

# GWCS.jl pixels are zero-based, so the hand-built pipelines use FITSWCS.jl's one-based CRPIX minus one.
function tan_wcs(fits)
    linear = AffineTransform(fits.cd, -(fits.cd * (fits.crpix .- 1)))
    transform = compose(linear, IntermediateToNative(GnomonicProjection()), NativeToCelestial(fits.alpha_p, fits.delta_p, fits.lonpole))
    return GWCS.WCS(Step(PIXEL_FRAME, transform), Step(WORLD_FRAME))
end

function sip_polynomial(crpix, coefficients)
    values = copy(coefficients)
    values[1, 1] += crpix
    return Polynomial2D(values)
end

function sip_distortion(crpix, a, b, ap, bp)
    center = parallel(Shift(-crpix[1]), Shift(-crpix[2]))
    duplicate = RemapAxes{2}((1, 2, 1, 2))
    forward = compose(center, duplicate, parallel(sip_polynomial(crpix[1], a + [0.0 0.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]), sip_polynomial(crpix[2], b + [0.0 1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0])))
    backward = compose(center, duplicate, parallel(sip_polynomial(crpix[1], ap + [0.0 0.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]), sip_polynomial(crpix[2], bp + [0.0 1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0])))
    return WithInverse(forward, backward)
end

function tan_sip_wcs(fits, a, b, ap, bp)
    distortion = sip_distortion(fits.crpix .- 1, a, b, ap, bp)
    linear = AffineTransform(fits.cd, -(fits.cd * (fits.crpix .- 1)))
    transform = compose(distortion, linear, IntermediateToNative(GnomonicProjection()), NativeToCelestial(fits.alpha_p, fits.delta_p, fits.lonpole))
    return GWCS.WCS(Step(PIXEL_FRAME, transform), Step(WORLD_FRAME))
end

const LINEAR_HEADER = Dict(
    "NAXIS" => 2,
    "CTYPE1" => "LINEAR", "CTYPE2" => "LINEAR",
    "CRPIX1" => 512.0, "CRPIX2" => 512.0,
    "CRVAL1" => 12.0, "CRVAL2" => -8.0,
    "CD1_1" => 0.02, "CD1_2" => 0.001,
    "CD2_1" => -0.002, "CD2_2" => 0.03
)

const TAN_HEADER = Dict(
    "NAXIS" => 2,
    "CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN",
    "CRPIX1" => 512.0, "CRPIX2" => 512.0,
    "CRVAL1" => 83.8221, "CRVAL2" => -5.3911,
    "CDELT1" => -2.7778e-4, "CDELT2" => 2.7778e-4
)

const SIP_HEADER = merge(copy(TAN_HEADER), Dict(
    "CTYPE1" => "RA---TAN-SIP", "CTYPE2" => "DEC--TAN-SIP",
    "A_ORDER" => 2,
    "A_2_0" => 5e-7, "A_1_1" => -2e-7, "A_0_2" => 3e-7,
    "B_ORDER" => 2,
    "B_2_0" => -1e-7, "B_1_1" => 4e-7, "B_0_2" => 2e-7,
    "AP_ORDER" => 2,
    "AP_2_0" => -5e-7, "AP_1_1" => 2e-7, "AP_0_2" => -3e-7,
    "BP_ORDER" => 2,
    "BP_2_0" => 1e-7, "BP_1_1" => -4e-7, "BP_0_2" => -2e-7
))

const SPECTRAL_HEADER = Dict(
    "NAXIS" => 1, "CTYPE1" => "FREQ-LOG", "CUNIT1" => "Hz",
    "CRPIX1" => 1.0, "CRVAL1" => 1.4e9, "CDELT1" => 1.0e6
)

const GRISM_HEADER = Dict(
    "NAXIS" => 1, "CTYPE1" => "WAVE-GRI", "CUNIT1" => "m",
    "CRPIX1" => 1.0, "CRVAL1" => 5.0e-7, "CDELT1" => 1.0e-9,
    "PV1_0" => 3.16e5, "PV1_1" => 1.0, "PV1_2" => 13.9
)

const CUBE_HEADER = Dict(
    "NAXIS" => 4, "CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CTYPE3" => "FREQ", "CTYPE4" => "STOKES", "CUNIT3" => "Hz",
    "CRPIX1" => 512.0, "CRPIX2" => 512.0, "CRPIX3" => 1.0, "CRPIX4" => 1.0,
    "CRVAL1" => 83.8221, "CRVAL2" => -5.3911, "CRVAL3" => 1.4e9, "CRVAL4" => 1.0,
    "CDELT1" => -2.7778e-4, "CDELT2" => 2.7778e-4, "CDELT3" => 1e6, "CDELT4" => 1.0
)

const FITS_LINEAR = FITSWCS.WCS(LINEAR_HEADER)
const FITS_TAN = FITSWCS.WCS(TAN_HEADER)
const FITS_SIP = FITSWCS.WCS(SIP_HEADER)
const FITS_SPECTRAL = FITSWCS.WCS(SPECTRAL_HEADER)
const FITS_GRISM = FITSWCS.WCS(GRISM_HEADER)
const FITS_CUBE = FITSWCS.WCS(CUBE_HEADER)

const GWCS_LINEAR = affine_wcs(FITS_LINEAR.crpix .- 1, FITS_LINEAR.crval, FITS_LINEAR.cd)
const GWCS_TAN = tan_wcs(FITS_TAN)
const SIP_A = FITS_SIP.pipeline.sip.a
const SIP_B = FITS_SIP.pipeline.sip.b
const SIP_AP = FITS_SIP.pipeline.sip.ap
const SIP_BP = FITS_SIP.pipeline.sip.bp
const GWCS_SIP = tan_sip_wcs(FITS_SIP, SIP_A, SIP_B, SIP_AP, SIP_BP)
# Without AP/BP the WCS has no analytical inverse, so world_to_pixel runs the Newton solver.
const GWCS_SIP_NUMERICAL = parse_fits_wcs(filter(pair -> !startswith(first(pair), r"AP_|BP_"), SIP_HEADER))
const GWCS_SPECTRAL = parse_fits_wcs(SPECTRAL_HEADER)
# Python GWCS's V2V3 -> sky idiom, which changes dimension inside the composition (2 -> 3 -> 3 -> 2).
const SKY_ROTATION_WCS = GWCS.WCS(Step(PIXEL_FRAME, compose(parallel(Scale(1e-4), Scale(1e-4)), SphericalToCartesian(), Rotation3D([0.01, -0.02, 30.0, -5.4, 83.8], "zyxyz"), CartesianToSpherical())), Step(WORLD_FRAME))
const GWCS_GRISM = parse_fits_wcs(GRISM_HEADER)
const GWCS_CUBE = parse_fits_wcs(CUBE_HEADER)
const FIXTURES = joinpath(@__DIR__, "..", "test", "fixtures")
const ROMAN_TREE = GWCS._load_tagged_yaml(read(joinpath(FIXTURES, "roman_wcs.yaml"), String))
const MIXED_TREE = GWCS._load_tagged_yaml(read(joinpath(FIXTURES, "mixed_frame_wcs.yaml"), String))
const LOOKUP_TRANSFORM = BilinearLookupTable([0.0 0.1; -0.1 0.2])
const TABULAR_TABLE = FITSTabularTable((1,), reshape([10.0, 20.0, 40.0], 1, 3), ([1.0, 2.0, 3.0],))
const TABULAR_TRANSFORM = FITSTabularTransform(Val(1), (TABULAR_TABLE,), (1.0,))
const TABULAR_INVERSE = inverse_transform(TABULAR_TRANSFORM)
const ASTROPY_TABULAR_1D = GWCS.Tabular(([0.0, 1.0, 2.5, 4.0],), [1.0, 2.0, 4.0, 7.0])
const ASTROPY_TABULAR_2D = GWCS.Tabular(([0.0, 1.0, 2.5, 4.0], [-1.0, 0.0, 2.0]), [1.0 2.0 -1.0; 0.5 3.0 4.0; 2.0 -2.0 0.0; 5.0 1.0 2.5]; bounds_error=false)
const JWST_ROTATION = GWCS.Rotation3DToGWA([0.02487485736070396, -0.04155698393037499, -0.09728009804304585, -8.75], "xyzy")
const JWST_DIRECTION = SVector(0.1, -0.2, sqrt(0.95))

callable_forward(x, y) = (2x + y + 1, -x + 3y - 2)
callable_inverse(u, v) = ((3u - v - 5) / 7, (u + 2v + 3) / 7)
callable_jacobian(x, y) = SMatrix{2,2}(2, -1, 1, 3)
arithmetic_forward(x) = (x + 1) * (2x)
arithmetic_jacobian(x) = SMatrix{1,1}(4x + 2)

const NATIVE_CALLABLE_REFERENCE = AffineTransform(SMatrix{2,2}(2.0, -1.0, 1.0, 3.0), SVector(1.0, -2.0))
const CALLABLE_REFERENCE = CallableTransform{2,2}(callable_forward; inverse=callable_inverse, jacobian=callable_jacobian)
const CALLABLE_AD_REFERENCE = CallableTransform{2,2}(callable_forward; inverse=callable_inverse)
const ARITHMETIC_REFERENCE = Shift(1.0) * Scale(2.0)
const ARITHMETIC_CALLABLE = CallableTransform{1,1}(arithmetic_forward; jacobian=arithmetic_jacobian)
const NATIVE_CALLABLE_INVERSE = inverse_transform(NATIVE_CALLABLE_REFERENCE)
const CALLABLE_INVERSE = inverse_transform(CALLABLE_REFERENCE)
const FIXED_REFERENCE = fix_inputs(NATIVE_CALLABLE_REFERENCE, 2 => 300.0)
const FIXED_INVERSE = inverse_transform(FIXED_REFERENCE)
const CONSTANT_AXIS = parallel(IdentityTransform{2}(), ConstantTransform(42.0))
const ORDERED_3D_FRAME = CoordinateFrame{3}(name="ordered")
const PERMUTED_INPUT_FRAME = CoordinateFrame{3}(name="permuted_input", axes_order=(2, 3, 1))
const PERMUTED_OUTPUT_FRAME = CoordinateFrame{3}(name="permuted_output", axes_order=(3, 1, 2))
const AXIS_ORDER_TRANSFORM = AffineTransform(SMatrix{3,3}(1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0))
const ORDERED_3D_WCS = GWCS.WCS(Step(ORDERED_3D_FRAME, AXIS_ORDER_TRANSFORM), Step(CoordinateFrame{3}(name="ordered_output")))
const PERMUTED_3D_WCS = GWCS.WCS(Step(PERMUTED_INPUT_FRAME, AXIS_ORDER_TRANSFORM), Step(PERMUTED_OUTPUT_FRAME))
const DOMAIN_INPUT_FRAME = CoordinateFrame{3}(name="domain_input", axes_names=("x", "y", "slice"))
const DOMAIN_OUTPUT_FRAME = CoordinateFrame{3}(name="domain_output")
const SIMPLE_DOMAIN_BOX = BoundingBox{3}(((0.0, 5.0), (0.0, 5.0)), (1, 2))
const COMPOUND_DOMAIN_BOX = CompoundBoundingBox(Dict((1,) => SIMPLE_DOMAIN_BOX,
    (2,) => BoundingBox{3}(((10.0, 15.0), (10.0, 15.0)), (1, 2))), (3,))
const SIMPLE_DOMAIN_WCS = GWCS.WCS(Step(DOMAIN_INPUT_FRAME, IdentityTransform{3}()), Step(DOMAIN_OUTPUT_FRAME); bounding_box=SIMPLE_DOMAIN_BOX)
const COMPOUND_DOMAIN_WCS = GWCS.WCS(Step(DOMAIN_INPUT_FRAME, IdentityTransform{3}()), Step(DOMAIN_OUTPUT_FRAME); bounding_box=COMPOUND_DOMAIN_BOX)
const SELECTOR_MAPPER = ArrayLabelMapper([0 2; 1 0]; no_label=0)
const SELECTOR_LEFT = Shift(1.0) & Scale(1.0)
const SELECTOR_RIGHT = Shift(2.0) & Scale(2.0)
const SELECTOR_TRANSFORM = RegionSelector(SELECTOR_MAPPER, (1 => SELECTOR_LEFT, 2 => SELECTOR_RIGHT))
const SELECTOR_WCS = GWCS.WCS(Step(PIXEL_FRAME, SELECTOR_TRANSFORM), Step(LINEAR_FRAME))
const EDIT_FRAME = Frame2D(name="edit")
const EDIT_INSERTED_WCS = insert_frame(GWCS_LINEAR, PIXEL_FRAME, IdentityTransform{2}(), EDIT_FRAME)

function edit_sequence(wcs)
    edited = insert_frame(wcs, input_frame(wcs), IdentityTransform{2}(), EDIT_FRAME)
    edited = set_transform(edited, input_frame(wcs), EDIT_FRAME, Shift(0.0) & Shift(0.0))
    return remove_frame(edited, EDIT_FRAME)
end

const PIXEL = SVector(400.0, 300.0)
const SPECTRAL_PIXEL = SVector(2.0)
const FIXED_PIXEL = SVector(400.0)
const ARITHMETIC_PIXEL = SVector(3.0)
const PIXEL_3D = SVector(1.0, 2.0, 3.0)
const DOMAIN_INSIDE = SVector(2.0, 3.0, 1.0)
const DOMAIN_OUTSIDE = SVector(7.0, 3.0, 1.0)
const DOMAIN_BATCH = [2.0 7.0 12.0; 3.0 3.0 12.0; 1.0 1.0 2.0]
const SELECTOR_LEFT_PIXEL = SVector(0.0, 1.0)
const SELECTOR_RIGHT_PIXEL = SVector(1.0, 0.0)
const SELECTOR_MISSING_PIXEL = SVector(0.0, 0.0)
const SELECTOR_BATCH = [0.0 1.0 0.0; 1.0 0.0 0.0]
const CALLABLE_WORLD = CALLABLE_REFERENCE(PIXEL)
const FIXED_WORLD = FIXED_REFERENCE(FIXED_PIXEL)
const ORDERED_WORLD_3D = GWCS.pixel_to_world(ORDERED_3D_WCS, PIXEL_3D)
const PERMUTED_WORLD_3D = GWCS.pixel_to_world(PERMUTED_3D_WCS, PIXEL_3D)
const FITS_LINEAR_WORLD = FITSWCS.pixel_to_world(FITS_LINEAR, PIXEL)
const FITS_TAN_WORLD = FITSWCS.pixel_to_world(FITS_TAN, PIXEL)
const FITS_SIP_WORLD = FITSWCS.pixel_to_world(FITS_SIP, PIXEL)
# FITSWCS.jl pixels are one-based and GWCS.jl pixels zero-based, so the same pixel is one less in GWCS.jl.
const GWCS_LINEAR_WORLD = GWCS.pixel_to_world(GWCS_LINEAR, PIXEL .- 1)
const GWCS_TAN_WORLD = GWCS.pixel_to_world(GWCS_TAN, PIXEL .- 1)
const GWCS_SIP_WORLD = GWCS.pixel_to_world(GWCS_SIP, PIXEL .- 1)
const FITS_SPECTRAL_WORLD = FITSWCS.pixel_to_world(FITS_SPECTRAL, SPECTRAL_PIXEL)
const FITS_GRISM_WORLD = FITSWCS.pixel_to_world(FITS_GRISM, SPECTRAL_PIXEL)
const GWCS_SPECTRAL_WORLD = GWCS.pixel_to_world(GWCS_SPECTRAL, SPECTRAL_PIXEL .- 1)
const GWCS_GRISM_WORLD = GWCS.pixel_to_world(GWCS_GRISM, SPECTRAL_PIXEL .- 1)
const SKY_ROTATION_WORLD = GWCS.pixel_to_world(SKY_ROTATION_WCS, PIXEL)
const PIXEL_4D = SVector(400.0, 300.0, 3.0, 1.0)
const FITS_CUBE_WORLD = FITSWCS.pixel_to_world(FITS_CUBE, PIXEL_4D)
const GWCS_CUBE_WORLD = GWCS.pixel_to_world(GWCS_CUBE, PIXEL_4D .- 1)
const BATCH_PIXELS = reduce(hcat, [PIXEL + SVector(200cos(k), 200sin(2k)) for k in 1:1000])
const BATCH_WORLDS = GWCS.pixel_to_world(GWCS_SIP, BATCH_PIXELS)

@assert GWCS_LINEAR_WORLD ≈ FITS_LINEAR_WORLD rtol=1e-12
@assert GWCS_TAN_WORLD ≈ FITS_TAN_WORLD atol=1e-11
@assert GWCS_SIP_WORLD ≈ FITS_SIP_WORLD atol=1e-11
@assert GWCS.world_to_pixel(GWCS_LINEAR, FITS_LINEAR_WORLD) ≈ FITSWCS.world_to_pixel(FITS_LINEAR, FITS_LINEAR_WORLD) .- 1 atol=1e-10
@assert GWCS.world_to_pixel(GWCS_TAN, FITS_TAN_WORLD) ≈ FITSWCS.world_to_pixel(FITS_TAN, FITS_TAN_WORLD) .- 1 atol=1e-9
@assert GWCS.world_to_pixel(GWCS_SIP, FITS_SIP_WORLD) ≈ FITSWCS.world_to_pixel(FITS_SIP, FITS_SIP_WORLD) .- 1 atol=1e-6
@assert GWCS_SPECTRAL_WORLD ≈ FITS_SPECTRAL_WORLD rtol=1e-12
@assert GWCS_GRISM_WORLD ≈ FITS_GRISM_WORLD rtol=1e-12
@assert GWCS.world_to_pixel(GWCS_SPECTRAL, GWCS_SPECTRAL_WORLD) ≈ SPECTRAL_PIXEL .- 1 atol=1e-10
@assert GWCS.world_to_pixel(GWCS_GRISM, GWCS_GRISM_WORLD) ≈ SPECTRAL_PIXEL .- 1 atol=1e-10
@assert GWCS_CUBE_WORLD ≈ FITS_CUBE_WORLD atol=1e-9
@assert GWCS.world_to_pixel(GWCS_CUBE, GWCS_CUBE_WORLD) ≈ PIXEL_4D .- 1 atol=1e-8
@assert GWCS_SIP_NUMERICAL.backward isa GWCS.NoInverse
@assert GWCS.world_to_pixel(GWCS_SIP_NUMERICAL, GWCS_SIP_WORLD) ≈ PIXEL .- 1 atol=1e-6
@assert GWCS.world_to_pixel(SKY_ROTATION_WCS, SKY_ROTATION_WORLD) ≈ PIXEL atol=1e-6

const SUITE = BenchmarkGroup()

for operation in ("pixel_to_world", "world_to_pixel", "batch", "construction", "projections", "fits_transforms", "callable", "arithmetic", "fixed_inputs", "axis_order", "domains", "selectors", "jwst_transforms")
    SUITE[operation] = BenchmarkGroup()
end

for (name, fits, gwcs, fits_world, gwcs_world) in (
    ("FREQ-LOG", FITS_SPECTRAL, GWCS_SPECTRAL, FITS_SPECTRAL_WORLD, GWCS_SPECTRAL_WORLD),
    ("WAVE-GRI", FITS_GRISM, GWCS_GRISM, FITS_GRISM_WORLD, GWCS_GRISM_WORLD)
)
    SUITE["pixel_to_world"]["$name/FITSWCS"] = @benchmarkable FITSWCS.pixel_to_world($fits, $SPECTRAL_PIXEL) evals=100
    SUITE["pixel_to_world"]["$name/GWCS"] = @benchmarkable GWCS.pixel_to_world($gwcs, $SPECTRAL_PIXEL) evals=100
    SUITE["world_to_pixel"]["$name/FITSWCS"] = @benchmarkable FITSWCS.world_to_pixel($fits, $fits_world) evals=100
    SUITE["world_to_pixel"]["$name/GWCS"] = @benchmarkable GWCS.world_to_pixel($gwcs, $gwcs_world) evals=100
end

for (name, fits, gwcs, fits_world, gwcs_world) in (
    ("affine", FITS_LINEAR, GWCS_LINEAR, FITS_LINEAR_WORLD, GWCS_LINEAR_WORLD),
    ("TAN", FITS_TAN, GWCS_TAN, FITS_TAN_WORLD, GWCS_TAN_WORLD),
    ("TAN-SIP", FITS_SIP, GWCS_SIP, FITS_SIP_WORLD, GWCS_SIP_WORLD)
)
    SUITE["pixel_to_world"]["$name/FITSWCS"] = @benchmarkable FITSWCS.pixel_to_world($fits, $PIXEL) evals=100
    SUITE["pixel_to_world"]["$name/GWCS"] = @benchmarkable GWCS.pixel_to_world($gwcs, $PIXEL) evals=100
    SUITE["world_to_pixel"]["$name/FITSWCS"] = @benchmarkable FITSWCS.world_to_pixel($fits, $fits_world) evals=100
    SUITE["world_to_pixel"]["$name/GWCS"] = @benchmarkable GWCS.world_to_pixel($gwcs, $gwcs_world) evals=100
end

SUITE["pixel_to_world"]["RA-DEC-FREQ-STOKES/FITSWCS"] = @benchmarkable FITSWCS.pixel_to_world($FITS_CUBE, $PIXEL_4D) evals=100
SUITE["pixel_to_world"]["RA-DEC-FREQ-STOKES/GWCS"] = @benchmarkable GWCS.pixel_to_world($GWCS_CUBE, $PIXEL_4D) evals=100
SUITE["world_to_pixel"]["RA-DEC-FREQ-STOKES/FITSWCS"] = @benchmarkable FITSWCS.world_to_pixel($FITS_CUBE, $FITS_CUBE_WORLD) evals=100
SUITE["world_to_pixel"]["RA-DEC-FREQ-STOKES/GWCS"] = @benchmarkable GWCS.world_to_pixel($GWCS_CUBE, $GWCS_CUBE_WORLD) evals=100

# 1000 columns per call; divide by 1000 for the per-coordinate cost.
SUITE["batch"]["TAN-SIP pixel_to_world"] = @benchmarkable GWCS.pixel_to_world($GWCS_SIP, $BATCH_PIXELS)
SUITE["batch"]["TAN-SIP world_to_pixel"] = @benchmarkable GWCS.world_to_pixel($GWCS_SIP, $BATCH_WORLDS)
SUITE["batch"]["TAN-SIP numerical world_to_pixel"] = @benchmarkable GWCS.world_to_pixel($GWCS_SIP_NUMERICAL, $BATCH_WORLDS)
SUITE["batch"]["TAN-SIP numerical in_image"] = @benchmarkable GWCS.in_image($GWCS_SIP_NUMERICAL, $BATCH_WORLDS)

SUITE["pixel_to_world"]["sky-rotation/GWCS"] = @benchmarkable GWCS.pixel_to_world($SKY_ROTATION_WCS, $PIXEL) evals=100
SUITE["world_to_pixel"]["TAN-SIP numerical/GWCS"] = @benchmarkable GWCS.world_to_pixel($GWCS_SIP_NUMERICAL, $GWCS_SIP_WORLD) evals=100
SUITE["world_to_pixel"]["sky-rotation/GWCS"] = @benchmarkable GWCS.world_to_pixel($SKY_ROTATION_WCS, $SKY_ROTATION_WORLD) evals=100

SUITE["construction"]["affine/GWCS"] = @benchmarkable affine_wcs($(FITS_LINEAR.crpix), $(FITS_LINEAR.crval), $(FITS_LINEAR.cd)) evals=1
SUITE["construction"]["TAN/GWCS"] = @benchmarkable tan_wcs($FITS_TAN) evals=1
SUITE["construction"]["TAN-SIP/GWCS"] = @benchmarkable tan_sip_wcs($FITS_SIP, $SIP_A, $SIP_B, $SIP_AP, $SIP_BP) evals=1
SUITE["construction"]["FREQ-LOG/FITSWCS"] = @benchmarkable FITSWCS.WCS($SPECTRAL_HEADER) evals=1
SUITE["construction"]["FREQ-LOG/GWCS"] = @benchmarkable parse_fits_wcs($SPECTRAL_HEADER) evals=1
SUITE["construction"]["WAVE-GRI/FITSWCS"] = @benchmarkable FITSWCS.WCS($GRISM_HEADER) evals=1
SUITE["construction"]["WAVE-GRI/GWCS"] = @benchmarkable parse_fits_wcs($GRISM_HEADER) evals=1
SUITE["construction"]["RA-DEC-FREQ-STOKES/FITSWCS"] = @benchmarkable FITSWCS.WCS($CUBE_HEADER) evals=1
SUITE["construction"]["RA-DEC-FREQ-STOKES/GWCS"] = @benchmarkable parse_fits_wcs($CUBE_HEADER) evals=1
SUITE["construction"]["ASDF Roman fixture/GWCS"] = @benchmarkable parse_wcs($ROMAN_TREE) evals=1
SUITE["construction"]["ASDF mixed-frame fixture/GWCS"] = @benchmarkable parse_wcs($MIXED_TREE) evals=1
SUITE["construction"]["editing/set_transform"] = @benchmarkable set_transform($GWCS_LINEAR, $PIXEL_FRAME, $LINEAR_FRAME, AffineTransform($(FITS_LINEAR.cd))) evals=1
SUITE["construction"]["editing/insert_frame"] = @benchmarkable insert_frame($GWCS_LINEAR, $PIXEL_FRAME, IdentityTransform{2}(), $EDIT_FRAME) evals=1
SUITE["construction"]["editing/remove_frame"] = @benchmarkable remove_frame($EDIT_INSERTED_WCS, $EDIT_FRAME) evals=1
SUITE["construction"]["editing/sequence"] = @benchmarkable edit_sequence($GWCS_LINEAR) evals=1

SUITE["fits_transforms"]["lookup/forward"] = @benchmarkable $LOOKUP_TRANSFORM($PIXEL) evals=100
SUITE["fits_transforms"]["TAB/forward"] = @benchmarkable $TABULAR_TRANSFORM($SPECTRAL_PIXEL) evals=100
SUITE["fits_transforms"]["TAB/inverse"] = @benchmarkable $TABULAR_INVERSE(SVector(20.0)) evals=100
SUITE["fits_transforms"]["astropy tabular/1D"] = @benchmarkable $ASTROPY_TABULAR_1D(SVector(1.75)) evals=100
SUITE["fits_transforms"]["astropy tabular/1D inverse"] = @benchmarkable $(inverse_transform(ASTROPY_TABULAR_1D))(SVector(3.0)) evals=100
SUITE["fits_transforms"]["astropy tabular/2D"] = @benchmarkable $ASTROPY_TABULAR_2D(SVector(1.75, 1.0)) evals=100
SUITE["jwst_transforms"]["Unitless2DirCos"] = @benchmarkable $(GWCS.Unitless2DirCos())(SVector(0.1, -0.2)) evals=100
SUITE["jwst_transforms"]["Rotation3DToGWA"] = @benchmarkable $JWST_ROTATION($JWST_DIRECTION) evals=100
SUITE["jwst_transforms"]["Rotation3DToGWA inverse"] = @benchmarkable $(inverse_transform(JWST_ROTATION))($JWST_DIRECTION) evals=100
SUITE["jwst_transforms"]["AngleFromGratingEquation"] = @benchmarkable $(GWCS.JWSTAngleFromGratingEquation(150292.7, -1.0))(SVector(1.5e-6, 0.1, -0.2, 0.9)) evals=100
SUITE["jwst_transforms"]["Logical"] = @benchmarkable $(GWCS.Logical(:GT, 1.05, NaN))(SVector(0.5)) evals=100

const PROJECTION_COORDS = SVector(1.0, 2.0)
const NATIVE_COORDS = SVector(30.0, 60.0)

function fits_intermediate_to_native(projection, coords)
    phi, theta = FITSWCS.intermediate_to_native(projection, coords...)
    return SVector(rad2deg(phi), rad2deg(theta))
end

function fits_native_to_intermediate(projection, coords)
    return SVector(FITSWCS.native_to_intermediate(projection, deg2rad(coords[1]), deg2rad(coords[2])))
end

for (name, fits_projection, gwcs_projection) in (
    ("TAN", FITSWCS.TAN(), GnomonicProjection()),
    ("AZP", FITSWCS.AZP(1.5, 15.0), ZenithalPerspective(1.5, 15.0)),
    ("SZP", FITSWCS.SZP(1.5, 15.0, 80.0), SlantZenithalPerspective(1.5, 15.0, 80.0)),
    ("STG", FITSWCS.STG(), StereographicProjection()),
    ("SIN", FITSWCS.SIN(0.1, 0.2), SlantOrthographic(0.1, 0.2)),
    ("ARC", FITSWCS.ARC(), ZenithalEquidistant()),
    ("ZEA", FITSWCS.ZEA(), ZenithalEqualArea()),
    ("AIR", FITSWCS.AIR(75.8), AiryProjection(75.8)),
    ("ZPN", FITSWCS.ZPN(), ZenithalPolynomial()),
    ("CAR", FITSWCS.CAR(), PlateCarreeProjection()),
    ("CEA", FITSWCS.CEA(0.75), CylindricalEqualArea(0.75)),
    ("CYP", FITSWCS.CYP(1.0, 1.0), CylindricalPerspective(1.0, 1.0)),
    ("MER", FITSWCS.MER(), MercatorProjection()),
    ("SFL", FITSWCS.SFL(), SansonFlamsteedProjection()),
    ("PAR", FITSWCS.PAR(), ParabolicProjection()),
    ("MOL", FITSWCS.MOL(), MollweideProjection()),
    ("PCO", FITSWCS.PCO(), PolyconicProjection()),
    ("AIT", FITSWCS.AIT(), HammerAitoffProjection()),
    ("COP", FITSWCS.COP(45.0, 0.0), ConicPerspective(45.0)),
    ("COD", FITSWCS.COD(45.0, 0.0), ConicEquidistant(45.0)),
    ("COE", FITSWCS.COE(45.0, 0.0), ConicEqualArea(45.0)),
    ("COO", FITSWCS.COO(45.0, 0.0), ConicOrthomorphic(45.0)),
    ("BON", FITSWCS.BON(45.0), BonneProjection(45.0)),
    ("TSC", FITSWCS.TSC(), TangentialSphericalCube()),
    ("CSC", FITSWCS.CSC(), COBESphericalCube()),
    ("QSC", FITSWCS.QSC(), QuadrilateralizedSphericalCube()),
    ("HPX", FITSWCS.HPX(), HEALPixProjection()),
    ("XPH", FITSWCS.XPH(), HEALPixPolarProjection())
)
    to_native = IntermediateToNative(gwcs_projection)
    to_intermediate = NativeToIntermediate(gwcs_projection)
    tolerance = name == "CSC" ? 3e-3 : 1e-10
    @assert to_native(PROJECTION_COORDS) ≈ fits_intermediate_to_native(fits_projection, PROJECTION_COORDS) atol=tolerance
    @assert to_intermediate(NATIVE_COORDS) ≈ fits_native_to_intermediate(fits_projection, NATIVE_COORDS) atol=tolerance
    SUITE["projections"]["$name/intermediate_to_native/FITSWCS"] = @benchmarkable fits_intermediate_to_native($fits_projection, $PROJECTION_COORDS) evals=100
    SUITE["projections"]["$name/intermediate_to_native/GWCS"] = @benchmarkable $to_native($PROJECTION_COORDS) evals=100
    SUITE["projections"]["$name/native_to_intermediate/FITSWCS"] = @benchmarkable fits_native_to_intermediate($fits_projection, $NATIVE_COORDS) evals=100
    SUITE["projections"]["$name/native_to_intermediate/GWCS"] = @benchmarkable $to_intermediate($NATIVE_COORDS) evals=100
end

SUITE["callable"]["forward/native"] = @benchmarkable $NATIVE_CALLABLE_REFERENCE($PIXEL) evals=100
SUITE["callable"]["forward/wrapper"] = @benchmarkable $CALLABLE_REFERENCE($PIXEL) evals=100
SUITE["callable"]["forward/raw"] = @benchmarkable callable_forward($PIXEL[1], $PIXEL[2]) evals=100
SUITE["callable"]["inverse/native"] = @benchmarkable $NATIVE_CALLABLE_INVERSE($CALLABLE_WORLD) evals=100
SUITE["callable"]["inverse/wrapper"] = @benchmarkable $CALLABLE_INVERSE($CALLABLE_WORLD) evals=100
SUITE["callable"]["jacobian/analytical"] = @benchmarkable transform_jacobian($CALLABLE_REFERENCE, $PIXEL) evals=100
SUITE["callable"]["jacobian/ForwardDiff"] = @benchmarkable transform_jacobian($CALLABLE_AD_REFERENCE, $PIXEL) evals=100

SUITE["arithmetic"]["forward/structured"] = @benchmarkable $ARITHMETIC_REFERENCE($ARITHMETIC_PIXEL) evals=100
SUITE["arithmetic"]["forward/callable"] = @benchmarkable $ARITHMETIC_CALLABLE($ARITHMETIC_PIXEL) evals=100
SUITE["arithmetic"]["forward/raw"] = @benchmarkable arithmetic_forward($ARITHMETIC_PIXEL[1]) evals=100
SUITE["arithmetic"]["jacobian/structured"] = @benchmarkable transform_jacobian($ARITHMETIC_REFERENCE, $ARITHMETIC_PIXEL) evals=100
SUITE["arithmetic"]["jacobian/callable"] = @benchmarkable transform_jacobian($ARITHMETIC_CALLABLE, $ARITHMETIC_PIXEL) evals=100

SUITE["fixed_inputs"]["forward/structured"] = @benchmarkable $FIXED_REFERENCE($FIXED_PIXEL) evals=100
SUITE["fixed_inputs"]["forward/closure"] = @benchmarkable $NATIVE_CALLABLE_REFERENCE(SVector($FIXED_PIXEL[1], 300.0)) evals=100
SUITE["fixed_inputs"]["inverse/checked"] = @benchmarkable $FIXED_INVERSE($FIXED_WORLD) evals=100
SUITE["fixed_inputs"]["constant_axis"] = @benchmarkable $CONSTANT_AXIS($PIXEL) evals=100
SUITE["axis_order"]["forward/identity"] = @benchmarkable GWCS.pixel_to_world($ORDERED_3D_WCS, $PIXEL_3D) evals=100
SUITE["axis_order"]["forward/permuted"] = @benchmarkable GWCS.pixel_to_world($PERMUTED_3D_WCS, $PIXEL_3D) evals=100
SUITE["axis_order"]["inverse/identity"] = @benchmarkable GWCS.world_to_pixel($ORDERED_3D_WCS, $ORDERED_WORLD_3D) evals=100
SUITE["axis_order"]["inverse/permuted"] = @benchmarkable GWCS.world_to_pixel($PERMUTED_3D_WCS, $PERMUTED_WORLD_3D) evals=100
SUITE["domains"]["simple/inside"] = @benchmarkable GWCS.pixel_to_world($SIMPLE_DOMAIN_WCS, $DOMAIN_INSIDE) evals=100
SUITE["domains"]["simple/outside"] = @benchmarkable GWCS.pixel_to_world($SIMPLE_DOMAIN_WCS, $DOMAIN_OUTSIDE) evals=100
SUITE["domains"]["compound/inside"] = @benchmarkable GWCS.pixel_to_world($COMPOUND_DOMAIN_WCS, $DOMAIN_INSIDE) evals=100
SUITE["domains"]["compound/outside"] = @benchmarkable GWCS.pixel_to_world($COMPOUND_DOMAIN_WCS, $DOMAIN_OUTSIDE) evals=100
SUITE["domains"]["mask/simple/inside"] = @benchmarkable GWCS.in_domain($SIMPLE_DOMAIN_WCS, $DOMAIN_INSIDE) evals=100
SUITE["domains"]["mask/simple/outside"] = @benchmarkable GWCS.in_domain($SIMPLE_DOMAIN_WCS, $DOMAIN_OUTSIDE) evals=100
SUITE["domains"]["mask/compound/inside"] = @benchmarkable GWCS.in_domain($COMPOUND_DOMAIN_WCS, $DOMAIN_INSIDE) evals=100
SUITE["domains"]["mask/compound/outside"] = @benchmarkable GWCS.in_domain($COMPOUND_DOMAIN_WCS, $DOMAIN_OUTSIDE) evals=100
SUITE["domains"]["mask/image/inside"] = @benchmarkable GWCS.in_image($COMPOUND_DOMAIN_WCS, $DOMAIN_INSIDE) evals=100
SUITE["domains"]["mask/image/outside"] = @benchmarkable GWCS.in_image($COMPOUND_DOMAIN_WCS, $DOMAIN_OUTSIDE) evals=100
SUITE["domains"]["mask/batch"] = @benchmarkable GWCS.in_domain($COMPOUND_DOMAIN_WCS, $DOMAIN_BATCH) evals=1
SUITE["domains"]["grid/simple"] = @benchmarkable grid_from_bounding_box($SIMPLE_DOMAIN_BOX; fixed=(3 => 1.0,)) evals=1
SUITE["domains"]["grid/compound"] = @benchmarkable grid_from_bounding_box($COMPOUND_DOMAIN_BOX; selector=1) evals=1
SUITE["selectors"]["mapper/array/hit"] = @benchmarkable map_label($SELECTOR_MAPPER, $SELECTOR_LEFT_PIXEL) evals=100
SUITE["selectors"]["mapper/array/miss"] = @benchmarkable map_label($SELECTOR_MAPPER, $SELECTOR_MISSING_PIXEL) evals=100
SUITE["selectors"]["branch/direct"] = @benchmarkable $SELECTOR_LEFT($SELECTOR_LEFT_PIXEL) evals=100
SUITE["selectors"]["transform/left"] = @benchmarkable $SELECTOR_TRANSFORM($SELECTOR_LEFT_PIXEL) evals=100
SUITE["selectors"]["transform/right"] = @benchmarkable $SELECTOR_TRANSFORM($SELECTOR_RIGHT_PIXEL) evals=100
SUITE["selectors"]["transform/missing"] = @benchmarkable $SELECTOR_TRANSFORM($SELECTOR_MISSING_PIXEL) evals=100
SUITE["selectors"]["wcs/forward"] = @benchmarkable GWCS.pixel_to_world($SELECTOR_WCS, $SELECTOR_LEFT_PIXEL) evals=100
SUITE["selectors"]["wcs/batch"] = @benchmarkable GWCS.pixel_to_world($SELECTOR_WCS, $SELECTOR_BATCH) evals=1

if abspath(PROGRAM_FILE) == @__FILE__
    for name in keys(SUITE)
        println("\nBenchmark suite: $name")
        show_benchmarks(run(SUITE[name]; verbose=true))
    end
end
