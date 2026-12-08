using ASDF
using Logging
using GWCS: AbstractTransform, AffineTransform, AiryProjection, AnnotatedTransform, ArithmeticTransform, BoundingBox, CompositeFrame,
            CompoundBoundingBox, CoordinateFrame, FixedInputsTransform, GnomonicProjection, IdentityTransform, IntermediateToNative,
            NativeToIntermediate, PIXEL, Rotation3D, SPATIAL, SPECTRAL, STOKES, SlantOrthographic, SlantZenithalPerspective, StereographicProjection,
            TIME, Tabular, ZenithalEqualArea, ZenithalEquidistant, ZenithalPerspective, axis_names, axis_physical_types, axis_units, bounded_axes, bounds,
            default_transform_registry, fix_inputs, ignored_axes, input_dimension, input_names, inverse_transform, offset_to_time, output_names,
            parse_transform, selector_axes, selector_ignored, to_metadata, transform, transform_name

@testset "Metadata parsing" begin
    metadata = read(joinpath(@__DIR__, "fixtures", "roman_wcs.yaml"), String)
    wcs = parse_wcs(metadata)

    @test wcs.name == "roman_test"
    @test wcs.pixel_shape == (20, 30)
    @test available_frames(wcs) == ("detector", "v2v3", "v2v3vacorr", "world")
    @test input_frame(wcs).unit == ("pixel", "pixel")
    @test output_frame(wcs).reference_frame === :ICRS
    @test wcs.backward isa AbstractTransform

    world = pixel_to_world(wcs, 11.0, 22.0)
    @test world ≈ SVector(1.0, 2.0) atol=1e-12
    @test world_to_pixel(wcs, world) ≈ SVector(11.0, 22.0) atol=1e-10
    @test all(isnan, pixel_to_world(wcs, 21.0, 22.0))

    # As in Python GWCS, axes_order only labels the transform inputs, and the file lists axes_names in the frame's own
    # order: the pixels, pixel_shape, and bounding box are unchanged, and only the names of the transform inputs swap.
    permuted_metadata = replace(metadata, "axes_order: [0, 1]" => "axes_order: [1, 0]"; count=1)
    permuted_wcs = parse_wcs(permuted_metadata)
    @test pixel_axis_names(permuted_wcs) == ("y", "x")
    @test input_frame(permuted_wcs).axes_names == ("x", "y")
    @test permuted_wcs.pixel_shape == (20, 30)
    @test permuted_wcs.bounding_box.intervals == ((-0.5, 19.5), (-0.5, 29.5))
    @test pixel_to_world(permuted_wcs, 11.0, 22.0) ≈ world atol=1e-12
    @test world_to_pixel(permuted_wcs, world) ≈ SVector(11.0, 22.0) atol=1e-10
    @test all(isnan, pixel_to_world(permuted_wcs, 21.0, 22.0))
    permuted_slice = fix_inputs(permuted_wcs, "x" => 22.0)
    @test permuted_slice.pixel_shape == (20,)
    @test permuted_slice.bounding_box.intervals == ((-0.5, 19.5),)
    @test pixel_to_world(permuted_slice, 11.0) ≈ world atol=1e-12
    invalid_order = replace(metadata, "axes_order: [0, 1]" => "axes_order: [0, 2]"; count=1)
    @test_throws "axes_order must be a permutation of 1:2" parse_wcs(invalid_order)

    bad = replace(metadata, "transform/shift-1.4.0" => "transform/not_supported-1.4.0"; count=1)
    @test_throws "unsupported transform tag" parse_wcs(bad)

    legacy_constant = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/constant-1.3.0>
    value: 42
    """))
    @test input_dimension(legacy_constant) == 0
    @test legacy_constant(SVector{0,Float64}()) == SVector(42)
    @test inverse_transform(legacy_constant)(SVector(42.0)) == SVector{0,Float64}()

    current_constant = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/constant-1.6.0>
    value: 3.5
    dimensions: 2
    name: background
    inputs: [x, y]
    outputs: [value]
    """))
    @test input_dimension(current_constant) == 2
    @test current_constant(SVector(1.0, 2.0)) == SVector(3.5)
    @test transform_name(current_constant) == "background"
    @test input_names(current_constant) == ("x", "y")
    @test output_names(current_constant) == ("value",)

    fixed_metadata = """
    !<tag:stsci.edu:asdf/transform/fix_inputs-1.4.0>
    forward:
      - !<tag:stsci.edu:asdf/transform/concatenate-1.3.0>
        forward:
          - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 1.0}
          - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 2.0}
        name: detector_offsets
        inputs: [x, y]
        outputs: [u, v]
      - keys: [y]
        values: [10.0]
    """
    fixed = parse_transform(GWCS._load_tagged_yaml(fixed_metadata))
    @test fixed isa FixedInputsTransform{1,2,2}
    @test transform_name(fixed) == "detector_offsets"
    @test input_names(fixed) == ("x",)
    @test fixed(SVector(3.0)) == SVector(4.0, 12.0)
    @test inverse_transform(fixed)(SVector(4.0, 12.0)) == SVector(3.0)
    @test all(isnan, inverse_transform(fixed)(SVector(4.0, 13.0)))

    positional = replace(fixed_metadata, "keys: [y]" => "keys: [1]")
    @test parse_transform(GWCS._load_tagged_yaml(positional))(SVector(3.0)) == SVector(4.0, 12.0)

    concatenated_default_names = """
    !<tag:stsci.edu:asdf/transform/fix_inputs-1.4.0>
    forward:
      - !<tag:stsci.edu:asdf/transform/concatenate-1.3.0>
        forward:
          - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 1.0}
          - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 2.0}
      - keys: [x1]
        values: [10.0]
    """
    @test parse_transform(GWCS._load_tagged_yaml(concatenated_default_names))(SVector(3.0)) == SVector(4.0, 12.0)

    implicit_names = """
    !<tag:stsci.edu:asdf/transform/fix_inputs-1.4.0>
    forward:
      - !<tag:stsci.edu:asdf/transform/polynomial-1.2.0>
        coefficients: [[1.0, 2.0], [3.0, 0.0]]
      - keys: [x]
        values: [2.0]
    """
    implicit = parse_transform(GWCS._load_tagged_yaml(implicit_names))
    @test implicit(SVector(4.0)) == SVector(15.0)

    bad_dimensions = """
    !<tag:stsci.edu:asdf/transform/constant-1.6.0>
    value: 1
    dimensions: 3
    """
    @test_throws "constant dimensions must be 1 or 2 at transform" parse_transform(GWCS._load_tagged_yaml(bad_dimensions))
    @test_throws "keys and values must have equal lengths" parse_transform(GWCS._load_tagged_yaml(replace(fixed_metadata, "values: [10.0]" => "values: []")))
    @test_throws "is not among" parse_transform(GWCS._load_tagged_yaml(replace(fixed_metadata, "keys: [y]" => "keys: [z]")))
    duplicate = replace(fixed_metadata, "keys: [y]" => "keys: [0, x]", "values: [10.0]" => "values: [10.0, 11.0]")
    @test_throws "same input cannot be fixed more than once" parse_transform(GWCS._load_tagged_yaml(duplicate))
end

@testset "Metadata schema versions" begin
    registry = default_transform_registry()
    transform_versions = Dict(
        "compose" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "concatenate" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "add" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "subtract" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "multiply" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "divide" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "power" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "shift" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "scale" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "identity" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "affine" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0", v"1.5.0"),
        "gnomonic" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "zenithal_perspective" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0", v"1.5.0"),
        "slant_zenithal_perspective" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "stereographic" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "slant_orthographic" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "zenithal_equidistant" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "zenithal_equal_area" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "airy" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0"),
        "rotate3d" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0", v"1.5.0"),
        "constant" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0", v"1.5.0", v"1.6.0"),
        "remap_axes" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0", v"1.5.0"),
        "polynomial" => (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0"),
        "rotate_sequence_3d" => (v"1.0.0", v"1.1.0", v"1.2.0")
    )
    for (name, versions) in transform_versions
        registration = only(registry.registrations["tag:stsci.edu:asdf/transform/$name"])
        @test registration.versions == versions
    end
    @test only(registry.registrations["tag:stsci.edu:asdf/transform/fix_inputs"]).versions == (v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0")
    @test only(registry.registrations["tag:stsci.edu:gwcs/spherical_cartesian"]).versions == (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0")
    @test only(registry.registrations["tag:stsci.edu:gwcs/regions_selector"]).versions == (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0")
    @test registry.schemas["tag:stsci.edu:gwcs/wcs"].versions == (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0", v"1.4.0")
    @test registry.schemas["tag:stsci.edu:gwcs/step"].versions == (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0")
    @test registry.schemas["tag:stsci.edu:gwcs/frame"].versions == (v"1.0.0", v"1.1.0", v"1.2.0")
    @test registry.schemas["tag:stsci.edu:gwcs/label_mapper"].versions == (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0")
    @test registry.schemas["tag:stsci.edu:asdf/transform/property/bounding_box"].versions == (v"1.0.0", v"1.1.0", v"1.2.0")
    @test registry.schemas["tag:astropy.org:astropy/coordinates/frames/icrs"].versions == (v"1.0.0", v"1.1.0", v"1.2.0", v"1.3.0")
    @test registry.schemas["tag:stsci.edu:asdf/core/ndarray"].versions == (v"1.0.0", v"1.1.0", v"1.2.0")

    function minimal_wcs(wcs_version, step_version, frame_version; pixel_shape=false)
        shape = pixel_shape ? "pixel_shape: [10]\n" : ""
        return """
        !<tag:stsci.edu:gwcs/wcs-$wcs_version>
        name: versioned
        $(shape)steps:
          - !<tag:stsci.edu:gwcs/step-$step_version>
            frame: !<tag:stsci.edu:gwcs/frame-$frame_version>
              name: input
              naxes: 1
            transform: !<tag:stsci.edu:asdf/transform/identity-1.4.0> {n_dims: 1}
          - !<tag:stsci.edu:gwcs/step-$step_version>
            frame: !<tag:stsci.edu:gwcs/frame-$frame_version>
              name: output
              naxes: 1
        """
    end

    cases = (
        (v"1.0.0", v"1.0.0", v"1.0.0"),
        (v"1.1.0", v"1.1.0", v"1.0.0"),
        (v"1.2.0", v"1.1.0", v"1.0.0"),
        (v"1.3.0", v"1.2.0", v"1.1.0"),
        (v"1.4.0", v"1.3.0", v"1.2.0")
    )
    for (wcs_version, step_version, frame_version) in cases
        wcs = parse_wcs(minimal_wcs(wcs_version, step_version, frame_version; pixel_shape=wcs_version >= v"1.2.0"))
        @test pixel_to_world(wcs, 2.0) == SVector(2.0)
    end

    @test_throws "unsupported metadata tag version tag:stsci.edu:gwcs/wcs-1.5.0" parse_wcs(minimal_wcs(v"1.5.0", v"1.3.0", v"1.2.0"; pixel_shape=true))
    wrong_step = replace(minimal_wcs(v"1.0.0", v"1.0.0", v"1.0.0"), "gwcs/step-1.0.0" => "gwcs/frame-1.0.0"; count=1)
    @test_throws "expected metadata tag tag:stsci.edu:gwcs/step" parse_wcs(wrong_step)
    @test_throws "property pixel_shape is not supported" parse_wcs(minimal_wcs(v"1.1.0", v"1.1.0", v"1.0.0"; pixel_shape=true))
    @test_throws "expected a string at wcs/name" parse_wcs(replace(minimal_wcs(v"1.4.0", v"1.3.0", v"1.2.0"), "name: versioned" => "name: 1"))
    @test_throws "expected an array at wcs/steps" parse_wcs("!<tag:stsci.edu:gwcs/wcs-1.4.0> {name: bad, steps: {}}")
    @test_throws "unsupported transform tag version tag:stsci.edu:asdf/transform/shift-1.5.0" parse_transform(GWCS._load_tagged_yaml("!<tag:stsci.edu:asdf/transform/shift-1.5.0> {offset: 1}"))

    @test parse_transform(GWCS._load_tagged_yaml("!<tag:stsci.edu:asdf/transform/constant-1.3.0> {value: 2}"))(SVector{0,Float64}()) == SVector(2)
    @test_throws "property dimensions is not supported" parse_transform(GWCS._load_tagged_yaml("!<tag:stsci.edu:asdf/transform/constant-1.3.0> {value: 2, dimensions: 1}"))
    @test_throws "missing required property dimensions" parse_transform(GWCS._load_tagged_yaml("!<tag:stsci.edu:asdf/transform/constant-1.4.0> {value: 2}"))
    @test_throws "expected a unitless numeric value at transform/value" parse_transform(GWCS._load_tagged_yaml("!<tag:stsci.edu:asdf/transform/constant-1.6.0> {value: bad, dimensions: 1}"))

    affine_ndarray = """
    !<tag:stsci.edu:asdf/transform/affine-1.5.0>
    matrix: !<tag:stsci.edu:asdf/core/ndarray-9.0.0>
      data: [[1.0, 0.0], [0.0, 1.0]]
      shape: [2, 2]
    """
    @test_throws "unsupported metadata tag version tag:stsci.edu:asdf/core/ndarray-9.0.0" parse_transform(GWCS._load_tagged_yaml(affine_ndarray))

    roman = read(joinpath(@__DIR__, "fixtures", "roman_wcs.yaml"), String)
    for version in ("1.2.0", "1.3.0")
        @test output_frame(parse_wcs(replace(roman, "icrs-1.1.0" => "icrs-$version"))).reference_frame === :ICRS
    end
end

@testset "ASDF region selectors" begin
    metadata = read(joinpath(@__DIR__, "fixtures", "asdf_selectors.yaml"), String)
    fixture = GWCS._load_tagged_yaml(metadata)

    array = parse_transform(fixture["array"])
    @test array isa AnnotatedTransform
    @test input_names(array) == ("x", "y")
    @test output_names(array) == ("u", "v")
    @test array(SVector(0.0, 1.0)) == SVector(1.0, 1.0)
    @test array(SVector(1.0, 0.0)) == SVector(3.0, 0.0)
    # `undefined_transform_value: -100` is retained but not returned: a region miss evaluates to NaN.
    @test all(isnan, array(SVector(0.0, 0.0)))
    ignored_array_sentinel = parse_transform(GWCS._load_tagged_yaml(replace(metadata, "no_label: 0" => "no_label: 99"))["array"])
    @test all(isnan, ignored_array_sentinel(SVector(0.0, 0.0)))

    dictionary = parse_transform(fixture["dictionary"])
    @test dictionary(SVector(-2.0005, 8.0)) == SVector(10.0)
    @test dictionary(SVector(3.0, 8.0)) == SVector(20.0)
    @test all(isnan, dictionary(SVector(0.0, 8.0)))

    range = parse_transform(fixture["range"])
    @test range(SVector(1.0, 8.0)) == SVector(10.0)
    @test range(SVector(3.0, 8.0)) == SVector(20.0)
    @test all(isnan, range(SVector(2.0, 8.0)))

    transform_mapper = parse_transform(fixture["transform"])
    @test transform_mapper(SVector(99.0, 8.0)) == SVector(10.0)

    allocated_parsed_selector(transform, coordinate) = @allocated transform(coordinate)
    array(SVector(0.0, 1.0))
    @test @inferred(array(SVector(0.0, 1.0))) == SVector(1.0, 1.0)
    @test allocated_parsed_selector(array, SVector(0.0, 1.0)) == 0

    @test_throws "label and transform arrays must have equal lengths at transform/selector" parse_transform(GWCS._load_tagged_yaml(replace(metadata, "labels: [1, 2]" => "labels: [1]"; count=1))["array"])
    converted_labels = parse_transform(GWCS._load_tagged_yaml(replace(metadata, "labels: [1, 2]" => "labels: [1.0, 2.0]"; count=1))["array"])
    @test converted_labels(SVector(0.0, 1.0)) == SVector(1.0, 1.0)
    nonintegral = replace(metadata, "mapper: [[0, 2], [1, 0]]" => "mapper: [[0.0, 2.0], [1.5, 0.0]]"; count=1)
    @test_throws "array labels cannot be converted from Float64 to Int64 at transform/label_mapper/mapper" parse_transform(GWCS._load_tagged_yaml(nonintegral)["array"])
    bad_mapping = replace(metadata, "mapping: [0]" => "mapping: [0, 1]"; count=1)
    @test_throws "input mapping has output dimension 2, expected 1 at transform/label_mapper/inputs_mapping" parse_transform(GWCS._load_tagged_yaml(bad_mapping)["dictionary"])
    overlapping = replace(metadata, "labels: [[0.0, 2.0], [2.0, 4.0]]" => "labels: [[0.0, 3.0], [2.0, 4.0]]")
    @test_throws "range label-mapper intervals must not overlap at transform/label_mapper" parse_transform(GWCS._load_tagged_yaml(overlapping)["range"])
end

@testset "ASDF bounding-box metadata" begin
    fixture = GWCS._load_tagged_yaml(read(joinpath(@__DIR__, "fixtures", "asdf_bounding_boxes.yaml"), String))

    simple = parse_wcs(fixture["simple_ignored"])
    @test simple.bounding_box isa BoundingBox{3}
    @test bounded_axes(simple.bounding_box) == (1, 2)
    @test ignored_axes(simple.bounding_box) == (3,)
    # The intervals apply to the transform inputs x and y whatever the input frame's axes_order, as in Python GWCS.
    @test simple.bounding_box.intervals == ((0.0, 5.0), (10.0, 15.0))
    @test pixel_to_world(simple, 2.0, 12.0, 100.0) == SVector(2.0, 12.0, 100.0)
    @test all(isnan, pixel_to_world(simple, 12.0, 2.0, 100.0))

    compound = parse_wcs(fixture["compound"])
    @test compound.bounding_box isa CompoundBoundingBox{3}
    @test selector_axes(compound.bounding_box) == (3,)
    @test selector_ignored(compound.bounding_box) == (true,)
    @test Set(keys(compound.bounding_box.boxes)) == Set(((1,), (2,)))
    @test pixel_to_world(compound, 2.0, 3.0, 1.0) == SVector(2.0, 3.0, 1.0)
    @test all(isnan, pixel_to_world(compound, 2.0, 3.0, 2.0))
    @test all(isnan, pixel_to_world(compound, 2.0, 3.0, 3.0))

    metadata = read(joinpath(@__DIR__, "fixtures", "asdf_bounding_boxes.yaml"), String)
    for version in ("1.0.0", "1.1.0", "1.2.0")
        versioned = replace(metadata, "property/bounding_box-1.2.0" => "property/bounding_box-$version",
            "property/compound_bounding_box-1.2.0" => "property/compound_bounding_box-$version")
        parsed = GWCS._load_tagged_yaml(versioned)
        @test parse_wcs(parsed["simple_ignored"]).bounding_box isa BoundingBox{3}
        @test parse_wcs(parsed["compound"]).bounding_box isa CompoundBoundingBox{3}
    end

    bad_version = replace(metadata, "property/bounding_box-1.2.0" => "property/bounding_box-1.3.0"; count=1)
    @test_throws "supported versions are {1.0.0, 1.1.0, 1.2.0}" parse_wcs(GWCS._load_tagged_yaml(bad_version)["simple_ignored"])

    @test_throws "is not among" parse_wcs(GWCS._load_tagged_yaml(replace(metadata, "x: [0.0, 5.0]" => "bad: [0.0, 5.0]"; count=1))["simple_ignored"])
    @test_throws "account for every transform input" parse_wcs(GWCS._load_tagged_yaml(replace(metadata, "ignore: [slice]" => "ignore: []"; count=1))["simple_ignored"])
    @test_throws "cannot be both bounded and ignored" parse_wcs(GWCS._load_tagged_yaml(replace(metadata, "ignore: [slice]" => "ignore: [x, slice]"; count=1))["simple_ignored"])
    @test_throws "selector key has length" parse_wcs(GWCS._load_tagged_yaml(replace(metadata, "key: [1]" => "key: [1, 2]"; count=1))["compound"])
    @test_throws "selector keys must be unique" parse_wcs(GWCS._load_tagged_yaml(replace(metadata, "key: [2]" => "key: [1]"; count=1))["compound"])
    @test_throws "expected a boolean" parse_wcs(GWCS._load_tagged_yaml(replace(metadata, "ignore: true" => "ignore: yes"; count=1))["compound"])
    quantity = replace(metadata, "x: [0.0, 5.0]" => "x: [!<tag:stsci.edu:asdf/unit/quantity-1.2.0> {value: 0.0, unit: pixel}, 5.0]"; count=1)
    @test_throws "expected a unitless numeric value" parse_wcs(GWCS._load_tagged_yaml(quantity)["simple_ignored"])

    allocated_compound_metadata(wcs, coords) = @allocated pixel_to_world(wcs, coords)
    coords = SVector(2.0, 3.0, 1.0)
    pixel_to_world(compound, coords)
    @test @inferred(pixel_to_world(compound, coords)) == coords
    @test allocated_compound_metadata(compound, coords) == 0
end

@testset "ASDF arithmetic transforms" begin
    function arithmetic_metadata(name; version="1.4.0")
        return """
        !<tag:stsci.edu:asdf/transform/$name-$version>
        forward:
          - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 1.0}
          - !<tag:stsci.edu:asdf/transform/scale-1.4.0> {factor: 2.0}
        """
    end

    expected = Dict("add" => 10.0, "subtract" => -2.0, "multiply" => 24.0, "divide" => 2 / 3, "power" => 4096.0)
    for version in ("1.0.0", "1.4.0"), (name, value) in expected
        parsed = parse_transform(GWCS._load_tagged_yaml(arithmetic_metadata(name; version)))
        @test parsed isa ArithmeticTransform
        @test parsed(SVector(3.0)) == SVector(value)
    end

    annotated = parse_transform(GWCS._load_tagged_yaml(arithmetic_metadata("add") * """
    name: combined
    inputs: [detector]
    outputs: [world]
    inverse: !<tag:stsci.edu:asdf/transform/compose-1.3.0>
      forward:
        - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: -1.0}
        - !<tag:stsci.edu:asdf/transform/scale-1.4.0> {factor: 0.3333333333333333}
    """))
    @test transform_name(annotated) == "combined"
    @test input_names(annotated) == ("detector",)
    @test output_names(annotated) == ("world",)
    @test inverse_transform(annotated)(SVector(10.0)) ≈ SVector(3.0)

    fixture = GWCS._load_tagged_yaml(read(joinpath(@__DIR__, "fixtures", "asdf_arithmetic.yaml"), String))
    for (name, value) in expected
        @test parse_transform(fixture["arithmetic"][name])(SVector(3.0)) == SVector(value)
    end
    @test parse_transform(fixture["arithmetic"]["nested"])(SVector(3.0)) == SVector(-20.0)

    parsed = parse_transform(fixture["arithmetic"]["multiply"])
    allocated_parsed_arithmetic(transform, coordinate) = @allocated transform(coordinate)
    parsed(SVector(3.0))
    @test @inferred(parsed(SVector(3.0))) == SVector(24.0)
    @test allocated_parsed_arithmetic(parsed, SVector(3.0)) == 0

    @test_throws "expected an array at transform/forward" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/add-1.4.0>
    forward: invalid
    """))
    @test_throws "must contain exactly two transforms at transform/forward" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/add-1.4.0>
    forward:
      - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 1.0}
    """))
    @test_throws "must contain exactly two transforms at transform/forward" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/add-1.4.0>
    forward:
      - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 1.0}
      - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 2.0}
      - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 3.0}
    """))
    @test_throws "input dimensions 1 and 2 at transform" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/add-1.4.0>
    forward:
      - !<tag:stsci.edu:asdf/transform/shift-1.4.0> {offset: 1.0}
      - !<tag:stsci.edu:asdf/transform/identity-1.4.0> {n_dims: 2}
    """))
    for name in keys(expected)
        @test_throws "unsupported transform tag version" parse_transform(GWCS._load_tagged_yaml(arithmetic_metadata(name; version="1.5.0")))
    end
end

@testset "ASDF explicit inverses of mismatched dimensions" begin
    # The NIRSpec camera model's layout: no stored inverse here fits its own node; only their composition fits the whole.
    inmap = """
      - !<tag:stsci.edu:asdf/transform/remap_axes-1.4.0>
        mapping: [0, 1, 0, 1]
        inverse: !<tag:stsci.edu:asdf/transform/identity-1.4.0> {n_dims: 2}
    """
    polynomials = """
      - !<tag:stsci.edu:asdf/transform/concatenate-1.3.0>
        forward:
          - !<tag:stsci.edu:asdf/transform/polynomial-1.2.0>
            coefficients: [[0.0, 0.0], [2.0, 0.0]]
            inverse: !<tag:stsci.edu:asdf/transform/polynomial-1.2.0> {coefficients: [[0.0, 0.0], [0.5, 0.0]]}
          - !<tag:stsci.edu:asdf/transform/polynomial-1.2.0>
            coefficients: [[0.0, 3.0], [0.0, 0.0]]
            inverse: !<tag:stsci.edu:asdf/transform/polynomial-1.2.0> {coefficients: [[0.0, 0.25], [0.0, 0.0]]}
    """
    outmap = """
      - !<tag:stsci.edu:asdf/transform/identity-1.4.0>
        n_dims: 2
        inverse: !<tag:stsci.edu:asdf/transform/remap_axes-1.4.0> {mapping: [0, 1, 0, 1]}
    """
    compose_yaml(parts...) = "!<tag:stsci.edu:asdf/transform/compose-1.3.0>\nforward:\n" * join(parts)
    nested = "  - " * replace(compose_yaml(inmap, polynomials), "\n" => "\n    ") * "\n"
    for metadata in (compose_yaml(inmap, polynomials, outmap), compose_yaml(nested, outmap))
        camera = parse_transform(GWCS._load_tagged_yaml(metadata))
        @test camera(SVector(1.0, 2.0)) == SVector(2.0, 6.0)
        @test inverse_transform(camera)(SVector(2.0, 6.0)) == SVector(1.0, 1.5)
        @test inverse_transform(parse_transform(to_metadata(camera)))(SVector(2.0, 6.0)) == SVector(1.0, 1.5)
    end

    # A stored inverse that no enclosing composition resolves leaves its transform without one, as in astropy.
    @test !GWCS.has_inverse(parse_transform(GWCS._load_tagged_yaml(compose_yaml(inmap, polynomials))))
    @test !GWCS.has_inverse(parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/remap_axes-1.4.0>
    mapping: [0, 1, 0, 1]
    inverse: !<tag:stsci.edu:asdf/transform/identity-1.4.0> {n_dims: 2}
    """)))
    @test !GWCS.has_inverse(parse_transform(GWCS._load_tagged_yaml(compose_yaml(outmap, outmap))))
    # A part without an inverse leaves the composition without one, and a node's own inverse replaces the parts'.
    no_inverse = replace(polynomials, r"\n *inverse: [^\n]*" => "")
    @test inverse_transform(parse_transform(GWCS._load_tagged_yaml(compose_yaml(inmap, no_inverse, outmap)))) isa GWCS.NoInverse
    explicit = parse_transform(GWCS._load_tagged_yaml(compose_yaml(inmap, polynomials) * "inverse: !<tag:stsci.edu:asdf/transform/identity-1.4.0> {n_dims: 2}\n"))
    @test inverse_transform(explicit)(SVector(2.0, 6.0)) == SVector(2.0, 6.0)
    # Even when the parts' inverses do not combine, here or in a nested composition.
    replaced = compose_yaml(outmap, outmap) * "inverse: !<tag:stsci.edu:asdf/transform/identity-1.4.0> {n_dims: 2}\n"
    @test inverse_transform(parse_transform(GWCS._load_tagged_yaml(replaced)))(SVector(2.0, 6.0)) == SVector(2.0, 6.0)
    nested_failure = "  - " * replace(compose_yaml(outmap, outmap), "\n" => "\n    ") * "\n"
    @test inverse_transform(parse_transform(GWCS._load_tagged_yaml(compose_yaml(nested_failure) * "inverse: !<tag:stsci.edu:asdf/transform/identity-1.4.0> {n_dims: 2}\n")))(SVector(2.0, 6.0)) == SVector(2.0, 6.0)

    # Across the steps of a WCS, as in a NIRSpec slit WCS: neither step's stored inverse fits it, but together they do.
    first_step = parse_transform(GWCS._load_tagged_yaml(compose_yaml(inmap, polynomials)))
    second_step = parse_transform(GWCS._load_tagged_yaml(compose_yaml(outmap)))
    wcs = WCS(GWCS.Step(GWCS.Frame2D(name="detector"), first_step), GWCS.Step(GWCS.Frame2D(name="middle"), second_step), GWCS.Step(GWCS.Frame2D(name="world")))
    @test world_to_pixel(wcs, SVector(2.0, 6.0)) == SVector(1.0, 1.5)
    @test GWCS.get_transform(wcs, "world", "detector")(SVector(2.0, 6.0)) == SVector(1.0, 1.5)
    @test GWCS.get_transform(wcs, "middle", "detector") isa GWCS.NoInverse && GWCS.get_transform(wcs, "world", "middle") isa GWCS.NoInverse
    written = parse_wcs(to_metadata(wcs))
    @test world_to_pixel(written, SVector(2.0, 6.0)) == SVector(1.0, 1.5)
    # Each stored inverse is written back on the node that stored it.
    @test to_metadata(written) == to_metadata(wcs)
    @test_throws "the explicit inverses of the pipeline's transforms do not combine into an inverse of the 2 -> 2 pipeline" WCS(GWCS.Step(GWCS.Frame2D(name="detector"), first_step), GWCS.Step(GWCS.Frame2D(name="world")))
    @test_throws "the explicit inverses of the pipeline's transforms do not combine" WCS(GWCS.Step(GWCS.Frame2D(name="detector"), second_step), GWCS.Step(GWCS.Frame2D(name="middle"), second_step), GWCS.Step(GWCS.Frame2D(name="world")))
end

@testset "ASDF transform parser parity" begin
    default_identity = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/identity-1.0.0> {}
    """))
    @test default_identity isa IdentityTransform{1}
    @test default_identity(SVector(2.0)) == SVector(2.0)

    identity_transform = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/identity-1.4.0>
    n_dims: 2
    name: passthrough
    inputs: [x, y]
    outputs: [x, y]
    """))
    @test identity_transform isa AnnotatedTransform
    @test identity_transform(SVector(1.0, 2.0)) == SVector(1.0, 2.0)
    @test transform_name(identity_transform) == "passthrough"
    @test input_names(identity_transform) == ("x", "y")

    affine_transform = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/affine-1.5.0>
    matrix: [[1.0, 0.2], [-0.1, 2.0]]
    translation: [3.0, 4.0]
    """))
    @test affine_transform isa AffineTransform
    @test affine_transform(SVector(1.0, 2.0)) ≈ SVector(4.4, 7.9)
    @test inverse_transform(affine_transform)(SVector(4.4, 7.9)) ≈ SVector(1.0, 2.0)

    untranslated_affine = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/affine-1.0.0>
    matrix: [[2, 0], [0, 3]]
    """))
    @test untranslated_affine(SVector(1.0, 2.0)) == SVector(2.0, 6.0)

    pix2sky = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/gnomonic-1.4.0> {}
    """))
    sky2pix = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/gnomonic-1.4.0>
    direction: sky2pix
    """))
    @test pix2sky isa IntermediateToNative{GnomonicProjection}
    @test sky2pix isa NativeToIntermediate{GnomonicProjection}
    @test pix2sky(SVector(0.0, 0.0)) == SVector(0.0, 90.0)
    @test sky2pix(pix2sky(SVector(1.0, 2.0))) ≈ SVector(1.0, 2.0) atol=1e-14

    projection_metadata = (
        ("zenithal_perspective-1.5.0", "{direction: sky2pix, mu: 1.5, gamma: 15.0}", ZenithalPerspective),
        ("slant_zenithal_perspective-1.4.0", "{direction: sky2pix, mu: 1.5, phi0: 15.0, theta0: 80.0}", SlantZenithalPerspective),
        ("stereographic-1.4.0", "{direction: sky2pix}", StereographicProjection),
        ("slant_orthographic-1.4.0", "{direction: sky2pix, xi: 0.1, eta: 0.2}", SlantOrthographic),
        ("zenithal_equidistant-1.4.0", "{direction: sky2pix}", ZenithalEquidistant),
        ("zenithal_equal_area-1.4.0", "{direction: sky2pix}", ZenithalEqualArea),
        ("airy-1.4.0", "{direction: sky2pix, theta_b: 75.8}", AiryProjection)
    )
    for (tag, properties, projection_type) in projection_metadata
        parsed = parse_transform(GWCS._load_tagged_yaml("""
        !<tag:stsci.edu:asdf/transform/$tag> $properties
        """))
        @test parsed isa NativeToIntermediate
        @test parsed.projection isa projection_type
        @test inverse_transform(parsed)(parsed(SVector(30.0, 60.0))) ≈ SVector(30.0, 60.0) atol=1e-10
    end
    default_azp = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/zenithal_perspective-1.5.0> {}
    """))
    @test default_azp.projection.mu == 0
    @test default_azp.projection.gamma == 0

    native_to_celestial = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate3d-1.5.0>
    phi: 10.0
    theta: 20.0
    psi: 180.0
    direction: native2celestial
    """))
    celestial_to_native = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate3d-1.5.0>
    phi: 10.0
    theta: 20.0
    psi: 180.0
    direction: celestial2native
    """))
    @test native_to_celestial(SVector(12.0, -30.0)) ≈ SVector(145.01018272767303, -75.24513591095288) atol=1e-12
    @test celestial_to_native(SVector(359.9, 45.0)) ≈ SVector(196.21638139950392, 63.638550548244325) atol=1e-12

    euler = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate3d-1.5.0>
    phi: 1.0
    theta: 2.0
    psi: 3.0
    direction: xyz
    """))
    @test euler(SVector(12.0, -30.0)) ≈ SVector(8.212668948253533, -28.241984629262163) atol=1e-12
    @test inverse_transform(euler)(euler(SVector(12.0, -30.0))) ≈ SVector(12.0, -30.0) atol=1e-12

    cartesian_sequence = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate_sequence_3d-1.2.0>
    angles: [1.0, 2.0, 3.0]
    axes_order: zyx
    rotation_type: cartesian
    """))
    @test cartesian_sequence isa Rotation3D

    spherical_sequence = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate_sequence_3d-1.2.0>
    angles: [1.0, 2.0, 3.0]
    axes_order: zyx
    rotation_type: spherical
    """))
    @test spherical_sequence(SVector(359.9, 45.0)) ≈ SVector(2.0762391545553562, 46.9751052168514) atol=1e-12
    @test inverse_transform(spherical_sequence)(spherical_sequence(SVector(12.0, -30.0))) ≈ SVector(12.0, -30.0) atol=1e-12

    fixture = read(joinpath(@__DIR__, "fixtures", "asdf_parser_wcs.yaml"), String)
    wcs = parse_wcs(fixture)
    @test available_frames(wcs) == ("detector", "world")
    @test pixel_to_world(wcs, 10.0, 20.0) ≈ SVector(84.0630895015013, -5.2010549426502735) atol=1e-12
    @test world_to_pixel(wcs, 84.0630895015013, -5.2010549426502735) ≈ SVector(10.0, 20.0) atol=1e-10
    @test @inferred(pixel_to_world(wcs, SVector(10.0, 20.0))) ≈ SVector(84.0630895015013, -5.2010549426502735) atol=1e-12

    allocated_parsed_forward(wcs, coords) = @allocated pixel_to_world(wcs, coords)
    allocated_parsed_inverse(wcs, coords) = @allocated world_to_pixel(wcs, coords)
    pixel_to_world(wcs, SVector(10.0, 20.0))
    world_to_pixel(wcs, SVector(84.0630895015013, -5.2010549426502735))
    @test allocated_parsed_forward(wcs, SVector(10.0, 20.0)) == 0
    @test allocated_parsed_inverse(wcs, SVector(84.0630895015013, -5.2010549426502735)) == 0

    @test_throws "identity dimension must be positive at transform/n_dims" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/identity-1.4.0> {n_dims: 0}
    """))
    @test_throws "input names have length 1, expected 2 at transform/inputs" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/identity-1.4.0>
    n_dims: 2
    inputs: [x]
    """))
    @test_throws "affine matrix must be 2 x 2 at transform/matrix" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/affine-1.5.0>
    matrix: [[1.0]]
    """))
    @test_throws "matrix rows must have equal lengths at transform/matrix" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/affine-1.5.0>
    matrix: [[1.0, 0.0], [0.0]]
    """))
    @test_throws "affine translation must have length 2 at transform/translation" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/affine-1.5.0>
    matrix: [[1.0, 0.0], [0.0, 1.0]]
    translation: [1.0]
    """))
    @test_throws "expected one of pix2sky, sky2pix, got sideways at transform/direction" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/gnomonic-1.4.0> {direction: sideways}
    """))
    @test_throws "zenithal perspective projection is undefined for mu = -1 at transform" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/zenithal_perspective-1.5.0> {mu: -1}
    """))
    # Angle quantities are read in degrees and give the transform a plain number would.
    gamma_quantity = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/zenithal_perspective-1.5.0>
    gamma: !<tag:stsci.edu:asdf/unit/quantity-1.2.0> {value: 15.0, unit: deg}
    """))
    @test gamma_quantity(SVector(0.3, 0.4)) == parse_transform(GWCS._load_tagged_yaml("!<tag:stsci.edu:asdf/transform/zenithal_perspective-1.5.0> {gamma: 15.0}"))(SVector(0.3, 0.4))
    @test_throws "missing required property psi at transform" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate3d-1.5.0>
    phi: 1.0
    theta: 2.0
    direction: xyz
    """))
    phi_quantity = parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate3d-1.5.0>
    phi: !<tag:stsci.edu:asdf/unit/quantity-1.2.0> {value: 1.0, unit: deg}
    theta: 2.0
    psi: 3.0
    direction: xyz
    """))
    @test phi_quantity(SVector(10.0, 20.0)) == parse_transform(GWCS._load_tagged_yaml("!<tag:stsci.edu:asdf/transform/rotate3d-1.5.0> {phi: 1.0, theta: 2.0, psi: 3.0, direction: xyz}"))(SVector(10.0, 20.0))
    @test_throws "rotation axes must contain only x, y, or z at transform/axes_order" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate_sequence_3d-1.2.0>
    angles: [1.0, 2.0]
    axes_order: za
    rotation_type: cartesian
    """))
    @test_throws "the number of angles must match axes_order at transform" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate_sequence_3d-1.2.0>
    angles: [1.0, 2.0]
    axes_order: xyz
    rotation_type: spherical
    """))
    @test_throws "supported versions are {1.0.0, 1.1.0, 1.2.0, 1.3.0, 1.4.0}" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/identity-1.5.0> {n_dims: 1}
    """))
    @test_throws "supported versions are {1.0.0, 1.1.0, 1.2.0, 1.3.0, 1.4.0, 1.5.0}" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate3d-1.6.0>
    phi: 1.0
    theta: 2.0
    psi: 3.0
    direction: xyz
    """))
    @test_throws "supported versions are {1.0.0, 1.1.0, 1.2.0}" parse_transform(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:asdf/transform/rotate_sequence_3d-1.3.0>
    angles: [1.0]
    axes_order: x
    rotation_type: cartesian
    """))
end

@testset "Frame metadata parsing" begin
    metadata = read(joinpath(@__DIR__, "fixtures", "mixed_frame_wcs.yaml"), String)
    wcs = parse_wcs(metadata)
    output = output_frame(wcs)

    @test input_frame(wcs) isa CoordinateFrame{5}
    @test pixel_axis_types(wcs) == ntuple(_ -> PIXEL, 5)
    @test output isa CompositeFrame{5}
    @test output.axes_order == (2, 5, 1, 4, 3)
    @test world_axis_names(wcs) == ("wave", "lon", "stokes", "time", "lat")
    @test world_axis_types(wcs) == (SPECTRAL, SPATIAL, STOKES, TIME, SPATIAL)
    @test world_axis_physical_types(wcs) == ("em.wl", "pos.eq.ra", "phys.polarization.stokes", "time", "pos.eq.dec")
    @test world_axis_units(wcs) == ("nm", "deg", "", "s", "deg")
    @test output.frames[1].reference_frame === :ICRS
    @test output.frames[3].reference_epoch == 100.0
    @test output.frames[3].time_scale == "utc"
    @test output.frames[3].time_format == "jd"
    @test output.frames[3].location === nothing
    @test output.frames[3].reference_frame isa AbstractDict
    @test offset_to_time(output.frames[3], 86400.0) == 101.0
    @test axis_names(GWCS._subset_frame(output, (1, 3))) == ("wave", "lon")

    pixels = SVector(1.0, 2.0, 3.0, 4.0, 5.0)
    @test pixel_to_world(wcs, pixels) == pixels
    @test world_to_pixel(wcs, pixels) == pixels
    @test axis_correlation_matrix(wcs) == [i == j for i in 1:5, j in 1:5]

    bad_child = replace(metadata, "axes_names: [wave]" => "axes_names: [wave, extra]")
    @test_throws "axes_names has length 2, expected 1 at wcs/steps/2/frame/frames/2" parse_wcs(bad_child)
    duplicate_order = replace(metadata, "axes_order: [0]" => "axes_order: [1]"; count=1)
    @test_throws "axes_order entries must be unique at wcs/steps/2/frame" parse_wcs(duplicate_order)

    scalar_time = GWCS._parse_frame(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:gwcs/temporal_frame-1.2.0>
    name: time
    reference_frame: !<tag:stsci.edu:asdf/time/time-1.4.0> 2010-01-01T00:00:00
    """), "frame")
    @test scalar_time.reference_frame isa GWCS.TaggedScalar
    @test scalar_time.reference_epoch == "2010-01-01T00:00:00"
    @test_throws "does not support offset arithmetic" offset_to_time(scalar_time, 1.0)

    unnamed = GWCS._parse_frame(GWCS._load_tagged_yaml("""
    !<tag:stsci.edu:gwcs/frame-1.2.0>
    name: unnamed
    naxes: 1
    axes_type: [PIXEL]
    axes_names: [null]
    """), "frame")
    @test axis_names(unnamed) == ("",)
    @test axis_physical_types(unnamed) == ("custom:PIXEL",)
end

@testset "astropy FITS WCS tag" begin
    # validation/generate_astropy_wcs_fixture.py: astropy WCSs as asdf-astropy writes them, with astropy's zero-based results.
    fixture = with_logger(NullLogger()) do
        ASDF.load(joinpath(@__DIR__, "fixtures", "astropy_wcs.asdf"); extensions=true)
    end
    sip = parse_wcs(fixture["sip"])
    @test sip.pixel_shape == (1024, 1024)
    @test sip.bounding_box === nothing
    @test maximum(abs, pixel_to_world(sip, fixture["sip_pixels"][]) - fixture["sip_world"][]) < 1e-10
    @test maximum(abs, world_to_pixel(sip, fixture["sip_world"][]; tolerance=1e-12) - fixture["sip_pixels"][]) < 1e-8
    bounded = parse_wcs(fixture["bounded"])
    @test bounds(bounded.bounding_box, 1) == (-0.5, 199.5) && bounds(bounded.bounding_box, 2) == (-0.5, 99.5)
    @test maximum(abs, pixel_to_world(bounded, fixture["bounded_pixels"][]) - fixture["bounded_world"][]) < 1e-10
    @test all(isnan, pixel_to_world(bounded, 200.0, 0.0))
    # asdf-astropy omits the alternate key, so it comes from the header's WCSAXESa card.
    alternate = parse_wcs(fixture["alternate"])
    @test maximum(abs, pixel_to_world(alternate, fixture["alternate_pixels"][]) - fixture["alternate_world"][]) < 1e-12
    @test axis_units(output_frame(alternate)) == ("mm", "mm")

    astropy_wcs(cards; wcs_version="1.0.0", fits_version="1.2.0", attrs="{naxis: 2, pixel_bounds: null, pixel_shape: null}", extra_hdu="") = """
    !<tag:astropy.org:astropy/wcs/wcs-$wcs_version>
    attrs: $attrs
    hdulist: !<tag:astropy.org:astropy/fits/fits-$fits_version>
    - header: $cards
    $extra_hdu
    """
    cards = "[[NAXIS, 0], [WCSAXES, 2], [CTYPE1, RA---TAN], [CTYPE2, DEC--TAN], [CRPIX1, 11.0], [CRPIX2, 21.0], [CRVAL1, 30.0], [CRVAL2, 45.0], [CDELT1, -0.001], [CDELT2, 0.001], [COMMENT, a note]]"
    tan = parse_wcs(astropy_wcs(cards))
    @test pixel_to_world(tan, 10.0, 20.0) ≈ SVector(30.0, 45.0) atol=1e-12
    alternate_cards = "[[WCSAXESA, 2], [CTYPE1A, XLIN], [CTYPE2A, YLIN], [CRPIX1A, 1.0], [CRPIX2A, 1.0], [CDELT1A, 0.5], [CDELT2A, 0.5]]"
    # Pixel 1 is FITS pixel 2, one 0.5 step from CRPIX; the default primary WCS this must not fall back to gives 2.
    @test pixel_to_world(parse_wcs(astropy_wcs(alternate_cards)), 1.0, 1.0) == SVector(0.5, 0.5)
    @test pixel_to_world(parse_wcs(astropy_wcs(alternate_cards; attrs="{naxis: 2, key: A}")), 1.0, 1.0) == SVector(0.5, 0.5)
    @test_throws "the header holds WCS representations with keys ' ', 'A' and attrs names none" parse_wcs(astropy_wcs("[[WCSAXES, 2], [WCSAXESA, 2], [CTYPE1, RA---TAN], [CTYPE2, DEC--TAN]]"))
    @test_throws "unsupported metadata tag version tag:astropy.org:astropy/wcs/wcs-2.0.0" parse_wcs(astropy_wcs(cards; wcs_version="2.0.0"))
    @test_throws "unsupported metadata tag version tag:astropy.org:astropy/fits/fits-9.0.0" parse_wcs(astropy_wcs(cards; fits_version="9.0.0"))
    @test_throws "astropy FITS WCS attribute keysel is not supported" parse_wcs(astropy_wcs(cards; attrs="{naxis: 2, keysel: [image]}"))
    @test_throws "extension HDUs, which hold lookup distortions and -TAB arrays, are not supported" parse_wcs(astropy_wcs(cards; extra_hdu="- header: [[XTENSION, IMAGE], [EXTNAME, WCSDVARR]]"))
    @test_throws "a FITS card holds a keyword, a value, and a comment" parse_wcs(astropy_wcs("[[CTYPE1, RA---TAN, a, b]]"))
end

@testset "Python frame axis order" begin
    # Python GWCS returns coordinates in transform order and labels them through axes_order, reporting the frame's axis
    # metadata in transform order; the file stores each frame's lists in its own order
    # (validation/generate_axes_order_fixture.py).
    fixture = with_logger(NullLogger()) do
        ASDF.load(joinpath(@__DIR__, "fixtures", "axes_order.asdf"); extensions=true)
    end
    for (name, node) in fixture["wcs"]
        wcs = parse_wcs(node)
        axes = fixture["axes"][name]
        for candidate in (wcs, parse_wcs(to_metadata(wcs)))
            @test collect(pixel_axis_names(candidate)) == axes["pixel_axis_names"]
            @test collect(world_axis_names(candidate)) == axes["world_axis_names"]
            @test collect(world_axis_physical_types(candidate)) == axes["world_axis_physical_types"]
            @test collect(world_axis_units(candidate)) == axes["world_axis_units"]
            @test pixel_to_world(candidate, fixture["wcs_inputs"][name][]) ≈ fixture["wcs_outputs"][name][] atol=1e-14
        end
    end

    celestial = parse_wcs(fixture["wcs"]["celestial"])
    # The bounding box and pixel shape apply to the transform inputs whatever the input frame's order.
    @test celestial.pixel_shape == (100, 50)
    @test pixel_to_world(celestial, 99.0, 49.0) ≈ fixture["outside"]["celestial"][][:, 1] atol=1e-14
    @test all(isnan, pixel_to_world(celestial, 49.0, 99.0)) && all(isnan, fixture["outside"]["celestial"][][:, 2])
    @test input_frame(celestial).axes_names == ("x", "y") && output_frame(celestial).axes_names == ("lon", "lat")
    @test pixel_axis_names(celestial) == ("y", "x")
    # The latitude is the first world axis here.
    @test pixel_area(celestial, 20.0, 40.0) ≈ 1e-3 * 2e-3 * cosd(pixel_to_world(celestial, 20.0, 40.0)[1]) * deg2rad(1.0)^2 rtol=1e-14
    # The lists are written back in the frame's own order.
    written = to_metadata(output_frame(celestial))
    @test collect(written["axes_names"]) == ["lon", "lat"]
    @test collect(written["axis_physical_types"]) == ["pos.eq.ra", "pos.eq.dec"]
    @test written["axes_order"] == [1, 0]
end

@testset "Zenithal Jacobians in Python pipelines" begin
    # wcs_from_fiducial composes TAN and a sky rotation; plane (0, 0) is the native pole, where the native longitude is
    # undefined, and the projection and rotation are differentiated together there.
    fiducial = with_logger(NullLogger()) do
        parse_wcs(ASDF.load(joinpath(@__DIR__, "fixtures", "quantities.asdf"); extensions=true)["wcs"]["fiducial"])
    end
    @test pixel_to_world_jacobian(fiducial, 0.0, 0.0) ≈ [1 / cosd(45.0) 0; 0 1] rtol=1e-14
    @test world_to_pixel_jacobian(fiducial, pixel_to_world(fiducial, 0.0, 0.0)) ≈ [cosd(45.0) 0; 0 1] rtol=1e-14
end

@testset "JWST pipeline transforms" begin
    fixture = with_logger(NullLogger()) do
        ASDF.load(joinpath(@__DIR__, "fixtures", "jwst_transforms.asdf"); extensions=true)
    end
    columns(matrix) = (SVector{size(matrix, 1)}(matrix[:, j]) for j in axes(matrix, 2))
    # stdatamodels writes each transform, and the references are its own evaluations, so the results agree bit for bit.
    matches(result, reference) = all(((a, b),) -> isequal(a, b), zip(result, reference))
    for (name, node) in fixture["transforms"]
        transform = parse_transform(node)
        written = parse_transform(to_metadata(transform))
        for (input, output) in zip(columns(fixture["inputs"][name][]), columns(fixture["outputs"][name][]))
            @test matches(transform(input), output)
            @test matches(written(input), output)
        end
        haskey(fixture["inverse_outputs"], name) || continue
        for (output, inverse) in zip(columns(fixture["outputs"][name][]), columns(fixture["inverse_outputs"][name][]))
            @test matches(inverse_transform(transform)(output), inverse)
        end
    end

    @test inverse_transform(GWCS.Unitless2DirCos())(GWCS.Unitless2DirCos()(SVector(0.1, -0.2))) ≈ SVector(0.1, -0.2) rtol=1e-15
    @test !GWCS.has_inverse(GWCS.JWSTWavelengthFromGratingEquation(150292.7, -1.0))
    @test !GWCS.has_inverse(GWCS.Logical(:GT, 1.0, NaN))
    @test GWCS.Logical("ne", 0.5, 7.0)(SVector(NaN)) |> only |> isnan
    @test GWCS.transform_dependencies(GWCS.JWSTAngleFromGratingEquation(150292.7, -1.0)) == Bool[1 1 0 0; 0 0 1 0; 1 1 1 0]
    rotation = GWCS.Rotation3DToGWA([0.0249, -0.0416, -0.0973, -8.75], "xyzy")
    @test GWCS.transform_jacobian(rotation, SVector(0.1, -0.2, sqrt(0.95))) ≈ GWCS.ForwardDiff.jacobian(x -> rotation(SVector{3}(x)), [0.1, -0.2, sqrt(0.95)])
    allocated_jwst(transform, coords) = @allocated transform(coords)
    for (transform, coords) in ((rotation, SVector(0.1, -0.2, sqrt(0.95))), (GWCS.Logical(:LT, -2.2, NaN), SVector(-3.0)),
                                (GWCS.JWSTAngleFromGratingEquation(150292.7, -1.0), SVector(1.5e-6, 0.1, -0.2, 0.9)))
        @inferred transform(coords)
        allocated_jwst(transform, coords)
        @test allocated_jwst(transform, coords) == 0
    end

    jwst(tag, body) = GWCS._load_tagged_yaml("!<tag:stsci.edu:jwst_pipeline/$tag>\n$body")
    @test_throws "expected one of to_dircos, unitless2directional, from_dircos, directional2unitless, got cosines at transform/model_type" parse_transform(jwst("coords-1.1.0", "model_type: cosines"))
    @test_throws "the number of angles must match axes_order at transform" parse_transform(jwst("rotation_sequence-1.1.0", "angles: [1.0, 2.0]\naxes_order: xyz"))
    @test_throws "rotation axes must contain only x, y, or z at transform/axes_order" parse_transform(jwst("rotation_sequence-1.1.0", "angles: [1.0, 2.0]\naxes_order: xw"))
    @test_throws "missing required property output" parse_transform(jwst("grating_equation-1.1.0", "groove_density: 1.0\norder: 1"))
    @test_throws "arrays, which apply element by element to an input array, are not supported at transform/compareto" parse_transform(jwst("logical-1.1.0", "condition: GT\ncompareto: [1.0, 2.0]\nvalue: 0.0"))
    @test_throws "expected one of GT, LT, EQ, NE, got GE at transform/condition" parse_transform(jwst("logical-1.1.0", "condition: GE\ncompareto: 1.0\nvalue: 0.0"))
    @test parse_transform(jwst("logical-0.7.0", "condition: gt\ncompareto: 1.0\nvalue: 0.0"))(SVector(2.0)) == SVector(0.0)
    @test_throws "unsupported transform tag version" parse_transform(jwst("logical-1.3.0", "condition: GT\ncompareto: 1.0\nvalue: 0.0"))
end

@testset "ASDF tabular transforms" begin
    fixture = with_logger(NullLogger()) do
        ASDF.load(joinpath(@__DIR__, "fixtures", "tabular.asdf"); extensions=true)
    end
    columns(matrix) = (SVector{size(matrix, 1)}(matrix[:, j]) for j in axes(matrix, 2))
    # scipy sums 2D corners in another association when its fast path applies, so 2D values agree to an ulp.
    matches(result, reference) = isequal(result, reference) || abs(result - reference) <= 2eps(max(1.0, abs(reference)))
    for (name, node) in fixture["transforms"]
        transform = parse_transform(node)
        written = parse_transform(to_metadata(transform))
        for (input, output) in zip(columns(fixture["inputs"][name][]), columns(fixture["outputs"][name][]))
            @test matches(only(transform(input)), only(output))
            @test matches(only(written(input)), only(output))
        end
        @test GWCS.has_inverse(transform) == haskey(fixture["inverse_outputs"], name)
        haskey(fixture["inverse_outputs"], name) || continue
        for (output, inverse) in zip(columns(fixture["outputs"][name][]), columns(fixture["inverse_outputs"][name][]))
            @test matches(only(inverse_transform(transform)(output)), only(inverse))
        end
    end

    # Where Python raises for bounds_error=True, the transform gives NaN.
    bounded = Tabular(([0.0, 1.0, 2.5],), [1.0, 3.0, 2.0])
    @test isnan(only(bounded(SVector(-0.5))))
    @test isnan(only(bounded(SVector(NaN))))
    @test bounded(SVector(1.75)) == SVector(2.5)
    @test bounded(SVector(1.75f0)) isa SVector{1,Float64}
    @test GWCS.transform_jacobian(bounded, SVector(1.75)) ≈ fill(-1 / 1.5, 1, 1) rtol=1e-15
    plane = Tabular(([0.0, 1.0], [0.0, 2.0, 3.0]), [1.0 2.0 4.0; 3.0 5.0 6.0]; bounds_error=false, fill_value=nothing)
    allocated_tabular(transform, coords) = @allocated transform(coords)
    for (transform, coords) in ((bounded, SVector(1.75)), (plane, SVector(0.25, 2.5)))
        @inferred transform(coords)
        allocated_tabular(transform, coords)
        @test allocated_tabular(transform, coords) == 0
    end
    @test plane(SVector(0.25, 2.5)) ≈ SVector(0.75 * 3.0 + 0.25 * 5.5)
    @test_throws "tabular points along axis 2 must be strictly ascending or descending" Tabular(([0.0, 1.0], [0.0, 2.0, 2.0]), ones(2, 3))
    @test_throws "tabular axis 1 has 3 points and 2 values" Tabular(([0.0, 1.0, 2.0], [0.0, 2.0, 3.0]), ones(2, 3))
    @test_throws "tabular method must be linear or nearest, got :cubic" Tabular(([0.0, 1.0],), [1.0, 2.0]; method=:cubic)
    @test_throws "only one- and two-dimensional tabular models can be written" to_metadata(Tabular(([0.0, 1.0], [0.0, 1.0], [0.0, 1.0]), ones(2, 2, 2)))

    tabular(body) = GWCS._load_tagged_yaml("!<tag:stsci.edu:asdf/transform/tabular-1.4.0>\n$body")
    @test_throws "the splinef2d tabular method is not supported at transform/method" parse_transform(tabular("lookup_table: [1.0, 2.0]\npoints: [[0.0, 1.0]]\nmethod: splinef2d"))
    @test_throws "missing required property points" parse_transform(tabular("lookup_table: [1.0, 2.0]"))
    @test_throws "a 1-dimensional lookup table needs 1 point arrays, got 2 at transform/points" parse_transform(tabular("lookup_table: [1.0, 2.0]\npoints: [[0.0, 1.0], [0.0, 1.0]]"))
    @test_throws "tabular points along axis 1 must be strictly ascending or descending at transform" parse_transform(tabular("lookup_table: [1.0, 2.0]\npoints: [[1.0, 1.0]]"))
    @test_throws "tabular points and lookup tables with units are not supported at transform/lookup_table" parse_transform(tabular("""
    lookup_table: !<tag:stsci.edu:asdf/unit/quantity-1.2.0> {value: [1.0, 2.0], unit: m}
    points: [[0.0, 1.0]]
    """))
    # The schema's defaults, and extrapolation without a fill value, as asdf-astropy reads it.
    defaults = parse_transform(tabular("lookup_table: [1.0, 2.0]\npoints: [[0.0, 1.0]]"))
    @test defaults.method === :linear && defaults.bounds_error && defaults.fill_value === nothing
end

@testset "Python GWCS example WCSs" begin
    # Python GWCS's docs/gwcs/wcs_examples.asdf: an imaging WCS and a JWST NIRSpec slit WCS, whose `gwa` frame names two
    # axes for three direction cosines and whose stored inverses fit only across steps.
    examples, references = with_logger(NullLogger()) do
        ASDF.load(joinpath(@__DIR__, "fixtures", "gwcs", "wcs_examples.asdf"); extensions=true), ASDF.load(joinpath(@__DIR__, "fixtures", "gwcs", "wcs_examples_references.asdf"); extensions=true)
    end
    rows(matrix) = (SVector{size(matrix, 1)}(matrix[:, j]) for j in axes(matrix, 2))
    matches(result, reference; atol) = all(map((r, p) -> isnan(r) && isnan(p) || isapprox(r, p; atol, rtol=1e-12), result, reference))
    for name in ("image_wcs", "slit_wcs")
        wcs = parse_wcs(examples[name])
        written = parse_wcs(to_metadata(wcs))
        for (pixel, world, inverse) in zip(rows(references["pixels"][name][]), rows(references["world"][name][]), rows(references["inverse"][name][]))
            @test matches(pixel_to_world(wcs, pixel), world; atol=1e-12)
            @test matches(pixel_to_world(written, pixel), world; atol=1e-12)
            all(isfinite, world) || continue
            # One ulp of the world coordinate is about 1e-10 pixel.
            @test world_to_pixel(wcs, world; with_bounding_box=false) ≈ inverse atol=1e-9
            @test world_to_pixel(written, world; with_bounding_box=false) ≈ inverse atol=1e-9
        end
    end
    slit = parse_wcs(examples["slit_wcs"])
    @test axis_names(GWCS.get_frame(slit, "gwa")) == ("alpha_in", "beta_in")
    for (frame, values) in references["frames"]
        for (pixel, reference) in zip(rows(references["pixels"]["slit_wcs"][]), rows(values[]))
            @test matches(GWCS.transform(slit, "detector", frame, pixel), reference; atol=1e-14)
        end
    end
    # Only the steps after oteip complete the msa_frame step's stored inverse.
    @test GWCS.get_transform(slit, "oteip", "detector") isa GWCS.NoInverse
    pixel = SVector(253.0, 9.5)
    world = pixel_to_world(slit, pixel)
    # Julia 1.10 cannot infer the nested compositions of this pipeline (feature_list.md).
    old_inference = VERSION < v"1.11"
    @test Base.return_types(pixel_to_world, (typeof(slit), typeof(pixel))) == [SVector{3,Float64}] broken=old_inference
    @test Base.return_types(world_to_pixel, (typeof(slit), typeof(world))) == [SVector{2,Float64}] broken=old_inference
    allocated_forward(wcs, coords) = @allocated pixel_to_world(wcs, coords)
    allocated_inverse(wcs, coords) = @allocated world_to_pixel(wcs, coords)
    allocated_forward(slit, pixel), allocated_inverse(slit, world)
    @test allocated_forward(slit, pixel) == 0 broken=old_inference
    @test allocated_inverse(slit, world) == 0 broken=old_inference
end
