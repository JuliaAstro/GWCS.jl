"""JWST pipeline transforms (stdatamodels `jwst_pipeline` tags) that NIRSpec WCSs use, written by stdatamodels.

The rotation sequence and grating parameters are those of a NIRSpec slit WCS. The inputs cover points without a result
(a negative square-root argument, a zero direction cosine, and NaN). The references come from evaluating each
transform, and each inverse that Python defines, in Python.
"""

from pathlib import Path

import asdf
import numpy as np
from stdatamodels.jwst.transforms.models import (AngleFromGratingEquation, DirCos2Unitless, Logical, Rotation3DToGWA,
                                                 Unitless2DirCos, WavelengthFromGratingEquation)


def evaluate(transform, points):
    result = transform(*points.T)
    return np.column_stack(result if isinstance(result, tuple) else (result,))


def main():
    cosines = np.array([[0.1, -0.2, np.sqrt(0.95)], [0.0, 0.0, 1.0], [0.3, 0.4, 0.0], [0.8, 0.7, 0.1]])
    transforms = {
        "to_dircos": Unitless2DirCos(),
        "from_dircos": DirCos2Unitless(),
        "rotation": Rotation3DToGWA([0.02487485736070396, -0.04155698393037499, -0.09728009804304585, -8.75], "xyzy"),
        "rotation_xyx": Rotation3DToGWA([45.0, -60.0, 60.0], "xyx"),
        "wavelength": WavelengthFromGratingEquation(150292.7, -1.0),
        "angle": AngleFromGratingEquation(150292.7, -1.0),
        "greater": Logical("GT", 1.05, np.nan),
        "less": Logical("LT", -2.2, np.nan),
        "equal": Logical("EQ", 0.5, 7.0),
        "not_equal": Logical("NE", 0.5, 7.0),
    }
    logical = np.array([[2.0], [1.05], [0.5], [-3.0], [np.nan]])
    inputs = {
        "to_dircos": np.array([[0.1, -0.2], [0.0, 0.0], [-1.5, 2.0]]),
        "from_dircos": cosines,
        "rotation": cosines,
        "rotation_xyx": cosines,
        "wavelength": np.array([[0.1, -0.2, 0.15], [-0.05, 0.3, 0.2]]),
        "angle": np.array([[1.5e-6, 0.1, -0.2, 0.9], [3.0e-6, -0.05, 0.3, 0.8], [1.0e-5, 0.1, 0.2, 0.9]]),
        "greater": logical, "less": logical, "equal": logical, "not_equal": logical,
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        outputs = {name: evaluate(t, inputs[name]) for name, t in transforms.items()}
        inverses = {name: transforms[name].inverse for name in ("rotation", "rotation_xyx")}
        inverse_outputs = {name: evaluate(t, outputs[name]) for name, t in inverses.items()}
    tree = {"transforms": transforms, "inputs": inputs, "outputs": outputs, "inverse_outputs": inverse_outputs}
    path = Path(__file__).parents[1] / "test" / "fixtures" / "jwst_transforms.asdf"
    asdf.AsdfFile(tree).write_to(path, all_array_storage="inline")
    print(path)


if __name__ == "__main__":
    main()
