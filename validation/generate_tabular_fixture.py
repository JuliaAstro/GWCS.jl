"""astropy tabular models, written by asdf-astropy, with their evaluations by `scipy.interpolate.interpn`.

The models cover linear and nearest interpolation, uneven and descending grids, a one-point axis, fill values, and
extrapolation (a missing fill value). Inputs include grid points, ties for nearest interpolation, points outside the
grid, and NaN; models with `bounds_error=True` are evaluated only inside the grid, where Python does not raise.
"""

from pathlib import Path

import asdf
import numpy as np
from astropy.modeling.models import Tabular1D, Tabular2D


def main():
    x = np.array([0.0, 1.0, 2.5, 4.0])
    y = np.array([-1.0, 0.0, 2.0])
    table = np.array([[1.0, 2.0, -1.0], [0.5, 3.0, 4.0], [2.0, -2.0, 0.0], [5.0, 1.0, 2.5]])
    transforms = {
        "linear_1d": Tabular1D(x, np.array([1.0, 3.0, 2.0, 7.0])),
        "descending_1d": Tabular1D(x[::-1], np.array([1.0, 3.0, 2.0, 7.0]), bounds_error=False),
        "nearest_1d": Tabular1D(x, np.array([1.0, 3.0, 2.0, 7.0]), method="nearest", bounds_error=False, fill_value=None),
        "extrapolate_1d": Tabular1D(x, np.array([1.0, 3.0, 2.0, 7.0]), bounds_error=False, fill_value=None),
        "ascending_1d": Tabular1D(x, np.array([1.0, 2.0, 4.0, 7.0])),
        "monotonic_1d": Tabular1D(x, np.array([10.0, 8.0, 5.0, 1.0]), bounds_error=False, fill_value=-1.0),
        "linear_2d": Tabular2D((x, y), table, bounds_error=False, fill_value=99.0),
        "nearest_2d": Tabular2D((x, y), table, method="nearest", bounds_error=False),
        "extrapolate_2d": Tabular2D((x, y[::-1]), table[:, ::-1], bounds_error=False, fill_value=None),
        "single_2d": Tabular2D((np.array([2.0]), y), table[:1], bounds_error=False, fill_value=None),
        "bounded_2d": Tabular2D((x, y), table),
    }
    inside_1d = np.array([[0.0], [0.4], [1.0], [1.75], [3.9], [4.0]])
    points_1d = np.vstack([inside_1d, [[-0.5], [5.0], [np.nan], [0.5], [3.25]]])
    inside_2d = np.array([[0.0, -1.0], [0.4, 1.5], [2.5, 0.0], [3.9, 1.99], [4.0, 2.0], [1.75, 1.0]])
    points_2d = np.vstack([inside_2d, [[-0.5, 0.0], [1.0, 3.0], [5.0, -2.0], [np.nan, 0.0], [2.0, 0.5]]])
    inputs = {name: points_2d if transform.n_inputs == 2 else points_1d for name, transform in transforms.items()}
    inputs["linear_1d"] = inputs["ascending_1d"] = inside_1d
    inputs["bounded_2d"] = inside_2d
    outputs = {name: transform(*inputs[name].T).reshape(-1, 1) for name, transform in transforms.items()}
    inverse_outputs = {name: transforms[name].inverse(outputs[name][:, 0]).reshape(-1, 1)
                       for name in ("ascending_1d", "monotonic_1d")}
    tree = {"transforms": transforms, "inputs": inputs, "outputs": outputs, "inverse_outputs": inverse_outputs}
    path = Path(__file__).parents[1] / "test" / "fixtures" / "tabular.asdf"
    asdf.AsdfFile(tree).write_to(path, all_array_storage="inline")
    print(path)


if __name__ == "__main__":
    main()
