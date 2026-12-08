"""Python GWCS evaluations of the example WCSs in test/fixtures/gwcs/wcs_examples.asdf.

The fixture is Python GWCS's docs/gwcs/wcs_examples.asdf at commit 8deb2f59d2525b6db97efbfbced42b802dac8cfa
(https://github.com/spacetelescope/gwcs/blob/8deb2f59d2525b6db97efbfbced42b802dac8cfa/docs/gwcs/wcs_examples.asdf),
distributed under the license in test/fixtures/gwcs/LICENSE.rst. It is the last version before a pre-commit hook
altered its binary blocks; later versions fail asdf's block checksum. It holds an
imaging WCS and a JWST NIRSpec slit WCS. For each, this records the world coordinates of pixels across the bounding box
(and outside it), the analytical inverse of those world coordinates, and, for the slit WCS, the coordinates at each
intermediate frame.
"""

from pathlib import Path

import asdf
import numpy as np


def main():
    fixtures = Path(__file__).parents[1] / "test" / "fixtures" / "gwcs"
    tree = {"pixels": {}, "world": {}, "inverse": {}, "frames": {}}
    with asdf.open(fixtures / "wcs_examples.asdf") as af:
        for name, (xs, ys) in {
            "image_wcs": (np.linspace(0.0, 2000.0, 5), np.linspace(0.0, 2000.0, 5)),
            "slit_wcs": (np.array([-1.0, 0.0, 100.25, 253.0, 400.5, 506.0]), np.array([0.0, 5.5, 9.5, 14.0, 19.0, 20.0])),
        }.items():
            wcs = af[name]
            x, y = (grid.ravel() for grid in np.meshgrid(xs, ys))
            with np.errstate(invalid="ignore"):
                world = np.column_stack(wcs(x, y))
                inverse = np.column_stack(wcs.backward_transform(*world.T))
            tree["pixels"][name] = np.column_stack((x, y))
            tree["world"][name] = world
            tree["inverse"][name] = inverse
            if name == "slit_wcs":
                for frame in wcs.available_frames[1:-1]:
                    with np.errstate(invalid="ignore"):
                        tree["frames"][frame] = np.column_stack(wcs.get_transform("detector", frame)(x, y))
    asdf.AsdfFile(tree).write_to(fixtures / "wcs_examples_references.asdf", all_array_storage="inline")
    print(fixtures / "wcs_examples_references.asdf")


if __name__ == "__main__":
    main()
