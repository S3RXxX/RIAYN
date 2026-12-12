"""Print the layout of an HDF5 file (datasets, shapes, dtypes, attributes) and,
for the first data matrix, row norms and the value range.

    python scripts/inspect_h5.py data/raw/<file>.h5
"""

import sys

import h5py
import numpy as np


def main(path: str) -> None:
    with h5py.File(path, "r") as f:
        print("root attrs:", dict(f.attrs))
        mats = []

        def show(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  {name:30s} {str(obj.shape):20s} {obj.dtype}  {dict(obj.attrs)}")
                if obj.ndim == 2 and obj.dtype.kind == "f":
                    mats.append(name)
            else:
                print(f"  {name}/  {dict(obj.attrs)}")

        f.visititems(show)
        # prefer the data matrix, not a gold-distance matrix
        mats.sort(key=lambda m: (m != "train", "dists" in m or "knns" in m))
        for name in mats[:1]:
            X = np.asarray(f[name][:1000], dtype=np.float32)
            norms = np.linalg.norm(X, axis=1)
            print(f"\n{name}: first 1000 rows, norm min/mean/max = "
                  f"{norms.min():.4f}/{norms.mean():.4f}/{norms.max():.4f}, "
                  f"values in [{X.min():.4f}, {X.max():.4f}], mean |x| = {np.abs(X).mean():.4f}")
        for key in ("allknn/knns", "knns"):
            if key in f:
                I = f[key][:5]
                print(f"\n{key} first rows:\n{I[:, :6]}  (min over file: {f[key][:].min()})")
                break


if __name__ == "__main__":
    main(sys.argv[1])
