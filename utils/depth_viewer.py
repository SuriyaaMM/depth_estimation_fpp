import matplotlib.pyplot as plt
import numpy as np
import OpenEXR


def read_exr(path, verbose=False):
    """Return the first data layer of a Blender EXR as a 2D float32 array."""
    with OpenEXR.File(path) as f:
        channels = f.channels()
        if verbose:
            print("channels in file:", list(channels.keys()))
        # Prefer a channel that looks like depth/mask data; otherwise take the first
        key = next(
            (k for k in channels if any(t in k for t in ("Depth", "Mask", ".V", ".Z"))),
            next(iter(channels)),
        )
        px = np.asarray(channels[key].pixels)
        print(px.shape)
    if px.ndim == 3:  # e.g. RGB stored together: take one channel
        px = px[..., 0]
    return px.astype(np.float32)


depth = read_exr(
    "/mnt/DATA/EE23B054/BTP/fpp/data/phase_shifted/train/teapot/depths1/depth_0000.exr",
    verbose=True,
)
plt.figure()
plt.imshow(depth)
plt.colorbar()
plt.show()
