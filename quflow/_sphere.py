"""Interactive, browser-rendered QuFlow animations."""
import base64
import json
from pathlib import Path

import numpy as np

from .utils import sphgrid


def _outlines(constraints, N):
    """Convert the plotter's fixed level sets to unit vectors, facing lon=0."""
    import contourpy

    resolution = max(N, constraints.min_N)
    theta, phi = sphgrid(resolution)
    # Match the displayed orientation of the Hammer map and SVG importer.
    longitude = np.append(phi[0], 2 * np.pi) - np.pi
    latitude = theta[:, 0] - np.pi / 2
    lines = []
    fields = constraints._contour_functions(resolution)
    for field, level in zip(fields, constraints.level_sets):
        # Close the final longitude cell before extracting the contours.
        generator = contourpy.contour_generator(
            x=longitude, y=latitude, z=np.column_stack((field, field[:, 0]))
        )
        for line in generator.lines(level):
            lon, lat = line.T
            xyz = np.column_stack((np.sin(lon) * np.cos(lat), np.sin(lat),
                                   np.cos(lon) * np.cos(lat)))
            lines.append(xyz.round(8).tolist())
    return lines


class _SphereViewer:
    """Keep the compact movie independent of the notebook widget runtime."""

    def __init__(self, frames, config):
        self._frames = frames
        self._config = config
        self._script = Path(__file__).with_name("_sphere.js").read_text(encoding="utf-8")
        self._widget = None

    def _repr_mimebundle_(self, **kwargs):
        if self._widget is None:
            try:
                import anywidget
                import traitlets
            except ImportError:
                return {"text/plain": (
                    "For inline playback, run %pip install anywidget in this kernel "
                    "and display the viewer again. You can also use "
                    "viewer.save_html('simulation_3d.html') without anywidget."
                )}

            class Globe(anywidget.AnyWidget):
                _esm = self._script
                config = traitlets.Dict().tag(sync=True)
                frames = traitlets.Bytes().tag(sync=True)

            self._widget = Globe(config=self._config, frames=self._frames)
        return self._widget._repr_mimebundle_(**kwargs)

    def save_html(self, filename):
        """Write a self-contained interactive page to a path, usable offline."""
        config = json.dumps(self._config, separators=(",", ":"), allow_nan=False)
        with Path(filename).open("w", encoding="utf-8") as page:
            page.write("""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QuFlow | Sphere viewer</title>
<style>
body { margin: 0; background: #eef2f6; display: grid; min-height: 100vh; place-items: center; }
main { width: 100%; min-width: 0; }
</style>
<main></main>
<script type="module">
""")
            page.write(self._script)
            page.write(f"\nconst config = {config};\n")
            page.write("const bytes = atob('")
            page.write(base64.b64encode(self._frames).decode("ascii"))
            page.write("""');
const frames = new Uint8Array(bytes.length);
for (let i = 0; i < bytes.length; i++) frames[i] = bytes.charCodeAt(i);
mount(document.querySelector("main"), config, frames);
</script>
</html>
""")


def sphere_viewer(states, constraint_animation_args=None, *, time=None, fps=25,
                  cmap="RdBu_r", width=1240, globe_size=840, lighting=True):
    """Display a draggable globe in a notebook or export it as standalone HTML.

    Parameters
    ----------
    states : array_like, shape (frames, N, 2*N-1)
        Real samples on the QuFlow spherical grid, e.g. ``sim['funL2']``
        or ``sim['fun']``. Select one component of a multicomponent run.
    constraint_animation_args : pair, optional
        Constraint functions and level sets, as in ``create_animation``.
    time : array_like, optional
        Simulation time at each frame, for display only.
    fps : float, default 25
        Playback speed in frames per second.
    cmap : str or matplotlib.colors.Colormap, default 'RdBu_r'
        Colormap evaluated over the same symmetric limits for all frames.
    width : int, default 1240
        Maximum viewer width in pixels. Controls move below the globe
        when the notebook cell is too narrow to fit them beside it.
    globe_size : int, default 840
        Maximum animation height in pixels. The canvas fills the available
        width and the globe scales with the shorter side to stay circular.
    lighting : bool, default True
        Start with shading, a highlight and a shadow. Turn off 3D lighting
        in the viewer to compare the unshaded colors with the legend.

    Returns
    -------
    viewer
        Display as the last expression of a notebook cell with ``anywidget``
        installed, or use ``viewer.save_html("simulation_3d.html")``. Both
        views use WebGL 2. The browser receives all frames as 8-bit display
        values. For long runs, slice states and time with the same stride.
    """
    from matplotlib.pyplot import get_cmap

    for name, size in (("width", width), ("globe_size", globe_size)):
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
            raise ValueError(f"{name} must be a positive integer in pixels.")
    if not isinstance(lighting, (bool, np.bool_)):
        raise ValueError("lighting must be True or False.")

    states = np.asarray(states)
    if (states.ndim != 3 or not len(states) or states.shape[1] < 2
            or states.shape[2] != 2 * states.shape[1] - 1
            or states.dtype.kind not in "iuf"):
        raise ValueError("states must be nonempty real grids of shape (frames, N, 2*N-1).")
    if (not np.isscalar(fps) or np.asarray(fps).dtype.kind not in "iuf"
            or not np.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be a finite positive number.")
    if time is not None:
        time = np.asarray(time)
        if (time.shape != (len(states),) or time.dtype.kind not in "iuf"
                or not np.isfinite(time).all()):
            raise ValueError("time must have one finite value per frame.")
        time = time.astype(float).tolist()

    outlines = []
    if constraint_animation_args is not None:
        from .constraints import ConstraintPlotter

        constraints = ConstraintPlotter(*constraint_animation_args)
        states = constraints.prepare(states)
        outlines = _outlines(constraints, states.shape[1])

    # Scale once across the run, keeping temporary floating-point arrays
    # bounded by the size of one frame. A zero field stays neutral.
    low, high = float(states.min()), float(states.max())
    if not np.isfinite([low, high]).all():
        raise ValueError("states must contain only finite values.")
    limit = max(abs(low), abs(high)) or 1.0
    frames = np.empty(states.shape, dtype=np.uint8)
    for i, frame in enumerate(states):
        frames[i] = np.rint((frame.astype(float) / limit + 1) * 127.5)

    colors = get_cmap(cmap)(np.linspace(0, 1, 256), bytes=True)
    config = dict(n=states.shape[1], count=len(states), fps=float(fps), time=time,
                  width=int(width), globe_size=int(globe_size), lighting=bool(lighting),
                  limit=limit, colors=colors.ravel().tolist(), outlines=outlines)
    return _SphereViewer(frames.tobytes(), config)
