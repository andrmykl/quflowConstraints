"""Interactive globe data, projection, and optional display paths."""
import base64
import sys

import numpy as np
import pytest

import quflow as qf


def test_movie_has_one_color_scale_and_preserves_input():
    states = np.array([[[-2, 0, 1], [1, 1, 1]], [[-4, 0, 1], [4, 4, 4]]])
    original = states.copy()
    viewer = qf.sphere_viewer(states, time=[0, 0.25], fps=12.5)
    frames = np.frombuffer(viewer._frames, dtype=np.uint8).reshape(states.shape)
    np.testing.assert_array_equal(states, original)
    np.testing.assert_array_equal(frames[:, 0], [[64, 128, 159], [0, 128, 159]])
    assert viewer._config["limit"] == 4
    assert viewer._config["time"] == [0, 0.25]
    assert viewer._config["fps"] == 12.5
    assert viewer._config["outlines"] == []
    assert viewer._config["width"] == 1120
    assert viewer._config["globe_size"] == 800
    assert viewer._config["lighting"] is True


def test_custom_display_in_html(tmp_path):
    viewer = qf.sphere_viewer(np.zeros((1, 4, 7)), width=np.int64(1400),
                              globe_size=1000, lighting=False)
    path = tmp_path / "large.html"
    viewer.save_html(path)
    html = path.read_text(encoding="utf-8")
    assert '"width":1400' in html and '"globe_size":1000' in html
    assert '"lighting":false' in html


def test_invalid_lighting():
    with pytest.raises(ValueError, match="lighting"):
        qf.sphere_viewer(np.zeros((1, 4, 7)), lighting="off")


@pytest.mark.parametrize("name", ["width", "globe_size"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, "100%"])
def test_invalid_dimensions(name, value):
    with pytest.raises(ValueError, match=name):
        qf.sphere_viewer(np.zeros((1, 4, 7)), **{name: value})


def test_zero_field_offline_export_without_widget(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "anywidget", None)
    viewer = qf.sphere_viewer(np.zeros((1, 4, 7)))
    assert viewer._frames == bytes([128]) * 28
    assert "save_html" in viewer._repr_mimebundle_()["text/plain"]
    path = tmp_path / "globe.html"
    viewer.save_html(path)
    html = path.read_text(encoding="utf-8")
    assert base64.b64encode(viewer._frames).decode("ascii") in html
    assert "webgl2" in html and "<script src=" not in html
    assert "https://" not in html and "http://" not in html


def test_display_sends_binary_data_once():
    pytest.importorskip("anywidget")
    viewer = qf.sphere_viewer(np.ones((2, 4, 7)))
    mime = "application/vnd.jupyter.widget-view+json"
    bundle, _ = viewer._repr_mimebundle_()
    repeated, _ = viewer._repr_mimebundle_()
    assert bundle[mime] == repeated[mime]
    assert viewer._widget.frames == viewer._frames
    assert viewer._widget.config == viewer._config
    viewer._widget.close()


def test_hammer_orientation_and_wrapped_level_sets():
    theta, phi = qf.sphgrid(256)
    # A circle above the displayed equator and another to the right of centre.
    up = -np.cos(theta)
    right = np.sin(theta) * np.sin(phi - np.pi)
    viewer = qf.sphere_viewer(np.zeros((2, 256, 511)),
                              constraint_animation_args=([up, right], [0.4, 0.6]))
    horizontal, vertical = map(np.asarray, viewer._config["outlines"])
    np.testing.assert_allclose(horizontal[:, 1], 0.4, atol=3e-5)
    np.testing.assert_allclose(vertical[:, 0], 0.6, atol=3e-5)
    # The first circle closes at the back of the globe, across the seam.
    np.testing.assert_allclose(horizontal[0], horizontal[-1], atol=1e-7)
    assert horizontal[0, 2] < 0
    for points in [horizontal, vertical]:
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1, atol=1e-7)


@pytest.mark.parametrize("shape", [(0, 2, 3), (2, 2), (1, 2, 2), (2, 3, 4, 7)])
def test_bad_grid_shapes(shape):
    with pytest.raises(ValueError, match="states"):
        qf.sphere_viewer(np.zeros(shape))


@pytest.mark.parametrize("kwargs", [
    {"time": [1]}, {"time": [0, np.nan]}, {"fps": 0}, {"fps": np.inf}, {"fps": "25"}
])
def test_invalid_playback(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        qf.sphere_viewer(np.zeros((2, 4, 7)), **kwargs)


def test_invalid_values():
    with pytest.raises(ValueError, match="finite"):
        qf.sphere_viewer(np.full((1, 4, 7), np.nan))
    with pytest.raises(ValueError, match="real"):
        qf.sphere_viewer(np.ones((1, 4, 7), dtype=complex))
