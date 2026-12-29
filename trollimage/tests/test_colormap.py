"""Test colormap.py."""

import contextlib
import os
from tempfile import NamedTemporaryFile

import numpy as np
import pytest
import xarray

from trollimage import colormap

COLORS_RGB1 = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.2, 0.2, 0.0],
        [0.0, 0.2, 0.2],
        [0.0, 0.2, 0.0],
    ]
)

COLORS_RGBA1 = np.array(
    [
        [0.0, 0.0, 0.0, 1.0],
        [0.2, 0.2, 0.0, 0.5],
        [0.0, 0.2, 0.2, 0.0],
        [0.0, 0.2, 0.0, 1.0],
    ]
)


def _mono_inc_colormap():
    """Create fake monotonically increasing colormap."""
    values = [1, 2, 3, 4]
    cmap = colormap.Colormap(values=values, colors=_four_rgb_colors())
    return cmap


def _mono_dec_colormap():
    values = [4, 3, 2, 1]
    cmap = colormap.Colormap(values=values, colors=_four_rgb_colors())
    return cmap


def _four_rgb_colors():
    return [
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 1.0),
        (1, 1, 1),
        (0, 0, 0),
    ]


class TestColormap:
    """Pytest tests for colormap objects."""

    def test_invert_set_range(self):
        """Test inverted set_range."""
        cm_ = colormap.Colormap(
            (1, (1.0, 1.0, 0.0)),
            (2, (0.0, 1.0, 1.0)),
            (3, (1, 1, 1)),
            (4, (0, 0, 0)),
        )

        cm_.set_range(8, 0)
        assert cm_.values[0] == 8
        assert cm_.values[-1] == 0
        _assert_monotonic_values(cm_, increasing=False)
        np.testing.assert_allclose(cm_.colors[0], (1.0, 1.0, 0.0))
        np.testing.assert_allclose(cm_.colors[-1], (0.0, 0.0, 0.0))

    def test_add(self):
        """Test adding colormaps."""
        cm_ = colormap.Colormap(
            (1, (1.0, 1.0, 0.0)),
            (2, (0.0, 1.0, 1.0)),
            (3, (1, 1, 1)),
            (4, (0, 0, 0)),
        )

        cm1 = colormap.Colormap(
            (1, (1.0, 1.0, 0.0)),
            (2, (0.0, 1.0, 1.0)),
        )
        cm2 = colormap.Colormap(
            (3, (1.0, 1.0, 1.0)),
            (4, (0.0, 0.0, 0.0)),
        )

        cm3 = cm1 + cm2

        np.testing.assert_allclose(cm3.colors, cm_.colors)
        np.testing.assert_allclose(cm3.values, cm_.values)

    @pytest.mark.parametrize("category", [False, True])
    def test_colorbar(self, category):
        """Test colorbar."""
        cm_ = colormap.Colormap(
            (1, (1.0, 1.0, 0.0)),
            (2, (0.0, 1.0, 1.0)),
            (3, (1.0, 0.0, 1.0)),
            (4, (1.0, 1.0, 1.0)),
            (5, (0.0, 0.0, 0.0)),
        )

        channels = colormap.colorbar(1, 9, cm_, category=category)
        channels = np.array(channels)[:, 0, :]
        # number of colors and size of colorbar specifically chosen to have exact
        # colors of the colormap show in the colorbar
        assert np.unique(channels, axis=1).shape[1] == (5 if category else 9)
        for exp_color in cm_.colors:
            # check that the colormaps colors are actually showing up
            assert np.isclose(channels, exp_color[:, None], atol=0.01).all(axis=0).any()

    def test_palettebar(self):
        """Test colorbar."""
        cm_ = colormap.Colormap(
            (1, (1.0, 1.0, 0.0)),
            (2, (0.0, 1.0, 1.0)),
            (3, (1.0, 1.0, 1.0)),
            (4, (0.0, 0.0, 0.0)),
        )

        channel, palette = colormap.palettebar(1, 4, cm_)

        np.testing.assert_allclose(channel.ravel(), np.arange(4))
        np.testing.assert_allclose(palette, cm_.colors)

    def test_to_rio(self):
        """Test conversion to rasterio colormap."""
        cm_ = colormap.Colormap(
            (1, (1.0, 1.0, 0.0)),
            (2, (0.0, 1.0, 1.0)),
            (3, (1.0, 1.0, 1.0)),
            (4, (0.0, 0.0, 0.0)),
        )
        orig_colors = cm_.colors.copy()

        d = cm_.to_rio()
        exp = {
            1: (255, 255, 0),
            2: (0, 255, 255),
            3: (255, 255, 255),
            4: (0, 0, 0),
        }

        assert d == exp
        # assert original colormap information hasn't changed
        np.testing.assert_allclose(orig_colors, cm_.colors)

    def test_bad_color_dims(self):
        """Test passing colors that aren't RGB or RGBA."""
        # Nonsense
        with pytest.raises(ValueError, match=r".*colors.*shape.*"):
            colormap.Colormap(
                colors=np.arange(5 * 5, dtype=np.float64).reshape((5, 5)),
                values=np.linspace(0, 1, 5 * 5),
            )
        # LA
        with pytest.raises(ValueError, match=r".*colors.*shape.*"):
            colormap.Colormap(
                colors=np.arange(5 * 2, dtype=np.float64).reshape((5, 2)),
                values=np.linspace(0, 1, 5 * 2),
            )

    def test_only_colors_only_values(self):
        """Test passing only colors or only values keyword arguments."""
        with pytest.raises(ValueError, match=r"Both 'colors' and 'values'.*"):
            colormap.Colormap(
                colors=np.arange(5 * 3, dtype=np.float64).reshape((5, 3)),
            )
        with pytest.raises(ValueError, match=r"Both 'colors' and 'values'.*"):
            colormap.Colormap(
                values=np.linspace(0, 1, 5 * 3),
            )

    def test_diff_colors_values(self):
        """Test failure when colors and values have different number of elements."""
        with pytest.raises(ValueError, match=r".*same number.*"):
            colormap.Colormap(
                colors=np.arange(5 * 3, dtype=np.float64).reshape((5, 3)),
                values=np.linspace(0, 1, 6),
            )

    def test_nonfloat_colors(self):
        """Pass integer colors to colormap."""
        with pytest.warns(UserWarning, match="should be floating point"):
            colormap.Colormap(
                colors=np.arange(5 * 3, dtype=np.uint8).reshape((5, 3)),
                values=np.linspace(0, 1, 5),
            )

    def test_merge_nonmonotonic(self):
        """Test that merged colormaps must have monotonic values."""
        cmap1 = colormap.Colormap(
            colors=np.arange(5 * 3.0).reshape((5, 3)),
            values=np.linspace(2, 3, 5),
        )
        cmap2 = colormap.Colormap(
            colors=np.arange(5 * 3.0).reshape((5, 3)),
            values=np.linspace(0, 1, 5),
        )
        with pytest.raises(ValueError, match=r".*monotonic.*"):
            cmap1 + cmap2
        # this should succeed
        cmap2 + cmap1

    @pytest.mark.parametrize("colors", [COLORS_RGB1, COLORS_RGBA1])
    def test_to_rgb(self, colors):
        """Test 'to_rgb' method."""
        cmap = colormap.Colormap(
            values=np.linspace(0.2, 0.5, colors.shape[0]),
            colors=colors.copy(),
        )
        rgb_cmap = cmap.to_rgb()
        assert rgb_cmap.colors.shape[-1] == 3
        if colors.shape[-1] == 3:
            assert rgb_cmap is cmap
        else:
            assert rgb_cmap is not cmap

    @pytest.mark.parametrize("colors", [COLORS_RGB1, COLORS_RGBA1])
    def test_to_rgba(self, colors):
        """Test 'to_rgba' method."""
        cmap = colormap.Colormap(
            values=np.linspace(0.2, 0.5, colors.shape[0]),
            colors=colors.copy(),
        )
        rgb_cmap = cmap.to_rgba()
        assert rgb_cmap.colors.shape[-1] == 4
        if colors.shape[-1] == 4:
            assert rgb_cmap is cmap
        else:
            assert rgb_cmap is not cmap

    @pytest.mark.parametrize("colors1", [COLORS_RGB1, COLORS_RGBA1])
    @pytest.mark.parametrize("colors2", [COLORS_RGB1, COLORS_RGBA1])
    def test_merge_rgb_rgba(self, colors1, colors2):
        """Test that two colormaps with RGB or RGBA colors can be merged."""
        cmap1 = colormap.Colormap(
            values=np.linspace(0.2, 0.5, colors1.shape[0]),
            colors=colors1,
        )
        cmap2 = colormap.Colormap(
            values=np.linspace(0.51, 0.8, colors2.shape[0]),
            colors=colors2,
        )
        new_cmap = cmap1 + cmap2
        assert new_cmap.values.shape[0] == colors1.shape[0] + colors2.shape[0]

    def test_merge_equal_values(self):
        """Test that merged colormaps can have equal values at the merge point."""
        cmap1 = colormap.Colormap(
            colors=np.arange(5 * 3.0).reshape((5, 3)),
            values=np.linspace(0, 1, 5),
        )
        cmap2 = colormap.Colormap(
            colors=np.arange(5 * 3.0).reshape((5, 3)),
            values=np.linspace(1, 2, 5),
        )
        assert cmap1.values[-1] == cmap2.values[0]
        # this should succeed
        _ = cmap1 + cmap2

    def test_merge_monotonic_decreasing(self):
        """Test that merged colormaps can be monotonically decreasing."""
        cmap1 = colormap.Colormap(
            colors=np.arange(5 * 3.0).reshape((5, 3)),
            values=np.linspace(2, 1, 5),
        )
        cmap2 = colormap.Colormap(
            colors=np.arange(5 * 3.0).reshape((5, 3)),
            values=np.linspace(1, 0, 5),
        )
        _assert_monotonic_values(cmap1, increasing=False)
        _assert_monotonic_values(cmap2, increasing=False)
        # this should succeed
        _ = cmap1 + cmap2

    @pytest.mark.parametrize("inplace", [False, True])
    def test_reverse(self, inplace):
        """Test colormap reverse."""
        values = np.linspace(0.2, 0.5, 10)
        colors = np.repeat(np.linspace(0.2, 0.8, 10)[:, np.newaxis], 3, 1)
        orig_values = values.copy()
        orig_colors = colors.copy()

        cmap = colormap.Colormap(values=values, colors=colors)
        new_cmap = cmap.reverse(inplace)
        _assert_inplace_worked(cmap, new_cmap, inplace)
        _assert_reversed_colors(cmap, new_cmap, inplace, orig_colors)
        _assert_unchanged_values(cmap, new_cmap, inplace, orig_values)

    @pytest.mark.parametrize(
        "new_range",
        [
            (0.0, 1.0),
            (1.0, 0.0),
            (210.0, 300.0),
            (300.0, 210.0),
        ],
    )
    @pytest.mark.parametrize("inplace", [False, True])
    def test_set_range(self, new_range, inplace):
        """Test 'set_range' method."""
        values = np.linspace(0.2, 0.5, 10)
        colors = np.repeat(np.linspace(0.2, 0.8, 10)[:, np.newaxis], 3, 1)
        orig_values = values.copy()
        orig_colors = colors.copy()

        cmap = colormap.Colormap(values=values, colors=colors)
        new_cmap = cmap.set_range(*new_range, inplace)
        flipped_range = new_range[0] > new_range[1]
        _assert_inplace_worked(cmap, new_cmap, inplace)
        _assert_monotonic_values(cmap, increasing=not inplace or not flipped_range)
        _assert_monotonic_values(new_cmap, increasing=not flipped_range)
        _assert_values_changed(cmap, new_cmap, inplace, orig_values)
        _assert_unchanged_colors(cmap, new_cmap, orig_colors)

    @pytest.mark.parametrize(
        "new_range",
        [
            (0.0, 1.0),
            (1.0, 0.0),
            (0.2, 0.5),
            (0.8, 0.3),
        ],
    )
    @pytest.mark.parametrize("colors_already_with_alpha", [False, True])
    @pytest.mark.parametrize("inplace", [False, True])
    def test_set_alpha_range(self, new_range, inplace, colors_already_with_alpha):
        """Test 'set_alpha_range' method."""
        values = np.linspace(0, 1, 11)
        colors_col_n = 4 if colors_already_with_alpha else 3
        colors = np.repeat(np.linspace(0, 1, 11)[:, np.newaxis], colors_col_n, 1)
        orig_values = values.copy()

        cmap = colormap.Colormap(values=values, colors=colors)
        new_cmap = cmap.set_alpha_range(*new_range, inplace)

        np.testing.assert_equal(new_cmap.colors[0, 3], new_range[0])
        np.testing.assert_equal(new_cmap.colors[-1, 3], new_range[1])

        _assert_inplace_worked(cmap, new_cmap, inplace)
        _assert_unchanged_values(cmap, new_cmap, inplace, orig_values)

    @pytest.mark.parametrize(
        ("input_cmap_func", "expected_result"),
        [
            (_mono_inc_colormap, (0, 1, 2, 3)),
            (_mono_dec_colormap, (3, 2, 1, 0)),
        ],
    )
    def test_palettize_in_range(self, input_cmap_func, expected_result):
        """Test palettize with values inside the set range."""
        data = np.array([1, 2, 3, 4])
        cm = input_cmap_func()
        channels, colors = cm.palettize(data)
        np.testing.assert_allclose(colors, cm.colors)
        assert all(channels == expected_result)

    def test_palettize_mono_inc_out_range(self):
        """Test palettize with a value outside the colormap values."""
        cm = colormap.Colormap(values=[0, 1, 2, 3], colors=_four_rgb_colors())
        data = np.arange(-1, 5)
        channels, colors = cm.palettize(data)
        np.testing.assert_allclose(colors, cm.colors)
        assert all(channels == [0, 0, 1, 2, 3, 3])

    def test_palettize_mono_inc_nan(self):
        """Test palettize with monotonic increasing values with a NaN."""
        cm = colormap.Colormap(values=[0, 1, 2, 3], colors=_four_rgb_colors())
        data = np.arange(-1.0, 5.0)
        data[-1] = np.nan
        channels, colors = cm.palettize(data)
        np.testing.assert_allclose(colors, cm.colors)
        assert all(channels == [0, 0, 1, 2, 3, 3])

    def test_palettize_mono_inc_in_range_dask(self):
        """Test palettize on a dask array."""
        import dask.array as da

        data = da.from_array(np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]]), chunks=2)
        cm = _mono_inc_colormap()
        channels, colors = cm.palettize(data)
        assert isinstance(channels, da.Array)
        np.testing.assert_allclose(colors, cm.colors)
        np.testing.assert_allclose(channels.compute(), [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]])
        assert channels.dtype == int

    def test_palettize_edge_of_dtype_range(self):
        """Test palettize when bins span the entire dtype range."""
        from trollimage.colormap import palettize

        arr = np.linspace(0, 255, 100, dtype=np.uint8).reshape(10, 10)
        colors = np.linspace(0, 255, 768).reshape(256, 3)
        values = np.arange(0, 256, dtype=np.uint8)
        palettize(arr, colors, values)

    @pytest.mark.parametrize(
        ("input_cmap_func", "expected_result"),
        [
            (_mono_inc_colormap, _four_rgb_colors()),
            (_mono_dec_colormap, _four_rgb_colors()[::-1]),
        ],
    )
    def test_colorize_no_interpolation(self, input_cmap_func, expected_result):
        """Test colorize."""
        data = np.array([1, 2, 3, 4])
        cm = input_cmap_func()
        channels = cm.colorize(data)
        output_colors = [channels[:, i] for i in range(data.size)]
        for output_color, expected_color in zip(output_colors, expected_result, strict=True):
            np.testing.assert_allclose(output_color, expected_color, atol=0.001)

    @pytest.mark.parametrize(
        ("input_cmap_func", "expected_result"),
        [
            (
                _mono_inc_colormap,
                np.array(
                    [
                        [0.43301, 1.0, 0.639861],
                        [0.69685, 1.0, 0.999891],
                        [0.466327, 0.466327, 0.466327],
                        [0.0, 0.0, 0.0],
                    ]
                ),
            ),
            (
                _mono_dec_colormap,
                np.array(
                    [
                        [0.466327, 0.466327, 0.466327],
                        [0.69685, 1.0, 0.999891],
                        [0.43301, 1.0, 0.639861],
                        [1.0, 1.0, 0.0],
                    ]
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_colorize_with_interpolation(self, input_cmap_func, expected_result, dtype):
        """Test colorize where data values require interpolation between colors."""
        data = np.array([1.5, 2.5, 3.5, 4], dtype=dtype)
        cm = input_cmap_func()
        cm.colors = cm.colors.astype(dtype)
        channels = cm.colorize(data)
        # the colormap's dtype decides the precision of the computation and result
        assert channels.dtype == dtype
        output_colors = [channels[:, i] for i in range(data.size)]
        # test each resulting value (each one is an RGB color)
        np.testing.assert_allclose(output_colors[0], expected_result[0], atol=0.001)
        np.testing.assert_allclose(output_colors[1], expected_result[1], atol=0.001)
        np.testing.assert_allclose(output_colors[2], expected_result[2], atol=0.001)
        np.testing.assert_allclose(output_colors[3], expected_result[3], atol=0.001)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("kind", ["numpy", "masked", "dask"])
    @pytest.mark.parametrize("alpha", [[0.0, 0.4, 1.0], [1.0, 0.2, 0.7]])
    def test_colorize_rgba_alpha_order(self, dtype, reverse, kind, alpha):
        """Interpolate alpha consistently for increasing and decreasing colormaps."""
        values = np.array([1.0, 2.0, 4.0], dtype=dtype)
        colors = np.array(
            [[0.2, 0.3, 0.4, alpha[0]], [0.4, 0.7, 0.2, alpha[1]], [0.8, 0.4, 0.7, alpha[2]]], dtype=dtype
        )
        data = np.array([0, 1, 1.5, 2, 3, 4, 5, np.nan], dtype=dtype).reshape(2, 4)
        expected = np.interp(data, values, colors[:, 3]).astype(dtype)
        if reverse:
            values, colors = values[::-1], colors[::-1]
        cmap = colormap.Colormap(values=values, colors=colors)
        if kind == "dask":
            import dask.array as da

            data = da.from_array(data, chunks=(1, 2))
        elif kind == "masked":
            data = np.ma.array(data, mask=[[False, True, False, False], [False, False, True, False]])
        result = cmap.colorize(data)
        if kind == "dask":
            result = result.compute(scheduler="synchronous")
        if kind == "masked":
            np.testing.assert_array_equal(result[3].mask, data.mask)
            expected = expected[~data.mask]
            result = result[3].compressed()
        else:
            result = result[3]
        assert result.dtype == dtype
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_colorize_dask_with_interpolation(self, dtype):
        """Test colorize dask arrays."""
        import dask.array as da

        data = da.from_array(
            np.array([[1.5, 2.5, 3.5, 4], [1.5, 2.5, 3.5, 4], [1.5, 2.5, 3.5, 4]], dtype=dtype), chunks=-1
        )

        expected_channels = [
            np.array(
                [
                    [0.43301012, 0.69685015, 0.46632665, 0.0],
                    [0.43301012, 0.69685015, 0.46632665, 0.0],
                    [0.43301012, 0.69685015, 0.46632665, 0.0],
                ]
            ),
            np.array([[1.0, 1.0, 0.46632662, 0.0], [1.0, 1.0, 0.46632662, 0.0], [1.0, 1.0, 0.46632662, 0.0]]),
            np.array(
                [
                    [0.63986057, 0.99989069, 0.46632658, 0.0],
                    [0.63986057, 0.99989069, 0.46632658, 0.0],
                    [0.63986057, 0.99989069, 0.46632658, 0.0],
                ]
            ),
        ]

        cm = _mono_inc_colormap()
        cm.colors = cm.colors.astype(dtype)
        import dask

        with dask.config.set(scheduler="sync"):
            channels = cm.colorize(data)
            assert isinstance(channels, da.Array)
            assert channels.dtype == dtype
            channels_np = channels.compute()
        assert channels_np.dtype == dtype
        np.testing.assert_allclose(channels_np[0], expected_channels[0], atol=0.001)
        np.testing.assert_allclose(channels_np[1], expected_channels[1], atol=0.001)
        np.testing.assert_allclose(channels_np[2], expected_channels[2], atol=0.001)

    @pytest.mark.parametrize("reverse", [False, True])
    def test_colorize_achromatic_control_point_keeps_neighbor_hue(self, reverse):
        """Test that interpolating towards white/gray/black keeps the hue of the chromatic neighbor.

        The hue of an achromatic color is undefined (numerical noise), so the
        segments on either side of it must use the hue of their other end.
        """
        from trollimage.colorspaces import rgb2lch

        cyan = (0.0, 1.0, 1.0)
        white = (1.0, 1.0, 1.0)
        magenta = (1.0, 0.0, 1.0)
        values = [0, 1, 2]
        colors = [cyan, white, magenta]
        if reverse:
            values.reverse()
            colors.reverse()
        cm = colormap.Colormap(values=values, colors=colors)
        channels = cm.colorize(np.array([0.5, 1.0, 1.5]))

        near_cyan, at_white, near_magenta = rgb2lch(channels.T)
        cyan_hue = rgb2lch(np.array([cyan]))[0, 2]
        magenta_hue = rgb2lch(np.array([magenta]))[0, 2]
        # a light cyan (green and blue are saturated, red is not)
        assert channels[1, 0] == pytest.approx(1.0, abs=0.001)
        assert channels[2, 0] == pytest.approx(1.0, abs=0.001)
        assert channels[0, 0] < 0.75
        # a light magenta
        assert channels[0, 2] == pytest.approx(1.0, abs=0.001)
        assert channels[2, 2] == pytest.approx(1.0, abs=0.001)
        assert channels[1, 2] < 0.75
        # white itself: full luminance, no chroma (its hue is meaningless)
        np.testing.assert_allclose(at_white[:2], [100.0, 0.0], atol=0.001)
        assert near_cyan[2] == pytest.approx(cyan_hue, abs=0.05)
        assert near_magenta[2] == pytest.approx(magenta_hue, abs=0.05)

    def test_colorize_all_achromatic(self):
        """Test colorize with a colormap made only of greys."""
        cm = colormap.Colormap((0, (0.0, 0.0, 0.0)), (1, (1.0, 1.0, 1.0)))
        channels = cm.colorize(np.array([0.0, 0.25, 0.5, 1.0]))
        # every output color is a gray
        np.testing.assert_allclose(channels[0], channels[1], atol=1e-6)
        np.testing.assert_allclose(channels[0], channels[2], atol=1e-6)
        np.testing.assert_allclose(channels[0], [0.0, 0.2325, 0.4663, 1.0], atol=0.001)

    @pytest.mark.parametrize(
        ("values", "lch_colors", "exp_values", "exp_hues"),
        [
            # achromatic point between two different hues is duplicated
            ([0, 1, 2], [[50, 40, 1.0], [100, 0, 9.0], [50, 40, -2.0]], [0, 1, 1, 2], [1.0, 1.0, -2.0, -2.0]),
            # achromatic end points take their only neighbor's hue
            ([0, 1, 2], [[0, 0, 9.0], [50, 40, 1.0], [100, 0, 9.0]], [0, 1, 2], [1.0, 1.0, 1.0]),
            # consecutive achromatic points
            (
                [0, 1, 2, 3],
                [[50, 40, 1.0], [100, 0, 9.0], [50, 0, 8.0], [50, 40, -2.0]],
                [0, 1, 1, 2, 2, 3],
                [1.0, 1.0, -2.0, 1.0, -2.0, -2.0],
            ),
            # nothing chromatic at all: hue is zeroed
            ([0, 1], [[0, 0, 9.0], [100, 0, 8.0]], [0, 1], [0.0, 0.0]),
            # nothing achromatic: untouched
            ([0, 1], [[50, 40, 1.0], [50, 40, -2.0]], [0, 1], [1.0, -2.0]),
        ],
    )
    def test_split_achromatic_control_points(self, values, lch_colors, exp_values, exp_hues):
        """Test the control point expansion used to give achromatic colors a hue."""
        values = np.array(values, dtype=np.float64)
        lch_colors = np.array(lch_colors, dtype=np.float64)
        new_values, new_lch = colormap._split_achromatic_control_points(values, lch_colors)
        np.testing.assert_array_equal(new_values, exp_values)
        np.testing.assert_array_equal(new_lch[:, 2], exp_hues)
        # luminance and chroma of the duplicated points are unchanged
        np.testing.assert_array_equal(new_lch[:, :2], lch_colors[np.searchsorted(values, new_values), :2])

    def test_colorize_masked_array_keeps_mask(self):
        """Test that colorizing a masked array masks every channel where the input was masked."""
        cm = _mono_inc_colormap()
        data = np.ma.array([[1.5, 2.5], [3.5, 4.0]], mask=[[True, False], [False, False]])
        channels = cm.colorize(data)
        assert isinstance(channels, np.ma.MaskedArray)
        assert channels.shape == (3, 2, 2)
        np.testing.assert_array_equal(channels.mask, np.broadcast_to(data.mask, (3, 2, 2)))

    @pytest.mark.parametrize("reverse", [False, True])
    def test_colorize_with_large_hue_jumps(self, reverse):
        """Test colorize with a colormap that has large hue transitions."""
        spectral = colormap.Colormap(
            (0.0, (158 / 255.0, 1 / 255.0, 66 / 255.0)),
            (0.1, (213 / 255.0, 62 / 255.0, 79 / 255.0)),
            (0.2, (244 / 255.0, 109 / 255.0, 67 / 255.0)),
            (0.3, (253 / 255.0, 174 / 255.0, 97 / 255.0)),
            (0.4, (254 / 255.0, 224 / 255.0, 139 / 255.0)),
            (0.5, (255 / 255.0, 255 / 255.0, 191 / 255.0)),
            (0.6, (230 / 255.0, 245 / 255.0, 152 / 255.0)),
            (0.7, (171 / 255.0, 221 / 255.0, 164 / 255.0)),
            (0.8, (102 / 255.0, 194 / 255.0, 165 / 255.0)),
            (0.9, (50 / 255.0, 136 / 255.0, 189 / 255.0)),
            (1.0, (94 / 255.0, 79 / 255.0, 162 / 255.0)),
        )
        data = np.linspace(0.75, 0.95, 10)
        expected = np.array(
            [
                [
                    0.53504425,
                    0.47514295,
                    0.41509147,
                    0.28825797,
                    0.12078193,
                    0.0,
                    0.06763011,
                    0.19413283,
                    0.20869236,
                    0.24952029,
                ],
                [
                    0.8154807,
                    0.79158862,
                    0.7670261,
                    0.73066567,
                    0.6855056,
                    0.63483774,
                    0.57879493,
                    0.52270084,
                    0.47846375,
                    0.43116887,
                ],
                [
                    0.64195795,
                    0.6437378,
                    0.64633243,
                    0.67815406,
                    0.71676881,
                    0.74382618,
                    0.75153729,
                    0.73985524,
                    0.73037312,
                    0.71271801,
                ],
            ]
        )

        if reverse:
            spectral = spectral.reverse(inplace=False)
            data = data - 0.7
            expected = expected[..., ::-1]

        channels = spectral.colorize(data)
        np.testing.assert_allclose(channels, expected, atol=0.001)


@contextlib.contextmanager
def closed_named_temp_file(**kwargs):
    """Named temporary file context manager that closes the file after creation.

    This helps with Windows systems which can get upset with opening or
    deleting a file that is already open.

    """
    try:
        with NamedTemporaryFile(delete=False, **kwargs) as tmp_cmap:
            yield tmp_cmap.name
    finally:
        os.remove(tmp_cmap.name)


def _write_cmap_to_file(cmap_filename, cmap_data):
    ext = os.path.splitext(cmap_filename)[1]
    if ext == ".npy":
        np.save(cmap_filename, cmap_data)
    elif ext == ".npz":
        np.savez(cmap_filename, cmap_data)
    else:
        np.savetxt(cmap_filename, cmap_data, delimiter=",")


def _generate_cmap_test_data(color_scale, colormap_mode):
    cmap_data = np.array(
        [
            [1, 0, 0],
            [1, 1, 0],
            [1, 1, 1],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    if len(colormap_mode) != 3:
        _cmap_data = cmap_data
        cmap_data = np.empty((cmap_data.shape[0], len(colormap_mode)), dtype=np.float64)
        if colormap_mode.startswith("V") or colormap_mode.endswith("A"):
            cmap_data[:, 0] = np.array([128, 130, 132, 134]) / 255.0
            cmap_data[:, -3:] = _cmap_data
        if colormap_mode.startswith("V") and colormap_mode.endswith("A"):
            cmap_data[:, 1] = np.array([128, 130, 132, 134]) / 255.0
    if color_scale is None or color_scale == 255:
        cmap_data = (cmap_data * 255).astype(np.uint8)
    return cmap_data


class TestFromFileCreation:
    """Tests for loading Colormaps from files."""

    @pytest.mark.parametrize("csv_filename", [None, "test.cmap"])
    @pytest.mark.parametrize("new_range", [None, (25.0, 75.0)])
    @pytest.mark.parametrize("color_scale", [1.0, 255, 65535])
    def test_csv_roundtrip(self, tmp_path, csv_filename, new_range, color_scale):
        """Test saving and loading a Colormap from a CSV file."""
        orig_cmap = colormap.brbg
        if new_range is not None:
            orig_cmap = orig_cmap.set_range(*new_range, inplace=False)
        if isinstance(csv_filename, str):
            csv_filename = str(tmp_path / csv_filename)
            res = orig_cmap.to_csv(csv_filename, color_scale=color_scale)
            assert res is None
            new_cmap = colormap.Colormap.from_file(csv_filename, color_scale=color_scale)
        else:
            res = orig_cmap.to_csv(None, color_scale=color_scale)
            assert isinstance(res, str)
            new_cmap = colormap.Colormap.from_string(res, color_scale=color_scale)
        np.testing.assert_allclose(orig_cmap.values, new_cmap.values)
        np.testing.assert_allclose(orig_cmap.colors, new_cmap.colors)

    @pytest.mark.parametrize("color_scale", [None, 1.0])
    @pytest.mark.parametrize("colormap_mode", ["RGB", "VRGB", "VRGBA"])
    @pytest.mark.parametrize("filename_suffix", [".npy", ".npz", ".csv"])
    def test_cmap_from_file(self, color_scale, colormap_mode, filename_suffix):
        """Test that colormaps can be loaded from a binary or CSV file."""
        # create the colormap file on disk
        with closed_named_temp_file(suffix=filename_suffix) as cmap_filename:
            cmap_data = _generate_cmap_test_data(color_scale, colormap_mode)
            _write_cmap_to_file(cmap_filename, cmap_data)

            unset_first_value = 128.0 / 255.0 if colormap_mode.startswith("V") else 0.0
            unset_last_value = 134.0 / 255.0 if colormap_mode.startswith("V") else 1.0
            if (color_scale is None or color_scale == 255) and colormap_mode.startswith("V"):
                unset_first_value *= 255
                unset_last_value *= 255

            first_color = [1.0, 0.0, 0.0]
            if colormap_mode == "VRGBA":
                first_color = [128.0 / 255.0] + first_color

            kwargs1 = {}
            if color_scale is not None:
                kwargs1["color_scale"] = color_scale

            cmap = colormap.Colormap.from_file(cmap_filename, **kwargs1)
            assert cmap.colors.shape[0] == 4
            np.testing.assert_equal(cmap.colors[0], first_color)
            assert cmap.values.shape[0] == 4
            assert cmap.values[0] == unset_first_value
            assert cmap.values[-1] == unset_last_value

    def test_cmap_vrgb_as_rgba(self):
        """Test that data created as VRGB still reads as RGBA."""
        with closed_named_temp_file(suffix=".npy") as cmap_filename:
            cmap_data = _generate_cmap_test_data(None, "VRGB")
            np.save(cmap_filename, cmap_data)
            cmap = colormap.Colormap.from_file(cmap_filename, colormap_mode="RGBA")
            assert cmap.colors.shape[0] == 4
            assert cmap.colors.shape[1] == 4  # RGBA
            np.testing.assert_equal(cmap.colors[0], [128 / 255.0, 1.0, 0, 0])
            assert cmap.values.shape[0] == 4
            assert cmap.values[0] == 0
            assert cmap.values[-1] == 1.0

    @pytest.mark.parametrize(
        ("real_mode", "forced_mode"),
        [
            ("VRGBA", "RGBA"),
            ("VRGBA", "VRGB"),
            ("RGBA", "RGB"),
        ],
    )
    @pytest.mark.parametrize("filename_suffix", [".npy", ".csv"])
    def test_cmap_bad_mode(self, real_mode, forced_mode, filename_suffix):
        """Test that reading colormaps with the wrong mode fails."""
        with closed_named_temp_file(suffix=filename_suffix) as cmap_filename:
            cmap_data = _generate_cmap_test_data(None, real_mode)
            _write_cmap_to_file(cmap_filename, cmap_data)
            # Force colormap_mode VRGBA to RGBA and we should see an exception
            with pytest.raises(ValueError, match="Unexpected colormap shape"):
                colormap.Colormap.from_file(cmap_filename, colormap_mode=forced_mode)

    def test_cmap_from_file_bad_shape(self):
        """Test that unknown array shape causes an error."""
        with closed_named_temp_file(suffix=".npy") as cmap_filename:
            np.save(
                cmap_filename,
                np.array(
                    [
                        [0],
                        [64],
                        [128],
                        [255],
                    ]
                ),
            )

            with pytest.raises(ValueError, match="Unexpected colormap shape"):
                colormap.Colormap.from_file(cmap_filename)

    @pytest.mark.parametrize("color_scale", [None, 1.0])
    def test_cmap_from_np(self, tmp_path, color_scale):
        """Test creating a colormap from a numpy file."""
        cmap_data = _generate_cmap_test_data(color_scale, "RGB")
        fnp = tmp_path / "test.npy"
        np.save(fnp, cmap_data)
        cmap = colormap.Colormap.from_np(fnp, color_scale=color_scale or 255)
        np.testing.assert_allclose(cmap.values, [0, 0.33333333, 0.6666667, 1])
        exp_data = cmap_data if color_scale == 1.0 else cmap_data / 255.0
        np.testing.assert_array_equal(cmap.colors, exp_data)

    @pytest.mark.parametrize("color_scale", [None, 1.0])
    def test_cmap_from_csv(self, tmp_path, color_scale):
        """Test creating a colormap from a CSV file."""
        cmap_data = _generate_cmap_test_data(color_scale, "RGB")
        fnp = tmp_path / "test.csv"
        np.savetxt(fnp, cmap_data, delimiter=",")
        cmap = colormap.Colormap.from_csv(fnp, color_scale=color_scale or 255)
        np.testing.assert_allclose(cmap.values, [0, 0.33333333, 0.66666667, 1])
        exp_data = cmap_data if color_scale == 1.0 else cmap_data / 255.0
        np.testing.assert_array_equal(cmap.colors, exp_data)


def test_cmap_from_string():
    """Test creating a colormap from a string."""
    s = "0,0,0,0\n1,1,1,1\n2,2,2,2"
    cmap = colormap.Colormap.from_string(s, color_scale=1)
    np.testing.assert_array_equal(cmap.values, [0, 1, 2])
    np.testing.assert_array_equal(cmap.colors, [[0, 0, 0], [1, 1, 1], [2, 2, 2]])


@pytest.mark.parametrize("color_scale", [None, 255, 1.0])
def test_cmap_from_ndarray(color_scale):
    """Test creating a colormap from a numpy array."""
    cmap_data = _generate_cmap_test_data(color_scale, "RGB")
    cmap = colormap.Colormap.from_ndarray(cmap_data, color_scale=color_scale or 255)
    np.testing.assert_allclose(cmap.values, [0, 0.33333333, 0.66666667, 1])
    exp_data = cmap_data if color_scale == 1.0 else cmap_data / 255.0
    np.testing.assert_array_equal(cmap.colors, exp_data)


def test_cmap_from_name():
    """Test creating a colormap from a string representing a name."""
    cmap = colormap.Colormap.from_name("puor")
    np.testing.assert_array_equal(cmap.values, colormap.puor.values)
    np.testing.assert_array_equal(cmap.colors, colormap.puor.colors)


def test_cmap_from_sequence_of_colors():
    """Test creating a colormap from a sequence of colors."""
    colors = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
    cmap = colormap.Colormap.from_sequence_of_colors(colors, color_scale=2)
    np.testing.assert_allclose(cmap.values, [0, 0.33333333, 0.66666667, 1])
    np.testing.assert_array_equal(cmap.colors * 2, colors)

    vals = [0, 5, 10, 15]
    cmap = colormap.Colormap.from_sequence_of_colors(colors, values=vals, color_scale=2)
    np.testing.assert_allclose(cmap.values, [0, 5, 10, 15])


def test_build_colormap_with_int_data_and_without_meanings():
    """Test colormap building from uint8 array with metadata."""
    palette = np.array([[0, 0, 0], [127, 127, 127], [255, 255, 255]])
    cmap = colormap.Colormap.from_array_with_metadata(palette, np.uint8)
    np.testing.assert_array_equal(cmap.values, [0, 1])

    # test that values are respected even if valid_range is passed
    # see https://github.com/pytroll/satpy/issues/2376
    cmap = colormap.Colormap.from_array_with_metadata(palette, np.uint8, valid_range=[0, 100])

    np.testing.assert_array_equal(cmap.values, [0, 1])


def test_build_colormap_with_float_data():
    """Test colormap building for float data."""
    palette = np.array([[0, 0, 0], [127, 127, 127], [255, 255, 255]])

    with pytest.raises(AttributeError):
        colormap.Colormap.from_array_with_metadata(palette / 100, np.float32)

    cmap = colormap.Colormap.from_array_with_metadata(
        palette, np.float32, valid_range=[0, 100], scale_factor=2, remove_last=True
    )

    np.testing.assert_array_equal(cmap.values, [0, 200])

    cmap = colormap.Colormap.from_array_with_metadata(
        palette, np.float32, valid_range=[0, 100], scale_factor=2, remove_last=False
    )

    np.testing.assert_array_equal(cmap.values, [0, 100, 200])


def test_build_colormap_with_int_data_and_with_meanings():
    """Test colormap building."""
    palette = xarray.DataArray(np.array([[0, 0, 0], [127, 127, 127], [255, 255, 255]]), dims=["value", "band"])
    palette.attrs["palette_meanings"] = [2, 3, 4]
    cmap = colormap.Colormap.from_array_with_metadata(palette, np.uint8)
    np.testing.assert_array_equal(cmap.values, [2, 3, 4])


def _assert_monotonic_values(cmap, increasing=True):
    delta = np.diff(cmap.values)
    np.testing.assert_allclose(delta > 0, increasing)


def _assert_unchanged_values(cmap, new_cmap, inplace, orig_values):
    if inplace:
        assert cmap is new_cmap
        np.testing.assert_allclose(cmap.values, orig_values)
    else:
        assert cmap is not new_cmap
        np.testing.assert_allclose(cmap.values, orig_values)
        np.testing.assert_allclose(new_cmap.values, orig_values)


def _assert_unchanged_colors(cmap, new_cmap, orig_colors):
    np.testing.assert_allclose(cmap.colors, orig_colors)
    np.testing.assert_allclose(new_cmap.colors, orig_colors)


def _assert_reversed_colors(cmap, new_cmap, inplace, orig_colors):
    if inplace:
        assert cmap is new_cmap
        np.testing.assert_allclose(cmap.colors, orig_colors[::-1])
    else:
        assert cmap is not new_cmap
        np.testing.assert_allclose(cmap.colors, orig_colors)
        np.testing.assert_allclose(new_cmap.colors, orig_colors[::-1])


def _assert_values_changed(cmap, new_cmap, inplace, orig_values):
    assert not np.allclose(new_cmap.values, orig_values)
    if not inplace:
        np.testing.assert_allclose(cmap.values, orig_values)
    else:
        assert not np.allclose(cmap.values, orig_values)


def _assert_inplace_worked(cmap, new_cmap, inplace):
    if not inplace:
        assert new_cmap is not cmap
    else:
        assert new_cmap is cmap
