"""A simple colormap module."""

import contextlib
import copy
import os
import pathlib
import sys
import warnings
from io import StringIO
from numbers import Number

import numpy as np

from trollimage.colorspaces import lch2rgb, rgb2lch


@contextlib.contextmanager
def _file_or_stringio(filename_or_none):
    if filename_or_none is None:
        yield StringIO()
    else:
        with open(filename_or_none, "w") as file_obj:
            yield file_obj


def colorize(arr, colors, values):
    """Colorize a monochromatic array *arr*, based *colors* given for *values*.

    Args:
        arr (numpy.ndarray or numpy.ma.MaskedArray or dask.array.Array):
            Data to be mapped to the colors in the colors array using values
            as control points. Data can be any shape, but must represent a
            single (luminance) band of data (not RGB or any other colorspace).
        colors (numpy.ndarray):
            Colors to map the data to. Colors can be RGB or RGBA in the
            0 to 1 range. The array should be in the shape (N, 3 or 4) where
            N is the size of the colormap (the number of colors) and the last
            dimension is the band dimension where each element represents
            Red (R), Green (G), Blue (B), and optionally Alpha (A).
        values (numpy.ndarray):
            Control points mapping input data values to the colors to be
            mapped to. Should be one dimension and the same number of elements
            as the ``colors`` array has colors (N).

    Returns: Resulting RGB/A array with the shape (3 or 4, ...) where the
        first dimension is 3 if the colors array was RGB and 4 if the colors
        array was RGBA. The remaining shape of the result matches the provided
        ``data`` input shape. Like ``colors`` the color values will be between
        0 and 1.

    """
    if can_be_block_mapped(arr):
        return _colorize_dask(arr, colors, values)
    else:
        return _colorize(arr, colors, values)


def can_be_block_mapped(data):
    """Check if the array can be processed in chunks."""
    return hasattr(data, "map_blocks")


def _colorize_dask(dask_array, colors, values):
    """Colorize a dask array.

    The channels are stacked on the first dimension.
    """
    colors = np.asarray(colors)
    chunks = [colors.shape[1]] + list(dask_array.chunks)
    return dask_array.map_blocks(_colorize, colors, values, dtype=_colorize_dtype(colors), new_axis=0, chunks=chunks)


def _colorize_dtype(colors):
    """Get the dtype colorize computes in and produces for the given colormap colors.

    Float32 and float64 colors are used in their own precision, anything else
    is converted to float64. :meth:`XRImage.colorize <trollimage.xrimage.XRImage.colorize>` casts the colormap to the
    image's dtype beforehand, so float32 images stay float32 end to end.
    """
    if colors.dtype in (np.float32, np.float64):
        return colors.dtype
    return np.dtype(np.float64)


def _colorize(arr, colors, values):
    """Colorize the array.

    The output is allocated channel-first (``(3 or 4, ...)``) up front and the
    Cython kernel writes the RGB planes straight into it, so no strided
    gathers or final ``np.stack`` are needed.
    """
    colors = np.asarray(colors)
    out = np.empty((colors.shape[1],) + arr.shape, dtype=_colorize_dtype(colors))
    _interpolate_rgb_colors(arr, colors, values, out[:3])
    _interpolate_alpha(arr, colors, values, out[3:])
    return _mask_array(out, arr)


def _interpolate_rgb_colors(arr, colors, values, out):
    """Interpolate colors in LCh space and write the RGB planes into ``out``."""
    interp_xp_coords = np.asarray(values, dtype=out.dtype)
    interp_y_coords = rgb2lch(colors.astype(out.dtype))
    interp_xp_coords, interp_y_coords = _split_achromatic_control_points(interp_xp_coords, interp_y_coords)
    if interp_xp_coords[0] > interp_xp_coords[-1]:
        # monotonically decreasing
        interp_xp_coords = interp_xp_coords[::-1]
        interp_y_coords = interp_y_coords[::-1]
    # Make sure hue (radians) are consistently increasing or decreasing.
    # The interpolated hue is only ever fed to cos/sin in lch2rgb, so it does not need to
    # be wrapped back into [-pi, pi).
    interp_y_coords[..., 2] = np.unwrap(interp_y_coords[..., 2])
    interp_lch = np.empty(out.shape, dtype=out.dtype)
    for channel_idx in range(3):
        interp_lch[channel_idx] = np.interp(arr, interp_xp_coords, interp_y_coords[..., channel_idx])
    lch2rgb(np.moveaxis(interp_lch, 0, -1), out=np.moveaxis(out, 0, -1))


def _split_achromatic_control_points(values, lch_colors, chroma_threshold=1e-2):
    """Give achromatic control colors the hue of their chromatic neighbors.

    The hue of a color with (near) zero chroma - white, gray, black - is
    undefined; ``atan2`` of the rounding noise left in ``a*``/``b*`` returns
    an arbitrary angle that changes with the floating point precision used.
    Interpolating towards that arbitrary hue makes the colors between a
    saturated control point and an achromatic one depend on numerical noise.

    Instead, each segment next to an achromatic control point keeps the hue
    of its chromatic end (the same choice d3's ``interpolateHcl`` makes). An
    achromatic control point with different chromatic neighbors on each side
    is duplicated so that both segments get their own hue. The duplicate
    ``xp`` values are harmless for ``np.interp``: chroma is ~0 at that point
    so the hue there does not affect the color.

    Args:
        values: 1D array of control point values.
        lch_colors: ``(N, 3)`` array of the control colors in LCh space. May
            be modified in place.
        chroma_threshold: Chroma below which a color is considered achromatic.

    Returns:
        Tuple of ``(values, lch_colors)``, possibly expanded with duplicated
        control points.

    """
    hue = lch_colors[:, 2]
    chromatic = lch_colors[:, 1] > chroma_threshold
    if chromatic.all():
        return values, lch_colors
    if not chromatic.any():
        hue[:] = 0.0
        return values, lch_colors

    indexes = np.arange(values.shape[0])
    chromatic_indexes = indexes[chromatic]
    chromatic_hues = hue[chromatic]
    # index of the nearest chromatic point on each side of every point
    left = np.searchsorted(chromatic_indexes, indexes, side="right") - 1
    right = np.searchsorted(chromatic_indexes, indexes, side="left")
    left = np.clip(left, 0, chromatic_indexes.size - 1)
    right = np.clip(right, 0, chromatic_indexes.size - 1)
    left_hue = np.where(chromatic, hue, chromatic_hues[left])
    right_hue = np.where(chromatic, hue, chromatic_hues[right])

    repeats = np.where(left_hue != right_hue, 2, 1)
    values = np.repeat(values, repeats)
    lch_colors = np.repeat(lch_colors, repeats, axis=0)
    # the first copy of a duplicated point ends the left segment, the second starts the right one
    lch_colors[:, 2] = np.repeat(left_hue, repeats)
    lch_colors[np.cumsum(repeats) - 1, 2] = right_hue
    return values, lch_colors


def _interpolate_alpha(arr, colors, values, out):
    """Interpolate any alpha channels of ``colors`` into the planes of ``out``."""
    values = np.asarray(values)
    if values[0] > values[-1]:
        values = values[::-1]
        colors = colors[::-1]
    for channel_idx in range(out.shape[0]):
        out[channel_idx] = np.interp(arr, values, colors[:, channel_idx + 3])


def _mask_array(new_array, arr):
    """Mask new_array with the mask from array.

    The mask is broadcast to ``new_array``, which may have extra leading
    dimensions (the channels of a colorized array).
    """
    if not isinstance(arr, np.ma.MaskedArray):
        return new_array
    mask = arr.mask
    if mask is not np.ma.nomask and mask.shape != new_array.shape:
        mask = np.broadcast_to(mask, new_array.shape)
    return np.ma.array(new_array, mask=mask)


def palettize(arr, colors, values):
    """Apply *colors* to *data* from start *values*.

    Args:
        arr (numpy.ndarray or numpy.ma.MaskedArray or dask.array.Array):
            data to be palettized.
        colors (numpy.ndarray):
            the colors to use (R, G, B)
        values (numpy.ndarray):
            the values corresponding to the colors in the array
    """
    if can_be_block_mapped(arr):
        return _palettize_dask(arr, colors, values), tuple(colors)
    else:
        return _palettize(arr, values), tuple(colors)


def _palettize_dask(darr, colors, values):
    """Apply a palette to a dask array."""
    return darr.map_blocks(_palettize, values, dtype=int)


def _palettize(arr, values):
    """Apply palette to array."""
    new_arr = _digitize_array(arr, values)
    reshaped_array = new_arr.reshape(arr.shape)
    return _mask_array(reshaped_array, arr)


def _digitize_array(arr, values):
    if values[0] <= values[-1]:
        # monotonic increasing values
        outside_range_bin = max(np.nanmax(arr), values.max()) + np.int64(1)
        right = False
    else:
        # monotonic decreasing values
        outside_range_bin = min(np.nanmin(arr), values.min()) - np.int64(1)
        right = True
    bins = np.concatenate((values, [outside_range_bin]))

    new_arr = np.digitize(arr.ravel(), bins, right=right)
    new_arr -= 1
    new_arr = new_arr.clip(min=0, max=len(values) - 1)
    return new_arr


class Colormap:
    """The colormap object.

    Args:
        *args: Series of (value, color) tuples. These positional arguments
            are only used if the ``values`` and ``colors`` keyword arguments
            aren't provided.
        values: One dimensional array-like of control points where
            each corresponding color is applied. Must be the same number of
            elements as colors and must be monotonic.
        colors: Two dimensional array-like of RGB or RGBA colors where each
            color is applied to a specific control point. Must be the same
            number of colors as control points (values). Colors should be
            floating point numbers between 0 and 1.

    Initialize with tuples of (value, (colors)), like this::

      Colormap((-75.0, (1.0, 1.0, 0.0)),
               (-40.0001, (0.0, 1.0, 1.0)),
               (-40.0, (1, 1, 1)),
               (30.0, (0, 0, 0)))

    You can also concatenate colormaps together, try::

      cm = cm1 + cm2

    """

    def __init__(self, *tuples, **kwargs):
        """Set up the instance."""
        if "colors" in kwargs and "values" in kwargs:
            values = kwargs["values"]
            colors = kwargs["colors"]
        elif "colors" in kwargs or "values" in kwargs:
            raise ValueError("Both 'colors' and 'values' must be provided.")
        else:
            values = [a for (a, b) in tuples]
            colors = [b for (a, b) in tuples]
        self.values = np.array(values)
        self.colors = self._validate_colors(colors)
        if self.values.shape[0] != self.colors.shape[0]:
            raise ValueError(
                "'values' and 'colors' should have the same "
                "number of elements. Got "
                f"{self.values.shape[0]} and {self.colors.shape[0]}."
            )

    def _validate_colors(self, colors):
        colors = np.asarray(colors)
        if colors.ndim != 2 or colors.shape[-1] not in (3, 4):
            raise ValueError(f"Colormap 'colors' must be RGB or RGBA. Got unexpected shape: {colors.shape}")
        if not np.issubdtype(colors.dtype, np.floating):
            warnings.warn("Colormap 'colors' should be floating point numbers between 0 and 1.", stacklevel=3)
            colors = colors.astype(np.float64)
        return colors

    def colorize(self, data):
        """Colorize a monochromatic array *data*, based on the current colormap."""
        return colorize(data, self.colors, self.values)

    def palettize(self, data):
        """Palettize a monochromatic array *data* based on the current colormap."""
        return palettize(data, self.colors, self.values)

    def to_rgb(self):
        """Return colormap with RGB colors.

        If already RGB then the same instance is returned.
        If an Alpha channel exists in the colormap, it is dropped.

        """
        if self.colors.shape[-1] == 3:
            return self

        values = self.values.copy()
        colors = self.colors.copy()
        return Colormap(values=values, colors=colors[:, :3])

    def to_rgba(self):
        """Return colormap with RGBA colors.

        If already RGBA then the same instance is returned.
        If not already RGBA, a completely opaque (1.0) color

        """
        if self.colors.shape[-1] == 4:
            return self

        values = self.values.copy()
        colors = np.empty((self.colors.shape[0], 4), dtype=self.colors.dtype)
        colors[:, :3] = self.colors
        colors[:, 3] = 1.0
        return Colormap(values=values, colors=colors)

    def __add__(self, other):
        """Append colormap together."""
        old, other = self._normalize_color_arrays(self, other)
        values = np.concatenate((old.values, other.values))
        if not self._monotonic_one_direction(values):
            raise ValueError(
                "Merged colormap 'values' are not monotonically increasing, monotonically decreasing, or equal."
            )
        colors = np.concatenate((old.colors, other.colors))
        return Colormap(
            values=values,
            colors=colors,
        )

    @staticmethod
    def _monotonic_one_direction(values):
        delta = np.diff(values)
        all_increasing = (delta >= 0).all()
        all_decreasing = (delta <= 0).all()
        return all_increasing or all_decreasing

    @staticmethod
    def _normalize_color_arrays(cmap1, cmap2):
        num_bands1 = cmap1.colors.shape[-1]
        num_bands2 = cmap2.colors.shape[-1]
        if num_bands1 == num_bands2:
            return cmap1, cmap2
        return cmap1.to_rgba(), cmap2.to_rgba()

    def reverse(self, inplace=True):
        """Reverse the current colormap in place.

        Args:
            inplace (bool): If True (default), modify the colors of this
                Colormap inplace. If False, return a new instance.

        """
        colors = np.flipud(self.colors)
        if not inplace:
            return Colormap(values=self.values.copy(), colors=colors)
        self.colors = colors
        return self

    def set_range(self, min_val, max_val, inplace=True):
        """Set the range of the colormap to [*min_val*, *max_val*].

        The Colormap's values will match the range specified even if "min_val"
        is greater than "max_val". To flip the order of the colors, use
        :meth:`reverse`.

        Args:
            min_val (float): New minimum value for the control points in
                this colormap.
            max_val (float): New maximum value for the control points in
                this colormap.
            inplace (bool): If True (default), modify the values inplace.
                If False, return a new Colormap instance.

        """
        cmap = self
        values = ((cmap.values * 1.0 - cmap.values[0]) / (cmap.values[-1] - cmap.values[0])) * (
            max_val - min_val
        ) + min_val
        if not inplace:
            return Colormap(values=values, colors=cmap.colors.copy())

        cmap.values = values
        return cmap

    def set_alpha_range(self, min_alpha, max_alpha, inplace=True):
        """Set the colormap alpha channel between two values in linear steps.

        If the input colormap does not have an alpha channel,
        it will be added to it. If an alpha channel is already existing,
        the values will be overwritten.

        The min and max values shall be between 0 (completely transparent)
        and 1 (completely opaque).

        Args:
            min_alpha (float): Start value of the alpha channel [0-1]
            max_alpha (float): End value of the alpha channel [0-1]
            inplace (bool): If True (default), modify the values inplace.
                If False, return a new Colormap instance.

        """
        cmap = self if inplace else Colormap(values=self.values.copy(), colors=self.colors.copy())

        alpha = np.linspace(min_alpha, max_alpha, self.colors.shape[0])

        if cmap.colors.shape[1] == 4:
            cmap.colors[:, 3] = alpha
        else:
            cmap.colors = np.column_stack((cmap.colors, alpha))

        return cmap

    def to_rio(self):
        """Convert the colormap to a rasterio colormap.

        Note that rasterio requires color tables to have round integer value
        control points. This method assumes that the range of this Colormap
        is already in the desired output range and to avoid issues with
        rasterio will round the values and convert them to unsigned integers.
        """
        colors = ((self.colors * 1.0 - self.colors.min()) / (self.colors.max() - self.colors.min())) * 255
        # rasterio doesn't allow non-integer colormap values
        values = np.round(self.values).astype(np.uint)
        return dict(zip(values, tuple(map(tuple, colors)), strict=True))

    def to_csv(
        self,
        filename: str | None = None,
        color_scale: Number = 255,
    ) -> str | None:
        """Save Colormap to a comma-separated text file or string.

        The CSV data will have 4 to 5 columns for each row where each
        each row will contain the value (V), red (R), green (B), blue (B),
        and if configured alpha (A).

        The values will remain in whatever range is currently set on the
        colormap. The colors of the colormap (assumed to be between 0 and 1)
        will be multiplied by 255 to produce a traditional unsigned 8-bit
        integer value.

        Args:
            filename: The filename of the CSV file to save to.
                If not provided or None a string is returned with the contents.
            color_scale: Scale colors by this factor before converting to a
                CSV. Colors are stored in the Colormap in a 0 to 1 range.
                Defaults to 255. If not equal to 1 values are converted to
                integers too.

        """
        with _file_or_stringio(filename) as csv_file:
            for value, color in zip(self.values, self.colors, strict=True):
                scaled_color = [x * color_scale for x in color]
                if color_scale != 1.0:
                    scaled_color = [int(x) for x in scaled_color]
                csv_file.write(",".join([f"{value:0.6f}"] + [str(x) for x in scaled_color]) + "\n")
        if isinstance(csv_file, StringIO):
            return csv_file.getvalue()

    @classmethod
    def from_file(
        cls,
        filename: str,
        colormap_mode: str | None = None,
        color_scale: Number = 255,
    ):
        """Create Colormap from a comma-separated or binary file of colormap data.

        Args:
            filename: Filename of a binary or CSV file
            colormap_mode: Force the scheme of the colormap data (ex. RGBA).
                See information below on other possible values and how they
                are interpreted. By default this is determined based on the
                number of columns in the data.
            color_scale: The maximum possible color value in the colormap data
                provided. For example, if the colors in the provided data were
                8-bit unsigned integers this should be 255 (the default). This
                value will be used to normalize the colors from 0 to 1.

        Colormaps can be loaded from ``.npy``, ``.npz``, or comma-separated text
        files. Numpy (npy/npz) files should be 2D arrays with rows for each color.
        Comma-separated files should have a row for each color with each column
        representing a single value/channel. A filename
        ending with ``.npy`` or ``.npz`` is read as a numpy file with
        :func:`numpy.load`. All other extensions are
        read as a comma-separated file. For ``.npz`` files the data must be stored
        as a positional list where the first element represents the colormap to
        use. See :func:`numpy.savez` for more information.

        The colormap is interpreted as 1 of 4 different "colormap modes":
        ``RGB``, ``RGBA``, ``VRGB``, or ``VRGBA``. The
        colormap mode can be forced with the ``colormap_mode`` keyword
        argument. If it is not provided then a default will be chosen
        based on the number of columns in the array (3: RGB, 4: VRGB, 5: VRGBA).

        The "V" in the possible colormap modes represents the control value of
        where that color should be applied. If "V" is not provided in the colormap
        data it defaults to the row index in the colormap array (0, 1, 2, ...)
        divided by the total number of colors to produce a number between 0 and 1.
        See the "Set Range" section below for more information.
        The remaining elements in the colormap array represent the Red (R),
        Green (G), and Blue (B) color to be mapped to.

        See the "Color Scale" section below for more information on the value
        range of provided numbers.

        To read from a string containing CSV, use :meth:`~Colormap.from_csv`.

        To get a named colormap, use :meth:`~Colormap.from_name` or load the
        colormap directly as a module attribute.

        To get a colormap from an ndarray, use :meth:`~Colormap.from_ndarray`.

        **Color Scale**

        By default colors are expected to be in a 0-255 range. This
        can be overridden by specifying ``color_scale`` keyword argument.
        A common alternative to 255 is ``1`` to specify floating
        point numbers between 0 and 1. The resulting Colormap uses the normalized
        color values (0-1).
        """
        if _is_actually_a_csv_string(filename):
            warnings.warn(
                "Passing a data string to Colormap.from_file is deprecated. Please use Colormap.from_string.",
                category=DeprecationWarning,
                stacklevel=2,
            )
            return cls.from_string(filename, colormap_mode, color_scale)
        values, colors = _get_values_colors_from_file(filename, colormap_mode, color_scale)
        return cls(values=values, colors=colors)

    @classmethod
    def from_string(cls, string, *args, **kwargs):
        """Create colormap from string.

        Create a colormap from a string that contains comma seperated values
        (CSV).

        To read from an external file that contains CSV, use :meth:`from_csv`.

        Args:
            string (str): String containing CSV.  Must have no less than three
                and no more than five columns and describe entirely numeric
                data.
            *args: Additional positional arguments passed on to
                :meth:`from_ndarray`, documented below.
            **kwargs: Additional keyword arguments passed on to
                :meth:`from_ndarray`, documented below.
            colormap_mode (str or None): Optional. Can be None, "RGB", "RGBA", "VRGB", or
                "VRGBA".  If None (default), this is inferred from the dimensions of
                the data contained in the CSV.  Modes starting with V have in
                the first column the values to which the color relates.
            color_scale (int or float): The value that represents white in the
                numbers describing the colors. Defaults to 255, could also be 1
                or something else.
        """
        openfile = StringIO(string)
        cmap_data = _read_colormap_data_from_file(openfile)
        return cls.from_ndarray(cmap_data, *args, **kwargs)

    @classmethod
    def from_np(cls, path, *args, **kwargs):
        """Create Colormap from a numpy-file.

        Create a colormap from a numpy data file ``.npy`` or ``.npz``.

        The data should contain at least three and at most five columns.

        Args:
            path (str or pathlib.Path): Path to file containing numpy data.
            *args: Additional positional arguments passed on to
                :meth:`from_ndarray`, documented below.
            **kwargs: Additional keyword arguments passed on to
                :meth:`from_ndarray`, documented below.
            colormap_mode (str or None): Optional. Can be None, "RGB", "RGBA", "VRGB", or
                "VRGBA".  If None (default), this is inferred from the dimensions of
                the data contained in the CSV.  Modes starting with V have in
                the first column the values to which the color relates.
            color_scale (int or float): The value that represents white in the
                numbers describing the colors. Defaults to 255, could also be 1
                or something else.
        """
        cmap_data = _read_colormap_data_from_np(path)
        return cls.from_ndarray(cmap_data, *args, **kwargs)

    @classmethod
    def from_csv(cls, path, colormap_mode=None, color_scale=255):
        """Create Colormap from CSV file.

        Create a Colormap from a file that contains comma seperated values
        (CSV).

        To read from a string that contains CSV, use :meth:`from_string`.

        Args:
            path (str or pathlib.Path): Path to file containing CSV.
                The CSV must have at least three and at most five columns and
                describe entirely numeric data.
            colormap_mode (str or None): Optional. Can be None, "RGB", "RGBA", "VRGB", or
                "VRGBA".  If None (default), this is inferred from the dimensions of
                the data contained in the CSV.  Modes starting with V have in
                the first column the values to which the color relates.
            color_scale (int or float): The value that represents white in the
                numbers describing the colors. Defaults to 255, could also be 1
                or something else.
        """
        cmap_data = np.loadtxt(path, delimiter=",")
        return cls.from_ndarray(cmap_data, colormap_mode, color_scale)

    @classmethod
    def from_ndarray(cls, cmap_data, colormap_mode=None, color_scale=255):
        """Create Colormap from ndarray.

        Create a colormap from a numpy data array.

        The data should contain at least three and at most five columns.

        For historical reasons, this method exists alongside
        :meth:`from_sequence_of_colors` and :meth:`from_array_with_metadata` despite similar
        functionality.

        Args:
            cmap_data (numpy.ndarray): Array describing the colours.
                Must have at least three and at most five columns and
                have a numeric dtype.
            colormap_mode (str or None): Optional. Can be None, "RGB", "RGBA", "VRGB", or
                "VRGBA".  If None (default), this is inferred from the dimensions of
                the data contained in the CSV.  Modes starting with V have in
                the first column the values to which the color relates.
            color_scale (int or float): The value that represents white in the
                numbers describing the colors. Defaults to 255, could also be 1
                or something else.
        """
        values, colors = _get_values_colors_from_ndarray(cmap_data, colormap_mode, color_scale)
        return cls(values=values, colors=colors)

    @classmethod
    def from_name(cls, name):
        """Return named colormap.

        Return a colormap by name.  Supported colormaps are the ones defined in
        the module namespace.

        Args:
            name (str): Name of colormap.
        """
        cmap = getattr(sys.modules[__name__], name)
        return copy.copy(cmap)

    @classmethod
    def from_sequence_of_colors(cls, colors, values=None, color_scale=255):
        """Create Colormap from sequence of colors.

        Create a colormap from a sequence of colors, such as a list of colors.
        If values is not given, assume values between 0 and 1, linearly spaced
        according to the total number of colors.

        For historical reasons, this method exists alongside
        :meth:`from_ndarray` and :meth:`from_array_with_metadata` despite similar
        functionality.

        Args:
            colors (Sequence): List of colors, where each element must itself
                be a sequence of 3 or 4 numbers (RGB or RGBA).
            values (numpy.ndarray or None): Values associated with the colors.  If
                not given, assume linear between 0 and 1.
            color_scale (int or float): The value that represents white in the
                numbers describing the colors. Defaults to 255, could also be 1
                or something else.
        """
        # this method was moved from satpy. where it was in
        # satpy.enhancements.create_colormap
        # then it was refactored/rewritten
        color_array = np.array(colors)
        values = np.linspace(0, 1, len(colors)) if values is None else np.asarray(values)
        color_array = np.concatenate((values[:, np.newaxis], color_array), axis=1)
        return cls.from_ndarray(color_array, "VRGB" if color_array.shape[1] == 4 else "VRGBA", color_scale=color_scale)

    @classmethod
    def from_array_with_metadata(
        cls, palette, dtype, color_scale=255, valid_range=None, scale_factor=1, add_offset=0, remove_last=True
    ):
        """Create Colormap from an array with metadata.

        Create a colormap from an array with associated metadata, either in
        attributes or passed on to the function.

        For historical reasons, this method exists alongside
        :meth:`from_ndarray` and :meth:`from_sequence_of_colors` despite similar
        functionality.

        If ``palette`` is an xarray dataarray with the attribute
        ``palette_meanings``, those meanings are interpreted as values
        associated with the colormap.

        If no values can be interpreted from the metadata, values will be
        linearly interpolated between 0 and 255 (if ``dtype`` is ``np.uint8``)
        or according to ``valid_range``.

        Args:
            palette (numpy.ndarray or xarray.DataArray):
                Array describing colors, possibly with metadata.  If it has a
                ``palette_meanings`` attribute, this will be used for color
                interpretation.
            dtype:
                dtype for the colormap
            color_scale (int or float): The value that represents white in the
                numbers describing the colors. Defaults to 255, could also be 1
                or something else.
            valid_range:
                valid range for colors, if colormap is not of dtype uint8
            scale_factor:
                scale factor to apply to the colormap
            add_offset:
                add offset to apply to the colormap
            remove_last:
                Remove the last value if the array has no metadata associated.
                Defaults to true for historical reasons.

        """
        # this method was moved from satpy, where it was in
        # satpy.composites.ColormapCompositor.build_colormap
        #
        # then it was refactored/rewritten for trollimage
        squeezed_palette = np.asanyarray(palette).squeeze()
        set_range = True
        if hasattr(palette, "attrs") and "palette_meanings" in palette.attrs:
            set_range = False
            values = np.asarray(palette.attrs["palette_meanings"])
        else:
            # remove the last value because monkeys don't like water sprays
            # on a more serious note, I don't know why we are removing the last
            # value here, but this behaviour was copied from ancient satpy code
            values = np.arange(squeezed_palette.shape[0] - remove_last)
            if remove_last:
                squeezed_palette = squeezed_palette[:-remove_last, :]

        color_array = np.concatenate((values[:, np.newaxis], squeezed_palette), axis=1)
        colormap = cls.from_ndarray(
            color_array, "VRGB" if color_array.shape[1] == 4 else "VRGBA", color_scale=color_scale
        )
        if dtype == np.dtype("uint8"):
            return colormap

        if valid_range is not None:
            if set_range:
                colormap.set_range(*(np.array(valid_range) * scale_factor + add_offset))
            return colormap

        raise AttributeError(
            "Data need to have either a valid_range or be of type uint8"
            " in order to be displayable with an attached color-palette!"
        )


def _is_actually_a_csv_string(string):
    """Try to guess whether this string contains CSV."""
    return string.count("\n") > 0 and string.count(",") > 0


def _get_values_colors_from_file(filename, colormap_mode, color_scale):
    data = _read_colormap_data_from_file(filename)
    return _get_values_colors_from_ndarray(data, colormap_mode, color_scale)


def _get_values_colors_from_ndarray(data, colormap_mode, color_scale):
    cols = data.shape[1]
    default_modes = {
        3: "RGB",
        4: "VRGB",
        5: "VRGBA",
    }
    default_mode = default_modes.get(cols)
    if colormap_mode is None:
        colormap_mode = default_mode
    if colormap_mode is None or len(colormap_mode) != cols:
        raise ValueError(f"Unexpected colormap shape for mode '{colormap_mode}'")
    rows = data.shape[0]
    if colormap_mode[0] == "V":
        colors = data[:, 1:]
        if color_scale != 1:
            colors = data[:, 1:] / float(color_scale)
        values = data[:, 0]
    else:
        colors = data
        if color_scale != 1:
            colors = colors / float(color_scale)
        values = np.arange(rows) / float(rows - 1)
    return values, colors


def _read_colormap_data_from_file(filename_or_file_obj):
    if isinstance(filename_or_file_obj, str):
        ext = os.path.splitext(filename_or_file_obj)[1]
        if ext in (".npy", ".npz"):
            return _read_colormap_data_from_np(filename_or_file_obj)
    # CSV file or file-like object of CSV string data
    return np.loadtxt(filename_or_file_obj, delimiter=",")


def _read_colormap_data_from_np(path):
    path = pathlib.Path(path)
    file_content = np.load(path)
    if path.suffix == ".npz":
        # .npz is a collection
        # assume position list-like and get the first element
        file_content = file_content["arr_0"]
    return file_content


# matlab jet "#00007F", "blue", "#007FFF", "cyan", "#7FFF7F", "yellow",
# "#FF7F00", "red", "#7F0000"

rainbow = Colormap(
    (0.000, (0.0, 0.0, 0.5)),
    (0.125, (0.0, 0.0, 1.0)),
    (0.250, (0.0, 0.5, 1.0)),
    (0.375, (0.0, 1.0, 1.0)),
    (0.500, (0.5, 1.0, 0.5)),
    (0.625, (1.0, 1.0, 0.0)),
    (0.750, (1.0, 0.5, 0.0)),
    (0.875, (1.0, 0.0, 0.0)),
    (1.000, (0.5, 0.0, 0.0)),
)

# * Colors from www.ColorBrewer.org by Cynthia A. Brewer, Geography,
# * Pennsylvania State University.

# * Sequential Colormaps *

blues = Colormap(
    (0 / 8, (247 / 255, 251 / 255, 255 / 255)),
    (1 / 8, (222 / 255, 235 / 255, 247 / 255)),
    (2 / 8, (198 / 255, 219 / 255, 239 / 255)),
    (3 / 8, (158 / 255, 202 / 255, 225 / 255)),
    (4 / 8, (107 / 255, 174 / 255, 214 / 255)),
    (5 / 8, (66 / 255, 146 / 255, 198 / 255)),
    (6 / 8, (33 / 255, 113 / 255, 181 / 255)),
    (7 / 8, (8 / 255, 81 / 255, 156 / 255)),
    (8 / 8, (8 / 255, 48 / 255, 107 / 255)),
)

bugn = Colormap(
    (0 / 8, (247 / 255, 252 / 255, 253 / 255)),
    (1 / 8, (229 / 255, 245 / 255, 249 / 255)),
    (2 / 8, (204 / 255, 236 / 255, 230 / 255)),
    (3 / 8, (153 / 255, 216 / 255, 201 / 255)),
    (4 / 8, (102 / 255, 194 / 255, 164 / 255)),
    (5 / 8, (65 / 255, 174 / 255, 118 / 255)),
    (6 / 8, (35 / 255, 139 / 255, 69 / 255)),
    (7 / 8, (0 / 255, 109 / 255, 44 / 255)),
    (8 / 8, (0 / 255, 68 / 255, 27 / 255)),
)

bupu = Colormap(
    (0 / 8, (247 / 255, 252 / 255, 253 / 255)),
    (1 / 8, (224 / 255, 236 / 255, 244 / 255)),
    (2 / 8, (191 / 255, 211 / 255, 230 / 255)),
    (3 / 8, (158 / 255, 188 / 255, 218 / 255)),
    (4 / 8, (140 / 255, 150 / 255, 198 / 255)),
    (5 / 8, (140 / 255, 107 / 255, 177 / 255)),
    (6 / 8, (136 / 255, 65 / 255, 157 / 255)),
    (7 / 8, (129 / 255, 15 / 255, 124 / 255)),
    (8 / 8, (77 / 255, 0 / 255, 75 / 255)),
)

gnbu = Colormap(
    (0 / 8, (247 / 255, 252 / 255, 240 / 255)),
    (1 / 8, (224 / 255, 243 / 255, 219 / 255)),
    (2 / 8, (204 / 255, 235 / 255, 197 / 255)),
    (3 / 8, (168 / 255, 221 / 255, 181 / 255)),
    (4 / 8, (123 / 255, 204 / 255, 196 / 255)),
    (5 / 8, (78 / 255, 179 / 255, 211 / 255)),
    (6 / 8, (43 / 255, 140 / 255, 190 / 255)),
    (7 / 8, (8 / 255, 104 / 255, 172 / 255)),
    (8 / 8, (8 / 255, 64 / 255, 129 / 255)),
)

greens = Colormap(
    (0 / 8, (247 / 255, 252 / 255, 245 / 255)),
    (1 / 8, (229 / 255, 245 / 255, 224 / 255)),
    (2 / 8, (199 / 255, 233 / 255, 192 / 255)),
    (3 / 8, (161 / 255, 217 / 255, 155 / 255)),
    (4 / 8, (116 / 255, 196 / 255, 118 / 255)),
    (5 / 8, (65 / 255, 171 / 255, 93 / 255)),
    (6 / 8, (35 / 255, 139 / 255, 69 / 255)),
    (7 / 8, (0 / 255, 109 / 255, 44 / 255)),
    (8 / 8, (0 / 255, 68 / 255, 27 / 255)),
)

greys = Colormap(
    (0 / 8, (255 / 255, 255 / 255, 255 / 255)),
    (1 / 8, (240 / 255, 240 / 255, 240 / 255)),
    (2 / 8, (217 / 255, 217 / 255, 217 / 255)),
    (3 / 8, (189 / 255, 189 / 255, 189 / 255)),
    (4 / 8, (150 / 255, 150 / 255, 150 / 255)),
    (5 / 8, (115 / 255, 115 / 255, 115 / 255)),
    (6 / 8, (82 / 255, 82 / 255, 82 / 255)),
    (7 / 8, (37 / 255, 37 / 255, 37 / 255)),
    (8 / 8, (0 / 255, 0 / 255, 0 / 255)),
)

oranges = Colormap(
    (0 / 8, (255 / 255, 245 / 255, 235 / 255)),
    (1 / 8, (254 / 255, 230 / 255, 206 / 255)),
    (2 / 8, (253 / 255, 208 / 255, 162 / 255)),
    (3 / 8, (253 / 255, 174 / 255, 107 / 255)),
    (4 / 8, (253 / 255, 141 / 255, 60 / 255)),
    (5 / 8, (241 / 255, 105 / 255, 19 / 255)),
    (6 / 8, (217 / 255, 72 / 255, 1 / 255)),
    (7 / 8, (166 / 255, 54 / 255, 3 / 255)),
    (8 / 8, (127 / 255, 39 / 255, 4 / 255)),
)

orrd = Colormap(
    (0 / 8, (255 / 255, 247 / 255, 236 / 255)),
    (1 / 8, (254 / 255, 232 / 255, 200 / 255)),
    (2 / 8, (253 / 255, 212 / 255, 158 / 255)),
    (3 / 8, (253 / 255, 187 / 255, 132 / 255)),
    (4 / 8, (252 / 255, 141 / 255, 89 / 255)),
    (5 / 8, (239 / 255, 101 / 255, 72 / 255)),
    (6 / 8, (215 / 255, 48 / 255, 31 / 255)),
    (7 / 8, (179 / 255, 0 / 255, 0 / 255)),
    (8 / 8, (127 / 255, 0 / 255, 0 / 255)),
)

pubu = Colormap(
    (0 / 8, (255 / 255, 247 / 255, 251 / 255)),
    (1 / 8, (236 / 255, 231 / 255, 242 / 255)),
    (2 / 8, (208 / 255, 209 / 255, 230 / 255)),
    (3 / 8, (166 / 255, 189 / 255, 219 / 255)),
    (4 / 8, (116 / 255, 169 / 255, 207 / 255)),
    (5 / 8, (54 / 255, 144 / 255, 192 / 255)),
    (6 / 8, (5 / 255, 112 / 255, 176 / 255)),
    (7 / 8, (4 / 255, 90 / 255, 141 / 255)),
    (8 / 8, (2 / 255, 56 / 255, 88 / 255)),
)

pubugn = Colormap(
    (0 / 8, (255 / 255, 247 / 255, 251 / 255)),
    (1 / 8, (236 / 255, 226 / 255, 240 / 255)),
    (2 / 8, (208 / 255, 209 / 255, 230 / 255)),
    (3 / 8, (166 / 255, 189 / 255, 219 / 255)),
    (4 / 8, (103 / 255, 169 / 255, 207 / 255)),
    (5 / 8, (54 / 255, 144 / 255, 192 / 255)),
    (6 / 8, (2 / 255, 129 / 255, 138 / 255)),
    (7 / 8, (1 / 255, 108 / 255, 89 / 255)),
    (8 / 8, (1 / 255, 70 / 255, 54 / 255)),
)

purd = Colormap(
    (0 / 8, (247 / 255, 244 / 255, 249 / 255)),
    (1 / 8, (231 / 255, 225 / 255, 239 / 255)),
    (2 / 8, (212 / 255, 185 / 255, 218 / 255)),
    (3 / 8, (201 / 255, 148 / 255, 199 / 255)),
    (4 / 8, (223 / 255, 101 / 255, 176 / 255)),
    (5 / 8, (231 / 255, 41 / 255, 138 / 255)),
    (6 / 8, (206 / 255, 18 / 255, 86 / 255)),
    (7 / 8, (152 / 255, 0 / 255, 67 / 255)),
    (8 / 8, (103 / 255, 0 / 255, 31 / 255)),
)

purples = Colormap(
    (0 / 8, (252 / 255, 251 / 255, 253 / 255)),
    (1 / 8, (239 / 255, 237 / 255, 245 / 255)),
    (2 / 8, (218 / 255, 218 / 255, 235 / 255)),
    (3 / 8, (188 / 255, 189 / 255, 220 / 255)),
    (4 / 8, (158 / 255, 154 / 255, 200 / 255)),
    (5 / 8, (128 / 255, 125 / 255, 186 / 255)),
    (6 / 8, (106 / 255, 81 / 255, 163 / 255)),
    (7 / 8, (84 / 255, 39 / 255, 143 / 255)),
    (8 / 8, (63 / 255, 0 / 255, 125 / 255)),
)

rdpu = Colormap(
    (0 / 8, (255 / 255, 247 / 255, 243 / 255)),
    (1 / 8, (253 / 255, 224 / 255, 221 / 255)),
    (2 / 8, (252 / 255, 197 / 255, 192 / 255)),
    (3 / 8, (250 / 255, 159 / 255, 181 / 255)),
    (4 / 8, (247 / 255, 104 / 255, 161 / 255)),
    (5 / 8, (221 / 255, 52 / 255, 151 / 255)),
    (6 / 8, (174 / 255, 1 / 255, 126 / 255)),
    (7 / 8, (122 / 255, 1 / 255, 119 / 255)),
    (8 / 8, (73 / 255, 0 / 255, 106 / 255)),
)

reds = Colormap(
    (0 / 8, (255 / 255, 245 / 255, 240 / 255)),
    (1 / 8, (254 / 255, 224 / 255, 210 / 255)),
    (2 / 8, (252 / 255, 187 / 255, 161 / 255)),
    (3 / 8, (252 / 255, 146 / 255, 114 / 255)),
    (4 / 8, (251 / 255, 106 / 255, 74 / 255)),
    (5 / 8, (239 / 255, 59 / 255, 44 / 255)),
    (6 / 8, (203 / 255, 24 / 255, 29 / 255)),
    (7 / 8, (165 / 255, 15 / 255, 21 / 255)),
    (8 / 8, (103 / 255, 0 / 255, 13 / 255)),
)

ylgn = Colormap(
    (0 / 8, (255 / 255, 255 / 255, 229 / 255)),
    (1 / 8, (247 / 255, 252 / 255, 185 / 255)),
    (2 / 8, (217 / 255, 240 / 255, 163 / 255)),
    (3 / 8, (173 / 255, 221 / 255, 142 / 255)),
    (4 / 8, (120 / 255, 198 / 255, 121 / 255)),
    (5 / 8, (65 / 255, 171 / 255, 93 / 255)),
    (6 / 8, (35 / 255, 132 / 255, 67 / 255)),
    (7 / 8, (0 / 255, 104 / 255, 55 / 255)),
    (8 / 8, (0 / 255, 69 / 255, 41 / 255)),
)

ylgnbu = Colormap(
    (0 / 8, (255 / 255, 255 / 255, 217 / 255)),
    (1 / 8, (237 / 255, 248 / 255, 177 / 255)),
    (2 / 8, (199 / 255, 233 / 255, 180 / 255)),
    (3 / 8, (127 / 255, 205 / 255, 187 / 255)),
    (4 / 8, (65 / 255, 182 / 255, 196 / 255)),
    (5 / 8, (29 / 255, 145 / 255, 192 / 255)),
    (6 / 8, (34 / 255, 94 / 255, 168 / 255)),
    (7 / 8, (37 / 255, 52 / 255, 148 / 255)),
    (8 / 8, (8 / 255, 29 / 255, 88 / 255)),
)

ylorbr = Colormap(
    (0 / 8, (255 / 255, 255 / 255, 229 / 255)),
    (1 / 8, (255 / 255, 247 / 255, 188 / 255)),
    (2 / 8, (254 / 255, 227 / 255, 145 / 255)),
    (3 / 8, (254 / 255, 196 / 255, 79 / 255)),
    (4 / 8, (254 / 255, 153 / 255, 41 / 255)),
    (5 / 8, (236 / 255, 112 / 255, 20 / 255)),
    (6 / 8, (204 / 255, 76 / 255, 2 / 255)),
    (7 / 8, (153 / 255, 52 / 255, 4 / 255)),
    (8 / 8, (102 / 255, 37 / 255, 6 / 255)),
)

ylorrd = Colormap(
    (0 / 7, (255 / 255, 255 / 255, 204 / 255)),
    (1 / 7, (255 / 255, 237 / 255, 160 / 255)),
    (2 / 7, (254 / 255, 217 / 255, 118 / 255)),
    (3 / 7, (254 / 255, 178 / 255, 76 / 255)),
    (4 / 7, (253 / 255, 141 / 255, 60 / 255)),
    (5 / 7, (252 / 255, 78 / 255, 42 / 255)),
    (6 / 7, (227 / 255, 26 / 255, 28 / 255)),
    (7 / 7, (177 / 255, 0 / 255, 38 / 255)),
)

sequential_colormaps = {
    "blues": blues,
    "bugn": bugn,
    "bupu": bupu,
    "gnbu": gnbu,
    "greens": greens,
    "greys": greys,
    "oranges": oranges,
    "orrd": orrd,
    "pubu": pubu,
    "pubugn": pubugn,
    "purd": purd,
    "purples": purples,
    "rdpu": rdpu,
    "reds": reds,
    "ylgn": ylgn,
    "ylgnbu": ylgnbu,
    "ylorbr": ylorbr,
    "ylorrd": ylorrd,
}

# * Diverging Colormaps *

brbg = Colormap(
    (0 / 10, (84 / 255, 48 / 255, 5 / 255)),
    (1 / 10, (140 / 255, 81 / 255, 10 / 255)),
    (2 / 10, (191 / 255, 129 / 255, 45 / 255)),
    (3 / 10, (223 / 255, 194 / 255, 125 / 255)),
    (4 / 10, (246 / 255, 232 / 255, 195 / 255)),
    (5 / 10, (245 / 255, 245 / 255, 245 / 255)),
    (6 / 10, (199 / 255, 234 / 255, 229 / 255)),
    (7 / 10, (128 / 255, 205 / 255, 193 / 255)),
    (8 / 10, (53 / 255, 151 / 255, 143 / 255)),
    (9 / 10, (1 / 255, 102 / 255, 94 / 255)),
    (10 / 10, (0 / 255, 60 / 255, 48 / 255)),
)

piyg = Colormap(
    (0 / 10, (142 / 255, 1 / 255, 82 / 255)),
    (1 / 10, (197 / 255, 27 / 255, 125 / 255)),
    (2 / 10, (222 / 255, 119 / 255, 174 / 255)),
    (3 / 10, (241 / 255, 182 / 255, 218 / 255)),
    (4 / 10, (253 / 255, 224 / 255, 239 / 255)),
    (5 / 10, (247 / 255, 247 / 255, 247 / 255)),
    (6 / 10, (230 / 255, 245 / 255, 208 / 255)),
    (7 / 10, (184 / 255, 225 / 255, 134 / 255)),
    (8 / 10, (127 / 255, 188 / 255, 65 / 255)),
    (9 / 10, (77 / 255, 146 / 255, 33 / 255)),
    (10 / 10, (39 / 255, 100 / 255, 25 / 255)),
)

prgn = Colormap(
    (0 / 10, (64 / 255, 0 / 255, 75 / 255)),
    (1 / 10, (118 / 255, 42 / 255, 131 / 255)),
    (2 / 10, (153 / 255, 112 / 255, 171 / 255)),
    (3 / 10, (194 / 255, 165 / 255, 207 / 255)),
    (4 / 10, (231 / 255, 212 / 255, 232 / 255)),
    (5 / 10, (247 / 255, 247 / 255, 247 / 255)),
    (6 / 10, (217 / 255, 240 / 255, 211 / 255)),
    (7 / 10, (166 / 255, 219 / 255, 160 / 255)),
    (8 / 10, (90 / 255, 174 / 255, 97 / 255)),
    (9 / 10, (27 / 255, 120 / 255, 55 / 255)),
    (10 / 10, (0 / 255, 68 / 255, 27 / 255)),
)

puor = Colormap(
    (0 / 10, (127 / 255, 59 / 255, 8 / 255)),
    (1 / 10, (179 / 255, 88 / 255, 6 / 255)),
    (2 / 10, (224 / 255, 130 / 255, 20 / 255)),
    (3 / 10, (253 / 255, 184 / 255, 99 / 255)),
    (4 / 10, (254 / 255, 224 / 255, 182 / 255)),
    (5 / 10, (247 / 255, 247 / 255, 247 / 255)),
    (6 / 10, (216 / 255, 218 / 255, 235 / 255)),
    (7 / 10, (178 / 255, 171 / 255, 210 / 255)),
    (8 / 10, (128 / 255, 115 / 255, 172 / 255)),
    (9 / 10, (84 / 255, 39 / 255, 136 / 255)),
    (10 / 10, (45 / 255, 0 / 255, 75 / 255)),
)

rdbu = Colormap(
    (0 / 10, (103 / 255, 0 / 255, 31 / 255)),
    (1 / 10, (178 / 255, 24 / 255, 43 / 255)),
    (2 / 10, (214 / 255, 96 / 255, 77 / 255)),
    (3 / 10, (244 / 255, 165 / 255, 130 / 255)),
    (4 / 10, (253 / 255, 219 / 255, 199 / 255)),
    (5 / 10, (247 / 255, 247 / 255, 247 / 255)),
    (6 / 10, (209 / 255, 229 / 255, 240 / 255)),
    (7 / 10, (146 / 255, 197 / 255, 222 / 255)),
    (8 / 10, (67 / 255, 147 / 255, 195 / 255)),
    (9 / 10, (33 / 255, 102 / 255, 172 / 255)),
    (10 / 10, (5 / 255, 48 / 255, 97 / 255)),
)

rdgy = Colormap(
    (0 / 10, (103 / 255, 0 / 255, 31 / 255)),
    (1 / 10, (178 / 255, 24 / 255, 43 / 255)),
    (2 / 10, (214 / 255, 96 / 255, 77 / 255)),
    (3 / 10, (244 / 255, 165 / 255, 130 / 255)),
    (4 / 10, (253 / 255, 219 / 255, 199 / 255)),
    (5 / 10, (255 / 255, 255 / 255, 255 / 255)),
    (6 / 10, (224 / 255, 224 / 255, 224 / 255)),
    (7 / 10, (186 / 255, 186 / 255, 186 / 255)),
    (8 / 10, (135 / 255, 135 / 255, 135 / 255)),
    (9 / 10, (77 / 255, 77 / 255, 77 / 255)),
    (10 / 10, (26 / 255, 26 / 255, 26 / 255)),
)

rdylbu = Colormap(
    (0 / 10, (165 / 255, 0 / 255, 38 / 255)),
    (1 / 10, (215 / 255, 48 / 255, 39 / 255)),
    (2 / 10, (244 / 255, 109 / 255, 67 / 255)),
    (3 / 10, (253 / 255, 174 / 255, 97 / 255)),
    (4 / 10, (254 / 255, 224 / 255, 144 / 255)),
    (5 / 10, (255 / 255, 255 / 255, 191 / 255)),
    (6 / 10, (224 / 255, 243 / 255, 248 / 255)),
    (7 / 10, (171 / 255, 217 / 255, 233 / 255)),
    (8 / 10, (116 / 255, 173 / 255, 209 / 255)),
    (9 / 10, (69 / 255, 117 / 255, 180 / 255)),
    (10 / 10, (49 / 255, 54 / 255, 149 / 255)),
)

rdylgn = Colormap(
    (0 / 10, (165 / 255, 0 / 255, 38 / 255)),
    (1 / 10, (215 / 255, 48 / 255, 39 / 255)),
    (2 / 10, (244 / 255, 109 / 255, 67 / 255)),
    (3 / 10, (253 / 255, 174 / 255, 97 / 255)),
    (4 / 10, (254 / 255, 224 / 255, 139 / 255)),
    (5 / 10, (255 / 255, 255 / 255, 191 / 255)),
    (6 / 10, (217 / 255, 239 / 255, 139 / 255)),
    (7 / 10, (166 / 255, 217 / 255, 106 / 255)),
    (8 / 10, (102 / 255, 189 / 255, 99 / 255)),
    (9 / 10, (26 / 255, 152 / 255, 80 / 255)),
    (10 / 10, (0 / 255, 104 / 255, 55 / 255)),
)

spectral = Colormap(
    (0 / 10, (158 / 255, 1 / 255, 66 / 255)),
    (1 / 10, (213 / 255, 62 / 255, 79 / 255)),
    (2 / 10, (244 / 255, 109 / 255, 67 / 255)),
    (3 / 10, (253 / 255, 174 / 255, 97 / 255)),
    (4 / 10, (254 / 255, 224 / 255, 139 / 255)),
    (5 / 10, (255 / 255, 255 / 255, 191 / 255)),
    (6 / 10, (230 / 255, 245 / 255, 152 / 255)),
    (7 / 10, (171 / 255, 221 / 255, 164 / 255)),
    (8 / 10, (102 / 255, 194 / 255, 165 / 255)),
    (9 / 10, (50 / 255, 136 / 255, 189 / 255)),
    (10 / 10, (94 / 255, 79 / 255, 162 / 255)),
)

diverging_colormaps = {
    "brbg": brbg,
    "piyg": piyg,
    "prgn": prgn,
    "puor": puor,
    "rdbu": rdbu,
    "rdgy": rdgy,
    "rdylbu": rdylbu,
    "rdylgn": rdylgn,
    "spectral": spectral,
}

# * Qualitative Colormaps *

accent = Colormap(
    (0, (127 / 255, 201 / 255, 127 / 255)),
    (1, (190 / 255, 174 / 255, 212 / 255)),
    (2, (253 / 255, 192 / 255, 134 / 255)),
    (3, (255 / 255, 255 / 255, 153 / 255)),
    (4, (56 / 255, 108 / 255, 176 / 255)),
    (5, (240 / 255, 2 / 255, 127 / 255)),
    (6, (191 / 255, 91 / 255, 23 / 255)),
    (7, (102 / 255, 102 / 255, 102 / 255)),
)

dark2 = Colormap(
    (0, (27 / 255, 158 / 255, 119 / 255)),
    (1, (217 / 255, 95 / 255, 2 / 255)),
    (2, (117 / 255, 112 / 255, 179 / 255)),
    (3, (231 / 255, 41 / 255, 138 / 255)),
    (4, (102 / 255, 166 / 255, 30 / 255)),
    (5, (230 / 255, 171 / 255, 2 / 255)),
    (6, (166 / 255, 118 / 255, 29 / 255)),
    (7, (102 / 255, 102 / 255, 102 / 255)),
)

paired = Colormap(
    (0, (166 / 255, 206 / 255, 227 / 255)),
    (1, (31 / 255, 120 / 255, 180 / 255)),
    (2, (178 / 255, 223 / 255, 138 / 255)),
    (3, (51 / 255, 160 / 255, 44 / 255)),
    (4, (251 / 255, 154 / 255, 153 / 255)),
    (5, (227 / 255, 26 / 255, 28 / 255)),
    (6, (253 / 255, 191 / 255, 111 / 255)),
    (7, (255 / 255, 127 / 255, 0 / 255)),
    (8, (202 / 255, 178 / 255, 214 / 255)),
    (9, (106 / 255, 61 / 255, 154 / 255)),
    (10, (255 / 255, 255 / 255, 153 / 255)),
    (11, (177 / 255, 89 / 255, 40 / 255)),
)

pastel1 = Colormap(
    (0, (251 / 255, 180 / 255, 174 / 255)),
    (1, (179 / 255, 205 / 255, 227 / 255)),
    (2, (204 / 255, 235 / 255, 197 / 255)),
    (3, (222 / 255, 203 / 255, 228 / 255)),
    (4, (254 / 255, 217 / 255, 166 / 255)),
    (5, (255 / 255, 255 / 255, 204 / 255)),
    (6, (229 / 255, 216 / 255, 189 / 255)),
    (7, (253 / 255, 218 / 255, 236 / 255)),
    (8, (242 / 255, 242 / 255, 242 / 255)),
)

pastel2 = Colormap(
    (0, (179 / 255, 226 / 255, 205 / 255)),
    (1, (253 / 255, 205 / 255, 172 / 255)),
    (2, (203 / 255, 213 / 255, 232 / 255)),
    (3, (244 / 255, 202 / 255, 228 / 255)),
    (4, (230 / 255, 245 / 255, 201 / 255)),
    (5, (255 / 255, 242 / 255, 174 / 255)),
    (6, (241 / 255, 226 / 255, 204 / 255)),
    (7, (204 / 255, 204 / 255, 204 / 255)),
)

set1 = Colormap(
    (0, (228 / 255, 26 / 255, 28 / 255)),
    (1, (55 / 255, 126 / 255, 184 / 255)),
    (2, (77 / 255, 175 / 255, 74 / 255)),
    (3, (152 / 255, 78 / 255, 163 / 255)),
    (4, (255 / 255, 127 / 255, 0 / 255)),
    (5, (255 / 255, 255 / 255, 51 / 255)),
    (6, (166 / 255, 86 / 255, 40 / 255)),
    (7, (247 / 255, 129 / 255, 191 / 255)),
    (8, (153 / 255, 153 / 255, 153 / 255)),
)

set2 = Colormap(
    (0, (102 / 255, 194 / 255, 165 / 255)),
    (1, (252 / 255, 141 / 255, 98 / 255)),
    (2, (141 / 255, 160 / 255, 203 / 255)),
    (3, (231 / 255, 138 / 255, 195 / 255)),
    (4, (166 / 255, 216 / 255, 84 / 255)),
    (5, (255 / 255, 217 / 255, 47 / 255)),
    (6, (229 / 255, 196 / 255, 148 / 255)),
    (7, (179 / 255, 179 / 255, 179 / 255)),
)

set3 = Colormap(
    (0, (141 / 255, 211 / 255, 199 / 255)),
    (1, (255 / 255, 255 / 255, 179 / 255)),
    (2, (190 / 255, 186 / 255, 218 / 255)),
    (3, (251 / 255, 128 / 255, 114 / 255)),
    (4, (128 / 255, 177 / 255, 211 / 255)),
    (5, (253 / 255, 180 / 255, 98 / 255)),
    (6, (179 / 255, 222 / 255, 105 / 255)),
    (7, (252 / 255, 205 / 255, 229 / 255)),
    (8, (217 / 255, 217 / 255, 217 / 255)),
    (9, (188 / 255, 128 / 255, 189 / 255)),
    (10, (204 / 255, 235 / 255, 197 / 255)),
    (11, (255 / 255, 237 / 255, 111 / 255)),
)

qualitative_colormaps = {
    "accent": accent,
    "dark2": dark2,
    "paired": paired,
    "pastel1": pastel1,
    "pastel2": pastel2,
    "set1": set1,
    "set2": set2,
    "set3": set3,
}


def colorbar(height, length, colormap, category=False):
    """Return the channels of a colorbar."""
    cbar = np.tile(np.arange(length) * 1.0 / (length - 1), (height, 1))
    cmin = colormap.values.min()
    cmax = colormap.values.max()
    crange = cmax - cmin
    if category:
        # add an extra buffer around colormap limits to show full category
        cbar = cbar * (crange + 1) + (cmin - 0.5)
        cbar = np.round(cbar)
    else:
        cbar = (cbar * crange) + colormap.values.min()

    return colormap.colorize(cbar)


def palettebar(height, length, colormap):
    """Return the channels of a palettebar."""
    cbar = np.tile(np.arange(length) * 1.0 / (length - 1), (height, 1))
    cbar = cbar * (colormap.values.max() + 1 - colormap.values.min()) + colormap.values.min()

    return colormap.palettize(cbar)
