==========
 Colormap
==========

Example usage
=============

A simple example of applying a colormap on data::

    from trollimage.colormap import rdbu
    from trollimage.image import Image

    img = Image(data, mode="L")

    rdbu.set_range(-90 + 273.15, 30 + 273.15)
    img.colorize(rdbu)

    img.show()

.. image:: _static/hayan_simple.png

A more complex example, with a colormap build from greyscale on one end, and spectral on the other, like this:

.. image:: _static/my_cm.png

::

    from trollimage.colormap import spectral, greys
    from trollimage.image import Image

    img = Image(data, mode="L")

    greys.set_range(-40 + 273.15, 30 + 273.15)
    spectral.set_range(-90 + 273.15, -40.00001 + 273.15)
    my_cm = spectral + greys
    img.colorize(my_cm)

    img.show()

.. image:: _static/hayan.png


Now applying a palette to the data, with sharp edges::

    from trollimage.colormap import set3
    from trollimage.image import Image

    img = Image(data, mode="L")

    set3.set_range(-90 + 273.15, 30 + 273.15)
    img.palettize(set3)

    img.show()

.. image:: _static/phayan.png

Color space conversion
======================

Use :func:`trollimage.colorspaces.convert_colors
<trollimage._colorspaces.convert_colors>` to convert NumPy arrays
between RGB, XYZ, Lab, LCh and Luv. Input arrays can be of any
shape, but the color dimension must be the last dimension.

For example, convert two RGB palette entries to Lab and read their
lightness values from the first channel::

    import numpy as np
    from trollimage.colorspaces import convert_colors

    rgb = np.array([[0.12, 0.36, 0.64], [0.72, 0.82, 0.94]])
    lab = convert_colors(rgb, "rgb", "lab")
    lightness = lab[:, 0]

Note that RGB input values should be scaled to the internal [0, 1].

The same function works on an image. For example, convert a row of RGB
pixels to XYZ and extract its Y channel::

    rgb_row = rgb[np.newaxis, :, :]
    xyz_row = convert_colors(rgb_row, "rgb", "xyz")
    luminance = xyz_row[..., 1]

For more information on color spaces and the expected ranges of the values
see the :func:`~trollimage._colorspaces.convert_colors` function API
documentation.

API
===

See the :class:`~trollimage.colormap.Colormap` API documentation.

Default Colormaps
=================

Colors from www.ColorBrewer.org by Cynthia A. Brewer, Geography, Pennsylvania State University.

Sequential Colormaps
~~~~~~~~~~~~~~~~~~~~

.. trollimage_colormap:: trollimage.colormap.sequential_colormaps

Diverging Colormaps
~~~~~~~~~~~~~~~~~~~

.. trollimage_colormap:: trollimage.colormap.diverging_colormaps

Qualitative Colormaps
~~~~~~~~~~~~~~~~~~~~~


.. trollimage_colormap:: trollimage.colormap.qualitative_colormaps
   :category:

Rainbow Colormap
~~~~~~~~~~~~~~~~

Don't use this one ! See here_ and there_ why

.. _here: https://www.nature.com/articles/s41467-020-19160-7
.. _there: https://doi.org/10.1109/MCG.2007.323435

.. trollimage_colormap:: trollimage.colormap.rainbow
