from __future__ import annotations

import dataclasses
from functools import cached_property
from typing import (
    Any, Callable, Generic, Hashable, Iterable, List, Optional, Tuple, Union
)

import cfunits
import numpy
import shapely
import xarray
from cartopy import crs
from matplotlib import animation, colormaps, pyplot
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter, Formatter

from emsarray.conventions import Convention, Index
from emsarray.plot import _requires_plot, make_plot_title
from emsarray.types import Landmark
from emsarray.utils import move_dimensions_to_end

# Useful for calculating distances in a AzimuthalEquidistant projection
# centred on some point:
#
#     az = crs.AzimuthalEquidistant(p1.x, p1.y)
#     distance = az.project_geometry(p2).distance(ORIGIN)
ORIGIN = shapely.Point(0, 0)


def plot(
    dataset: xarray.Dataset,
    line: shapely.LineString,
    data_array: xarray.DataArray,
    *,
    figsize: tuple = (12, 3),
    **kwargs: Any,
) -> Figure:
    """
    Plot a transect of a dataset.

    This is convenience function that handles the most common use cases.
    For more options refer to the :class:`.Transect` class.

    Parameters
    ----------
    dataset : xarray.Dataset
        The dataset to transect.
    line : shapely.LineString
        The transect path to plot.
    data_array : xarray.DataArray
        A variable from the dataset to plot.
    figsize : tuple of int, int
        The size of the figure.
    **kwargs
        Passed to :meth:`Transect.plot_on_figure()`.
    """
    figure = pyplot.figure(layout="constrained", figsize=figsize)
    transect = Transect(dataset, line)
    transect.plot_on_figure(figure, data_array, **kwargs)
    pyplot.show()
    return figure


@dataclasses.dataclass
class TransectPoint:
    """
    A TransectPoint holds information about each vertex along a transect path.
    """
    #: The original point, in the CRS of the line string / dataset.
    point: shapely.Point

    #: An AzimuthalEquidistant CRS centred on this point.
    crs: crs.AzimuthalEquidistant

    #: The distance in metres of this point along the line.
    distance_metres: float

    #: The projected distance along the line of this point.
    #: This is normalised to [0, 1].
    #: The actual value is meaningless but can be used to find
    #: the closest vertex on the line string for any other projected point.
    distance_normalised: float


@dataclasses.dataclass
class TransectSegment(Generic[Index]):
    """
    A TransectSegment holds information about each intersecting segment of the
    transect path and the dataset cells.
    """
    start_point: shapely.Point
    end_point: shapely.Point
    intersection: shapely.LineString
    start_distance: float
    end_distance: float
    index: Index
    linear_index: int
    polygon: shapely.Polygon


def _find_depth_bounds(self, data_array: xarray.DataArray) -> Tuple[int, int]:
        """
        Find the shallowest and deepest layers of the data array
        where there is at least one value per depth.

        Most ocean models represent cells that are below the sea floor as nans.
        Some ocean models do the same for layers above the sea surface,
        which can vary due to tides.
        If a transect covers mostly shallow regions
        but the dataset includes very deep layers
        the shallow regions become very small on the final plot.

        This function finds the indices of the deepest and shallowest layers
        where the values are not entirely nan
        along the transect path.
        The transect plot can use these to only plot depth values that have data,
        trimming off layers that are nothing but ocean floor.
        """
        transect_dataset = self.transect_dataset
        dim = transect_dataset['depth'].dims[0]

        start = 0
        for index in reversed(range(transect_dataset['depth'].size)):
            if numpy.any(numpy.isfinite(data_array.isel({dim: index}).values)):
                start = index
                break

        stop = -1
        for index in range(transect_dataset['depth'].size):
            if numpy.any(numpy.isfinite(data_array.isel({dim: index}))):
                stop = index
                break

        return start, stop
