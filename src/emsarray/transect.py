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


class Transect:
    """
    A class for handling transect operations on a dataset.
    """
    dataset: xarray.Dataset
    line: shapely.LineString
    depth: xarray.DataArray

    def __init__(self, dataset: xarray.Dataset, line: shapely.LineString,
        depth: Optional[Union[Hashable, xarray.DataArray]]=None):
        self.dataset = dataset
        self.line = line
        if depth is None:
            self.depth = self.convention.get_depth(self.dataset)
        elif isinstance(depth, xarray.DataArray):
            self.depth = depth
        else:
            self.depth = self.dataset[depth]

    @cached_property
    def convention(self) -> Convention:
        return Convention.from_dataset(self.dataset)

    @cached_property
    def transect_dataset(self) -> xarray.Dataset:
        segments = self.segments
        distances = numpy.array([s.start_distance for s in segments] + [segments[-1].end_distance])
        linear_indices = numpy.array([s.linear_index for s in segments])
        
        return xarray.Dataset({
            'distance': ('segment', distances),
            'linear_index': ('segment', linear_indices),
            'depth': self.depth.isel(**{self.convention.linear_index_name: linear_indices}),
        })

    def _set_up_axis(self, variable: xarray.DataArray) -> Tuple[str, Formatter]:
        units = variable.attrs.get('units', '')
        if units and cfunits.Units(units).islongitude:
            return ('Longitude', EngFormatter(unit='°'))
        if units and cfunits.Units(units).islatitude:
            return ('Latitude', EngFormatter(unit='°'))
        return ('Distance', EngFormatter(unit='m'))

    def _crs_for_point(self, point: shapely.Point, globe: Optional[crs.Globe]=None) -> crs.Projection:
        return crs.AzimuthalEquidistant(point.x, point.y, globe=globe)

    @cached_property
    def points(self) -> List[TransectPoint]:
        points = []
        total_length = self.line.length
        cumulative_distance = 0
        
        for i, point in enumerate(self.line.coords):
            point = shapely.Point(point)
            crs = self._crs_for_point(point)
            if i > 0:
                prev_point = shapely.Point(self.line.coords[i-1])
                segment = shapely.LineString([prev_point, point])
                cumulative_distance += segment.length
            
            normalised_distance = cumulative_distance / total_length if total_length > 0 else 0
            points.append(TransectPoint(
                point=point,
                crs=crs,
                distance_metres=cumulative_distance,
                distance_normalised=normalised_distance
            ))
        
        return points

    @cached_property
    def segments(self) -> List[TransectSegment[Index]]:
        segments = []
        linear_index_name = self.convention.linear_index_name
        polygons = self.convention.make_polygons(self.dataset)
        
        for linear_index, polygon in enumerate(polygons):
            if not polygon.intersects(self.line):
                continue
                
            intersections = self._intersect_polygon(polygon)
            for intersection in intersections:
                start_point = shapely.Point(intersection.coords[0])
                end_point = shapely.Point(intersection.coords[-1])
                start_distance = self.distance_along_line(start_point)
                end_distance = self.distance_along_line(end_point)
                
                index = self.convention.unravel_index(linear_index)
                segments.append(TransectSegment(
                    start_point=start_point,
                    end_point=end_point,
                    intersection=intersection,
                    start_distance=start_distance,
                    end_distance=end_distance,
                    index=index,
                    linear_index=linear_index,
                    polygon=polygon
                ))
        
        segments.sort(key=lambda s: s.start_distance)
        return segments

    def _intersect_polygon(self, polygon: shapely.Polygon) -> List[shapely.LineString]:
        intersection = self.line.intersection(polygon)
        if intersection.is_empty:
            return []
            
        if isinstance(intersection, shapely.LineString):
            return [intersection]
            
        if isinstance(intersection, shapely.GeometryCollection):
            return [geom for geom in intersection.geoms if isinstance(geom, shapely.LineString)]
            
        return []

    def distance_along_line(self, point: shapely.Point) -> float:
        projected_point = self.line.interpolate(self.line.project(point))
        for i in range(1, len(self.points)):
            prev_point = self.points[i-1].point
            curr_point = self.points[i].point
            segment = shapely.LineString([prev_point, curr_point])
            if segment.distance(projected_point) < 1e-6:
                distance = self.points[i-1].distance_metres
                distance += shapely.LineString([prev_point, projected_point]).length
                return distance
        return 0.0

    def make_poly_collection(self, **kwargs: Any) -> PolyCollection:
        vertices = []
        for segment in self.segments:
            polygon = segment.polygon
            vertices.append(numpy.array(polygon.exterior.coords))
        return PolyCollection(vertices, **kwargs)

    def make_ocean_floor_poly_collection(self, bathymetry: xarray.DataArray,
        **kwargs: Any) -> PolyCollection:
        vertices = []
        for segment in self.segments:
            linear_index = segment.linear_index
            depth = float(bathymetry.isel(**{self.convention.linear_index_name: linear_index}))
            x_start = segment.start_distance
            x_end = segment.end_distance
            vertices.append([
                (x_start, -depth),
                (x_end, -depth),
                (x_end, -1e6),
                (x_start, -1e6)
            ])
        return PolyCollection(vertices, **kwargs)

    def prepare_data_array_for_transect(self, data_array: xarray.DataArray
        ) -> xarray.DataArray:
        linear_index_name = self.convention.linear_index_name
        data_array = move_dimensions_to_end(data_array, [linear_index_name])
        return data_array.isel(**{linear_index_name: [s.linear_index for s in self.segments]})

    def _find_depth_bounds(self, data_array: xarray.DataArray) -> Tuple[int, int]:
        not_nan = numpy.any(~numpy.isnan(data_array.values), axis=1)
        valid_indices = numpy.where(not_nan)[0]
        if len(valid_indices) == 0:
            return 0, data_array.shape[0] - 1
        return valid_indices[0], valid_indices[-1]

    @_requires_plot
    def plot_on_figure(self, figure: Figure, data_array: xarray.DataArray,
        *, title: Optional[str]=None, trim_nans: bool=True,
        clamp_to_surface: bool=True, bathymetry: Optional[xarray.DataArray]
        =None, cmap: Union[str, Colormap]='jet', ocean_floor_colour: str=
        'black', landmarks: Optional[List[Landmark]]=None) -> None:
        axes, collection, plot_data = self._plot_on_figure(
            figure, data_array,
            title=title,
            trim_nans=trim_nans,
            clamp_to_surface=clamp_to_surface,
            bathymetry=bathymetry,
            cmap=cmap,
            ocean_floor_colour=ocean_floor_colour,
            landmarks=landmarks
        )
        collection.set_array(plot_data.values.ravel())

    def animate_on_figure(self, figure: Figure, data_array: xarray.DataArray,
        *, title: Optional[Union[str, Callable[[Any], str]]]=None, trim_nans: bool=True,
        clamp_to_surface: bool=True, bathymetry: Optional[xarray.DataArray]=None,
        cmap: Union[str, Colormap]='jet', ocean_floor_colour: str='black',
        landmarks: Optional[List[Landmark]]=None, coordinate: Optional[xarray.DataArray]=None,
        interval: int=200) -> animation.FuncAnimation:
        axes, collection, plot_data = self._plot_on_figure(
            figure, data_array,
            title=title(0) if callable(title) else title,
            trim_nans=trim_nans,
            clamp_to_surface=clamp_to_surface,
            bathymetry=bathymetry,
            cmap=cmap,
            ocean_floor_colour=ocean_floor_colour,
            landmarks=landmarks
        )

        if coordinate is None:
            coordinate = self.dataset.time

        def update(frame):
            frame_data = data_array.isel({coordinate.name: frame})
            plot_data = self.prepare_data_array_for_transect(frame_data)
            collection.set_array(plot_data.values.ravel())
            if callable(title):
                axes.set_title(title(frame))
            return collection,

        return animation.FuncAnimation(
            figure, update, frames=len(coordinate),
            interval=interval, blit=False)

    def _plot_on_figure(self, figure: Figure, data_array: xarray.DataArray,
        *, title: Optional[str]=None, trim_nans: bool=True,
        clamp_to_surface: bool=True, bathymetry: Optional[xarray.DataArray]=None,
        cmap: Union[str, Colormap]='jet', ocean_floor_colour: str='black',
        landmarks: Optional[List[Landmark]]=None) -> Tuple[Axes, PolyCollection, xarray.DataArray]:
        plot_data = self.prepare_data_array_for_transect(data_array)
        
        if trim_nans:
            min_depth, max_depth = self._find_depth_bounds(plot_data)
            plot_data = plot_data.isel({self.convention.depth_name: slice(min_depth, max_depth + 1)})
        
        axes = figure.add_subplot(111)
        axes.set_title(title or data_array.attrs.get('long_name', ''))
        
        x_label, x_formatter = self._set_up_axis(data_array)
        axes.set_xlabel(x_label)
        axes.xaxis.set_major_formatter(x_formatter)
        axes.set_ylabel('Depth (m)')
        
        if clamp_to_surface:
            axes.set_ylim(top=0)
        
        cmap = colormaps.get_cmap(cmap)
        collection = self.make_poly_collection(cmap=cmap)
        axes.add_collection(collection)
        
        if bathymetry is not None:
            ocean_floor = self.make_ocean_floor_poly_collection(
                bathymetry, color=ocean_floor_colour)
            axes.add_collection(ocean_floor)
        
        if landmarks:
            for name, point in landmarks:
                distance = self.distance_along_line(point)
                axes.axvline(distance, color='k', linestyle='--', alpha=0.5)
                axes.text(distance, 0, name, rotation=45, ha='right', va='bottom')
        
        axes.autoscale_view()
        return axes, collection, plot_data
