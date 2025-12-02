"""
Subset a dataset at a set of points.

:func:`.extract_dataframe` takes a pandas :class:`~pandas.DataFrame`,
subsets the dataset at the point specified in each row,
and merges the dataset with the dataframe.
The points extracted will form the coordinates for the new dataset.

:func:`.extract_points` takes a list of :class:`Points <shapely.Point>`,
subsets the dataset at these points,
and returns a new dataset with out any associated geometry.
This is useful if you want to add your own metadata to the subset dataset.

:ref:`emsarray extract-points` is a command line interface to :func:`.extract_dataframe`.
"""
import dataclasses
from typing import Any, Hashable, List, Literal, Tuple

import numpy
import pandas
import shapely
import xarray
import xarray.core.dtypes as xrdtypes

from emsarray.conventions import Convention


@dataclasses.dataclass
class NonIntersectingPoints(ValueError):
    """
    Raised when a point to extract does not intersect the dataset geometry.
    """

    #: The indices of the points that do not intersect
    indices: numpy.ndarray

    #: The non-intersecting points
    points: List[shapely.Point]

    def __post_init__(self) -> None:
        super().__init__(f"{self.points[0].wkt} does not intersect the dataset geometry")


def _dataframe_to_dataset(
    dataframe: pandas.DataFrame,
    *,
    dimension_name: Hashable,
) -> xarray.Dataset:
    """Convert a pandas DataFrame to an xarray Dataset."""
    dataframe = dataframe.copy()
    dataframe.index.name = dimension_name
    dataset = dataframe.to_xarray()
    return dataset


def extract_points(
    dataset: xarray.Dataset,
    points: List[shapely.Point],
    *,
    point_dimension: Hashable = 'point',
    missing_points: Literal['error', 'drop'] = 'error',
) -> xarray.Dataset:
    """
    Drop all data except for cells that intersect the given points.
    Return a new dataset with a new dimension named ``point_dimension``,
    with the same size as the nubmer of ``points``,
    containing only data at those points.

    The returned dataset has no coordinate information.

    Parameters
    ----------
    dataset : xarray.Dataset
        The dataset to extract point data from.
    points : list of :class:`shapely.Point`
        The points to select.
    point_dimension : Hashable, optional
        The name of the new dimension to index points along.
        Defaults to ``"point"``.
    errors : {'raise', 'drop'}, default 'raise'
        How to handle points which do not intersect the dataset.

        - If 'raise', a :exc:`NonIntersectingPoints` is raised.
        - If 'drop', the points are dropped from the returned dataset.

    Returns
    -------
    xarray.Dataset
        A subset of the input dataset that only contains data at the given points.
        The dataset will only contain the values, without any geometry coordinates.
        The `point_dimension` dimension will have a coordinate with the same name
        whose values match the indices of the `points` array.
        This is useful when `errors` is 'drop' to find out which points were dropped.

    See Also
    --------
    :func:`extract_dataframe`
    """
    convention: Convention = dataset.ems

    # Find the indexer for each given point
    indexes = numpy.array([convention.get_index_for_point(point) for point in points])

    if missing_points == 'error':
        out_of_bounds = numpy.flatnonzero(numpy.equal(indexes, None))  # type: ignore
        if len(out_of_bounds):
            raise NonIntersectingPoints(
                indices=out_of_bounds,
                points=[points[i] for i in out_of_bounds])

    # Make a DataFrame out of all point indexers
    selector_df = pandas.DataFrame([
        convention.selector_for_index(index.index)
        for index in indexes
        if index is not None])
    point_indexes = [i for i, index in enumerate(indexes) if index is not None]

    # Subset the dataset to the points
    point_ds = convention.drop_geometry()
    selector_ds = _dataframe_to_dataset(selector_df, dimension_name=point_dimension)
    point_ds = point_ds.isel(selector_ds)
    point_ds = point_ds.assign_coords({
        point_dimension: ([point_dimension], point_indexes),
    })
    return point_ds


def extract_dataframe(
    dataset: xarray.Dataset,
    dataframe: pandas.DataFrame,
    coordinate_columns: Tuple[str, str],
    *,
    point_dimension: Hashable = 'point',
    missing_points: Literal['error', 'drop', 'fill'] = 'error',
    fill_value: Any = xrdtypes.NA,
) -> xarray.Dataset:
    lon_coord, lat_coord = coordinate_columns

    points = shapely.points(numpy.c_[dataframe[lon_coord], dataframe[lat_coord]])

    point_dataset = extract_points(
        dataset, points, point_dimension=point_dimension,
        missing_points='error' if missing_points == 'error' else 'drop')
    coord_dataset = _dataframe_to_dataset(dataframe, dimension_name=point_dimension)

    join: Literal['outer', 'inner'] = 'inner' if missing_points == 'fill' else 'inner'
    point_dataset = point_dataset.merge(coord_dataset, join=join, fill_value=fill_value)
    point_dataset = point_dataset.set_coords(coordinate_columns)

    point_dataset[lon_coord].attrs.update({
        "long_name": "Longitude",
        "units": "degrees_east",
        "standard_name": "longitude",
    })
    point_dataset[lat_coord].attrs.update({
        "long_name": "Latitude",
        "units": "degrees_north",
        "standard_name": "latitude",
    })

    return point_dataset
