# > imports
import enum
from functools import cached_property
from typing import Dict, Hashable, Optional, Sequence, Tuple

import numpy
import xarray
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from emsarray.conventions import DimensionConvention, Specificity
from emsarray.masking import blur_mask
from emsarray.types import Pathish
# <


class GrassGridKind(enum.Enum):
    field = 'field'
    fence = 'fence'


GrassIndex = Tuple[GrassGridKind, Sequence[int]]


class Grass(DimensionConvention[GrassGridKind, GrassIndex]):

    #: All the grid kinds this dataset has
    grid_kinds = frozenset(GrassGridKind)

    #: Indicates the grid kind of cells
    default_grid_kind = GrassGridKind.field

    @classmethod
    def check_dataset(cls, dataset: xarray.Dataset) -> Optional[int]:
        # A Grass dataset is recognised by the 'Conventions' global attribute
        if dataset.attrs['Conventions'] == 'Grass 1.0':
            return Specificity.HIGH
        return None

    def unpack_index(self, index: GrassIndex) -> Tuple[GrassGridKind, Sequence[int]]:
        return index[0], list(index[1])

    def pack_index(self, grid_kind: GrassGridKind, indices: Sequence[int]) -> GrassIndex:
        return (grid_kind, list(indices))

    @cached_property
    def grid_dimensions(self) -> Dict[GrassGridKind, Sequence[Hashable]]:
        return {
            GrassGridKind.field: ['warp', 'weft'],
            GrassGridKind.fence: ['post'],
        }

    @cached_property
    def polygons(self) -> numpy.ndarray:
        def make_polygon_for_cell(warp: int, weft: int) -> Polygon:
            # Implementation left as an exercise for the reader
            return Polygon(...)

        return numpy.array([
            make_polygon_for_cell(warp, weft)
            for warp in range(self.dataset.dimensions['warp'])
            for weft in range(self.dataset.dimensions['weft'])
        ])

    def make_clip_mask(self, clip_geometry: BaseGeometry, buffer: int=0
        ) ->xarray.Dataset:
        """Create a mask dataset indicating which grid cells intersect with the clip geometry.
    
        Parameters
        ----------
        clip_geometry : BaseGeometry
            The geometry to clip against
        buffer : int, optional
            Buffer distance around the geometry to include, by default 0
    
        Returns
        -------
        xarray.Dataset
            A dataset with a boolean mask variable indicating which cells to include
        """
        # Get the polygons for all cells
        polygons = self.polygons
    
        # Create a buffered version of the clip geometry if needed
        if buffer > 0:
            clip_geometry = clip_geometry.buffer(buffer)
    
        # Create a boolean mask of cells that intersect with the clip geometry
        mask = numpy.array([
            polygon.intersects(clip_geometry)
            for polygon in polygons
        ]).reshape((
            self.dataset.dimensions['warp'],
            self.dataset.dimensions['weft'],
        ))
    
        # Create the output dataset with the mask
        return xarray.Dataset({
            'mask': (('warp', 'weft'), mask)
        })

    def apply_clip_mask(self, clip_mask: xarray.Dataset, work_dir: Pathish) -> xarray.Dataset:
        # You're on your own, here.
        # This depends entirely on how the mask and datasets interact.
        pass
