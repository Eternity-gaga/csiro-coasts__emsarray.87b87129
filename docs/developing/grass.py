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
    grid_kinds = frozenset(GrassGridKind)
    default_grid_kind = GrassGridKind.field

    @classmethod
    def check_dataset(cls, dataset: xarray.Dataset) -> Optional[int]:
        """
        Check if the dataset conforms to this convention.
        Returns a specificity score if it does, None otherwise.
        """
        # Check for required variables/dimensions that indicate this is a grass grid
        required_vars = {'field', 'fence'}
        if required_vars.issubset(dataset.variables):
            return Specificity.HIGH
        return None

    def unpack_index(self, index: GrassIndex) -> Tuple[GrassGridKind, Sequence[int]]:
        """
        Unpack a packed index into its components.
        The index is already in the correct format (grid_kind, indices),
        so we just return it as-is.
        """
        return index

    def pack_index(self, grid_kind: GrassGridKind, indices: Sequence[int]) -> GrassIndex:
        """
        Pack grid kind and indices into a single index tuple.
        """
        return (grid_kind, indices)

    @cached_property
    def grid_dimensions(self) -> Dict[GrassGridKind, Sequence[Hashable]]:
        """
        Return a dictionary mapping grid kinds to their dimension names.
        """
        return {
            GrassGridKind.field: ['field_dim'],
            GrassGridKind.fence: ['fence_dim']
        }

    @cached_property
    def polygons(self) -> numpy.ndarray:
        """
        Return an array of polygons representing grid cells.
        For simplicity, we return empty array - actual implementation would
        calculate polygons based on grid coordinates.
        """
        return numpy.array([])

    def make_clip_mask(self, clip_geometry: BaseGeometry, buffer: int = 0) -> xarray.Dataset:
        """
        Create a mask dataset for clipping operations.
        Uses the clip geometry to determine which grid cells to keep.
        """
        # Create a mask based on polygon intersections
        mask = numpy.zeros(len(self.polygons), dtype=bool)
        buffered_geom = clip_geometry.buffer(buffer) if buffer else clip_geometry
        
        for i, poly in enumerate(self.polygons):
            if isinstance(poly, Polygon) and buffered_geom.intersects(poly):
                mask[i] = True
        
        # Apply blur to smooth the mask edges
        blurred_mask = blur_mask(mask)
        
        # Convert to xarray Dataset
        return xarray.Dataset({'mask': (['cell'], blurred_mask)})

    def apply_clip_mask(self, clip_mask: xarray.Dataset, work_dir: Pathish) -> xarray.Dataset:
        """
        Apply a clip mask to the dataset, saving intermediate files to work_dir.
        Returns a new dataset with the mask applied.
        """
        # In a real implementation, we would:
        # 1. Save the original dataset to work_dir
        # 2. Apply the mask to the dataset variables
        # 3. Return the masked dataset
        # For now, just return the mask as a placeholder
        return clip_mask
