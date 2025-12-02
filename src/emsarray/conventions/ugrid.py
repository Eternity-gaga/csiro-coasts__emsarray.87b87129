"""
Unstructured grid convention.

See Also
--------
`UGRID conventions <https://ugrid-conventions.github.io/ugrid-conventions/>`_
"""
from __future__ import annotations

import enum
import logging
import pathlib
import warnings
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass
from functools import cached_property
from typing import (
    Any, Dict, FrozenSet, Hashable, Iterable, List, Mapping, Optional,
    Sequence, Set, Tuple, cast
)

import numpy
import shapely
import xarray
from shapely.geometry.base import BaseGeometry

from emsarray import utils
from emsarray.exceptions import (
    ConventionViolationError, ConventionViolationWarning
)
from emsarray.types import Bounds, Pathish

from ._base import DimensionConvention, Specificity

logger = logging.getLogger(__name__)


def _split_coord(attr: str) -> Tuple[str, str]:
    x, y = attr.split(None, 1)
    return (x, y)


def buffer_faces(face_indices: numpy.ndarray, topology: Mesh2DTopology) -> numpy.ndarray:
    """
    When clipping a dataset to a region, including a buffer of extra faces
    around the included faces is desired. Given an array of face indices,
    :func:`buffer_faces` will find all the faces required to form this buffer
    and return a new array of face indices that include both the input faces
    and the buffer faces

    Specifically, this finds all faces that share a node with one of the
    included faces.
    """
    original_face_indices = set(face_indices.tolist())
    face_node = topology.face_node_array

    # Find all nodes for the faces
    included_nodes = set(numpy.unique(face_node[face_indices].compressed()))

    # Find all faces that are composed of any of the nodes just found
    included_faces = (
        face_index
        for face_index, node_indices in enumerate(face_node)
        # Either one of the original faces ...
        if face_index in original_face_indices
        # ... or shares a node with one of the original faces
        or bool(included_nodes.intersection(node_indices.compressed()))
    )
    return cast(numpy.ndarray, numpy.fromiter(included_faces, dtype=topology.sensible_dtype))


def mask_from_face_indices(face_indices: numpy.ndarray, topology: Mesh2DTopology) -> xarray.Dataset:
    """
    Make a mask dataset from a list of face indices.
    This mask can later be applied using :meth:`~.Convention.apply_clip_mask`.

    A mask for a UGRID dataset indicates which nodes, edges, and faces
    (collectively 'elements') to include, and their new indices. When
    elements are dropped from the dataset, to keep the remaining data
    contiguous, all elements gain new indices.

    The mask consists of three data arrays corresponding to nodes, edges,
    and faces. Each data array indicates the new index for that element, or
    whether that element should be dropped.
    """
    # Generate a new index for each element. Indices are assigned in the same
    # order as they currently exist. This means that data rows for excluded
    # elements can be dropped, and the remaining data rows will automatically
    # have the correct indices.
    fill_value = topology.sensible_fill_value
    data_vars = {}

    def new_element_indices(size: int, indices: numpy.ndarray) -> numpy.ma.MaskedArray:
        new_indices = numpy.full(
            (size,), fill_value=fill_value, dtype=topology.sensible_dtype)
        new_indices = numpy.ma.masked_array(new_indices, mask=True)
        new_indices[indices] = numpy.arange(len(indices))
        return new_indices

    # Record which old face index maps to which new face index
    data_vars['new_face_index'] = _masked_integer_data_array(
        data=new_element_indices(topology.face_count, face_indices),
        fill_value=fill_value,
        dims=['old_face_index'],
    )

    # Find all edges associated with included faces. Don't bother if the
    # dataset doesn't define an edge dimension
    if topology.has_edge_dimension:
        face_edge = topology.face_edge_array
        edge_indices = numpy.sort(numpy.unique(face_edge[face_indices].compressed()))

        # Record which old edge index maps to which new edge index
        data_vars['new_edge_index'] = _masked_integer_data_array(
            data=new_element_indices(topology.edge_count, edge_indices),
            fill_value=fill_value,
            dims=['old_edge_index'],
        )

    # Find all nodes associated with included faces
    face_node = topology.face_node_array
    node_indices = numpy.sort(numpy.unique(face_node[face_indices].compressed()))

    # Record which old node index maps to which new node index
    data_vars['new_node_index'] = _masked_integer_data_array(
        data=new_element_indices(topology.node_count, node_indices),
        fill_value=fill_value,
        dims=['old_node_index'],
    )

    # Make the mask dataset
    return xarray.Dataset(data_vars=data_vars, attrs={
        'title': 'UGRID dataset mask',
    })


def _get_start_index(connectivity: xarray.DataArray) -> int:
    """
    Get the ``start_index`` attribute from a connectivity data array,
    while checking for common error cases.
    """
    # Default to 0 if there is no start_index attribute
    if 'start_index' not in connectivity.attrs:
        return 0

    start_index = connectivity.attrs.get('start_index')

    # These are the valid values
    if start_index in {0, 1}:
        return cast(int, start_index)

    # Some datasets use the strings '0' or '1'.
    # This does not adhere to the spec but is easy to interpret
    if start_index in {'0', '1'}:
        warnings.warn(
            f"Connectivity data array {connectivity.name!r} "
            f"had string-typed start index {start_index!r}. "
            f"This attribute should be the integer {int(start_index)}, "
            f"not a string.",
            ConventionViolationWarning,
        )
        return int(start_index)

    # Anything else is incorrect
    raise ConventionViolationError(
        f"Connectivity data array {connectivity.name!r} "
        f"had invalid start index {start_index!r}"
    )


def update_connectivity(
    connectivity: xarray.DataArray,
    old_array: numpy.ndarray,
    row_indices: numpy.ndarray,
    column_values: numpy.ndarray,
    primary_dimension: Hashable,
    fill_value: int,
) -> xarray.DataArray:
    """
    Create a new connectivity variable by reindexing existing entries.
    This is used during masking to trim off unused nodes, edges, and faces.
    It preserves original dtype, any given ``start_index`` value,
    and non-standard dimension orderings.

    Parameters
    ----------

    connectivity : xarray.DataArray
        The connectivity variable to update.
        This will be one of
        :attr:`~Mesh2DTopology.edge_node_connectivity`,
        :attr:`~Mesh2DTopology.edge_face_connectivity`,
        :attr:`~Mesh2DTopology.face_node_connectivity`,
        :attr:`~Mesh2DTopology.face_edge_connectivity`, or
        :attr:`~Mesh2DTopology.face_face_connectivity`.
    old_array : numpy.ndarray
        The old connectivity array,
        the companion to the connectivity data array.
        Each row corresponds to either an edge or a face.
    row_indices : numpy.ndarray
        A one dimensional numpy masked array
        indicating which rows of ``old_array`` are to be included.
        Masked items are excluded, all other items are included.
    column_values : numpy.ndarray
        A one dimensional numpy masked array
        mapping values from ``old_array`` to their new values.
        Values to be excluded in the new array should be ``numpy.ma.masked``
    primary_dimension : Hashable
        The name of the primary dimension for this connectivity variable.
        This will be either :attr:`Mesh2DTopology.edge_dimension`
        or :attr:`Mesh2DTopology.face_dimension`.
        Each row represents data about either a edge or a face.
    fill_value : int
        The fill value to use for missing data.

    Returns
    -------

    xarray.DataArray
        A new DataArray containing the clipped and reindexed connectivity data.
    """
    logger.debug("Reindexing %r", connectivity.name)

    # Offset the column_values for one-based indexing.
    start_index = _get_start_index(connectivity)
    if start_index != 0:
        column_values = column_values + start_index

    dtype = connectivity.encoding.get('dtype', connectivity.dtype)

    if dtype.kind == 'i':
        # Ensure the fill value fits within the representable integers
        max_representable = numpy.iinfo(dtype).max
        if max_representable < fill_value:
            fill_value = max_representable

    # We need to preseve the integer dtype,
    # while also accounting for masked values.
    # xarray does not make this easy.
    # By constructing the array using new_fill_value where needed,
    # setting the dtype explicitly, and adding the _FillValue attribute,
    # xarray will cooperate.
    include_row = ~numpy.ma.getmask(row_indices)
    raw_values = numpy.array([
        [
            column_values[item] if item is not numpy.ma.masked else fill_value
            for item in row
        ]
        for row in old_array[include_row]
    ], dtype=dtype)
    values = numpy.ma.masked_equal(raw_values, fill_value)

    if connectivity.dims[1] == primary_dimension:
        values = numpy.transpose(values)
    elif primary_dimension not in connectivity.dims:
        raise ValueError("Connectivity variable does not contain primary dimension")

    return _masked_integer_data_array(
        data=values,
        fill_value=fill_value,
        dims=connectivity.dims,
        name=connectivity.name,
        attrs=connectivity.attrs,
    )


def _masked_integer_data_array(
    data: numpy.ma.MaskedArray,
    fill_value: int,
    **kwargs: Any,
) -> xarray.DataArray:
    """
    Create an :class:`xarray.DataArray` that represents
    an integer variable with a _FillValue.
    When reading such a variable from disk,
    xarray will cast it to a double
    and replace any occurrence of _FillValue with numpy.nan.
    This method replicates these actions.
    When saved to disk, a variable built using this should have
    an integer type and a _FillValue.
    """
    float_data = numpy.ma.filled(data.astype(numpy.double), numpy.nan)
    data_array = xarray.DataArray(data=float_data, **kwargs)
    data_array.encoding.update({'dtype': data.dtype, '_FillValue': fill_value})
    return data_array


class NoEdgeDimensionException(ValueError):
    """
    Raised when the dataset does not define a name for the edge dimension, and
    no dimension name can be derived from the available connectivity variables.
    """


class NoConnectivityVariableException(Exception):
    """
    Raised when the dataset does not have a particular connectivity variable
    defined.
    """


@dataclass
class Mesh2DTopology:
    """
    A helper for extracting the topology data for a 2D unstructured mesh
    dataset. The dataset will contain a dummy variable with the attribute
    ``cf_role = "mesh_topology"``. The attributes of that variable explain the
    topology of the dataset. For example, the names of the variables that store
    the coordinates for nodes can be found in the ``node_coordinates`` attribute
    as the string ``"x_variable y_variable"``.

    There are five possible connectivity variables on a UGRID dataset:
    face-node, face-edge, face-face, edge-node, and edge-face.
    Face-node is the only required variable.
    Each has a property to check whether it is defined (``has_valid_foo``),
    a property to get the variable if it is defined (``foo_connectivity``),
    and a property to get or derive a normalised connectivity array (``foo_array``):

    .. list-table::
        :header-rows: 1

        * - Attribute
          - has_valid_foo
          - foo_connectivity
          - foo_array
        * - face_node
          - :attr:`has_valid_face_node_connectivity`
          - :attr:`face_node_connectivity`
          - :attr:`face_node_array`
        * - face_edge
          - :attr:`has_valid_face_edge_connectivity`
          - :attr:`face_edge_connectivity`
          - :attr:`face_edge_array`
        * - face_face
          - :attr:`has_valid_face_face_connectivity`
          - :attr:`face_face_connectivity`
          - :attr:`face_face_array`
        * - edge_node
          - :attr:`has_valid_edge_node_connectivity`
          - :attr:`edge_node_connectivity`
          - :attr:`edge_node_array`
        * - edge_face
          - :attr:`has_valid_edge_face_connectivity`
          - :attr:`edge_face_connectivity`
          - :attr:`edge_face_array`
    """
    dataset: xarray.Dataset
    topology_key: Optional[Hashable] = None
    sensible_dtype = numpy.int32

    def __repr__(self) -> str:
        return f"<Mesh2DTopology for {self.mesh_variable.name}>"

    @cached_property
    def mesh_variable(self) -> xarray.DataArray:
        if self.topology_key is not None:
            return self.dataset[self.topology_key]
        
        for var in self.dataset.variables.values():
            if var.attrs.get('cf_role') == 'mesh_topology':
                return var
        raise ValueError("No mesh topology variable found")

    @property
    def mesh_attributes(self) -> Dict[Hashable, str]:
        return dict(self.mesh_variable.attrs)

    @cached_property
    def sensible_fill_value(self) -> int:
        max_count = max(self.node_count, self.edge_count, self.face_count)
        return int('9' * len(str(max_count)))

    @cached_property
    def _node_coordinates(self) -> Tuple[Hashable, Hashable]:
        node_coords = self.mesh_attributes['node_coordinates']
        return _split_coord(node_coords)

    @cached_property
    def _edge_coordinates(self) -> Tuple[Hashable, Hashable]:
        edge_coords = self.mesh_attributes.get('edge_coordinates', '')
        return _split_coord(edge_coords) if edge_coords else ('', '')

    @cached_property
    def _face_coordinates(self) -> Tuple[Hashable, Hashable]:
        face_coords = self.mesh_attributes.get('face_coordinates', '')
        return _split_coord(face_coords) if face_coords else ('', '')

    @property
    def node_x(self) -> xarray.DataArray:
        return self.dataset[self._node_coordinates[0]]

    @property
    def node_y(self) -> xarray.DataArray:
        return self.dataset[self._node_coordinates[1]]

    @property
    def edge_x(self) -> Optional[xarray.DataArray]:
        x_name = self._edge_coordinates[0]
        return self.dataset[x_name] if x_name else None

    @property
    def edge_y(self) -> Optional[xarray.DataArray]:
        y_name = self._edge_coordinates[1]
        return self.dataset[y_name] if y_name else None

    @property
    def face_x(self) -> Optional[xarray.DataArray]:
        x_name = self._face_coordinates[0]
        return self.dataset[x_name] if x_name else None

    @property
    def face_y(self) -> Optional[xarray.DataArray]:
        y_name = self._face_coordinates[1]
        return self.dataset[y_name] if y_name else None

    def _to_index_array(self, data_array: xarray.DataArray,
        primary_dimension: Hashable) -> numpy.ndarray:
        start_index = _get_start_index(data_array)
        values = numpy.ma.masked_invalid(data_array.values)
        if start_index != 0:
            values = values - start_index
        return values.astype(self.sensible_dtype)

    @cached_property
    def has_valid_edge_node_connectivity(self) -> bool:
        try:
            edge_node = self.edge_node_connectivity
            return (edge_node.dims[0] == self.edge_dimension and 
                    edge_node.dims[1] == self.two_dimension)
        except (KeyError, NoConnectivityVariableException):
            return False

    @cached_property
    def edge_node_connectivity(self) -> xarray.DataArray:
        try:
            return self.dataset[self.mesh_attributes['edge_node_connectivity']]
        except KeyError:
            raise NoConnectivityVariableException("No edge_node_connectivity variable")

    @cached_property
    def edge_node_array(self) -> numpy.ndarray:
        if self.has_valid_edge_node_connectivity:
            return self._to_index_array(
                self.edge_node_connectivity, self.edge_dimension)
        return self.make_edge_node_array()

    @utils.timed_func
    def make_edge_node_array(self) -> numpy.ndarray:
        face_node = self.face_node_array
        edge_node_pairs = set()
        
        for face_index, face_nodes in enumerate(face_node):
            nodes = face_nodes.compressed()
            for i in range(len(nodes)):
                edge = tuple(sorted((nodes[i], nodes[(i+1) % len(nodes)])))
                edge_node_pairs.add(edge)
        
        edge_node = numpy.array(sorted(edge_node_pairs))
        return numpy.ma.masked_array(edge_node, mask=False)

    @cached_property
    def has_valid_edge_face_connectivity(self) -> bool:
        try:
            edge_face = self.edge_face_connectivity
            return (edge_face.dims[0] == self.edge_dimension and 
                    edge_face.dims[1] == self.two_dimension)
        except (KeyError, NoConnectivityVariableException):
            return False

    @cached_property
    def edge_face_connectivity(self) -> xarray.DataArray:
        try:
            return self.dataset[self.mesh_attributes['edge_face_connectivity']]
        except KeyError:
            raise NoConnectivityVariableException("No edge_face_connectivity variable")

    @cached_property
    def edge_face_array(self) -> numpy.ndarray:
        if self.has_valid_edge_face_connectivity:
            return self._to_index_array(
                self.edge_face_connectivity, self.edge_dimension)
        return self.make_edge_face_array()

    @utils.timed_func
    def make_edge_face_array(self) -> numpy.ndarray:
        edge_face = numpy.full((self.edge_count, 2), -1, dtype=self.sensible_dtype)
        edge_node = self.edge_node_array
        
        # Build a mapping from node pairs to edge indices
        node_pair_to_edge = {
            tuple(sorted((edge_node[edge, 0], edge_node[edge, 1]))): edge
            for edge in range(self.edge_count)
        }
        
        for face_index, face_nodes in enumerate(self.face_node_array):
            nodes = face_nodes.compressed()
            for i in range(len(nodes)):
                node_a, node_b = nodes[i], nodes[(i+1) % len(nodes)]
                edge = node_pair_to_edge[tuple(sorted((node_a, node_b)))]
                
                if edge_face[edge, 0] == -1:
                    edge_face[edge, 0] = face_index
                else:
                    edge_face[edge, 1] = face_index
        
        return numpy.ma.masked_equal(edge_face, -1)

    @cached_property
    def has_valid_face_node_connectivity(self) -> bool:
        try:
            face_node = self.face_node_connectivity
            return (face_node.dims[0] == self.face_dimension and 
                    face_node.dims[1] == self.max_node_dimension)
        except (KeyError, NoConnectivityVariableException):
            return False

    @cached_property
    def face_node_connectivity(self) -> xarray.DataArray:
        try:
            return self.dataset[self.mesh_attributes['face_node_connectivity']]
        except KeyError:
            raise NoConnectivityVariableException("No face_node_connectivity variable")

    @cached_property
    def face_node_array(self) -> numpy.ndarray:
        return self._to_index_array(
            self.face_node_connectivity, self.face_dimension)

    @cached_property
    def has_valid_face_edge_connectivity(self) -> bool:
        try:
            face_edge = self.face_edge_connectivity
            return (face_edge.dims[0] == self.face_dimension and 
                    face_edge.dims[1] == self.max_node_dimension)
        except (KeyError, NoConnectivityVariableException):
            return False

    @cached_property
    def face_edge_connectivity(self) -> xarray.DataArray:
        try:
            return self.dataset[self.mesh_attributes['face_edge_connectivity']]
        except KeyError:
            raise NoConnectivityVariableException("No face_edge_connectivity variable")

    @cached_property
    def face_edge_array(self) -> numpy.ndarray:
        if self.has_valid_face_edge_connectivity:
            return self._to_index_array(
                self.face_edge_connectivity, self.face_dimension)
        return self.make_face_edge_array()

    @utils.timed_func
    def make_face_edge_array(self) -> numpy.ndarray:
        face_edge = numpy.full((self.face_count, self.max_node_count), 
                             -1, dtype=self.sensible_dtype)
        edge_node = self.edge_node_array
        
        # Build a mapping from node pairs to edge indices
        node_pair_to_edge = {
            tuple(sorted((edge_node[edge, 0], edge_node[edge, 1]))): edge
            for edge in range(self.edge_count)
        }
        
        for face_index, face_nodes in enumerate(self.face_node_array):
            nodes = face_nodes.compressed()
            for i in range(len(nodes)):
                node_a, node_b = nodes[i], nodes[(i+1) % len(nodes)]
                edge = node_pair_to_edge[tuple(sorted((node_a, node_b)))]
                face_edge[face_index, i] = edge
        
        return numpy.ma.masked_equal(face_edge, -1)

    @cached_property
    def has_valid_face_face_connectivity(self) -> bool:
        try:
            face_face = self.face_face_connectivity
            return (face_face.dims[0] == self.face_dimension and 
                    face_face.dims[1] == self.max_node_dimension)
        except (KeyError, NoConnectivityVariableException):
            return False

    @cached_property
    def face_face_connectivity(self) -> xarray.DataArray:
        try:
            return self.dataset[self.mesh_attributes['face_face_connectivity']]
        except KeyError:
            raise NoConnectivityVariableException("No face_face_connectivity variable")

    @cached_property
    def face_face_array(self) -> numpy.ndarray:
        if self.has_valid_face_face_connectivity:
            return self._to_index_array(
                self.face_face_connectivity, self.face_dimension)
        return self.make_face_face_array()

    def make_face_face_array(self) -> numpy.ndarray:
        face_face = numpy.full((self.face_count, self.max_node_count), 
                             -1, dtype=self.sensible_dtype)
        edge_face = self.edge_face_array
        
        for edge in range(self.edge_count):
            face_a, face_b = edge_face[edge, 0], edge_face[edge, 1]
            if face_b != -1:  # Only internal edges connect two faces
                # Find positions in each face's edge list
                face_a_edges = self.face_edge_array[face_a].compressed()
                face_b_edges = self.face_edge_array[face_b].compressed()
                
                pos_a = numpy.where(face_a_edges == edge)[0][0]
                pos_b = numpy.where(face_b_edges == edge)[0][0]
                
                face_face[face_a, pos_a] = face_b
                face_face[face_b, pos_b] = face_a
        
        return numpy.ma.masked_equal(face_face, -1)

    def _face_and_node_pair_iter(self) -> Iterable[Tuple[int, List[Tuple[int, int]]]]:
        for face_index, face_nodes in enumerate(self.face_node_array):
            nodes = face_nodes.compressed()
            edges = [
                (nodes[i], nodes[(i+1) % len(nodes)])
                for i in range(len(nodes))
            ]
            yield (face_index, edges)

    @cached_property
    def dimension_for_grid_kind(self) -> Dict[UGridKind, Hashable]:
        return {
            UGridKind.node: self.node_dimension,
            UGridKind.edge: self.edge_dimension,
            UGridKind.face: self.face_dimension,
        }

    @cached_property
    def two_dimension(self) -> Hashable:
        for dim in self.dataset.dims:
            if self.dataset.dims[dim] == 2:
                return dim
        return 'Two'

    @property
    def node_dimension(self) -> Hashable:
        return self.mesh_attributes.get('node_dimension', 'nNode')

    @property
    def has_edge_dimension(self) -> bool:
        try:
            return bool(self.edge_dimension)
        except NoEdgeDimensionException:
            return False

    @cached_property
    def edge_dimension(self) -> Hashable:
        if 'edge_dimension' in self.mesh_attributes:
            return self.mesh_attributes['edge_dimension']
        
        # Try to find edge dimension from connectivity variables
        for var in self.dataset.variables.values():
            if 'edge_node_connectivity' in var.attrs.get('cf_role', ''):
                return var.dims[0]
            if 'edge_face_connectivity' in var.attrs.get('cf_role', ''):
                return var.dims[0]
        
        raise NoEdgeDimensionException("No edge dimension found")

    @cached_property
    def face_dimension(self) -> Hashable:
        return self.mesh_attributes.get('face_dimension', 'nFace')

    @property
    def max_node_dimension(self) -> Hashable:
        return self.mesh_attributes.get('max_face_nodes_dimension', 'nMax_face_nodes')

    @property
    def node_count(self) -> int:
        return self.dataset.dims[self.node_dimension]

    @property
    def edge_count(self) -> int:
        return self.dataset.dims[self.edge_dimension] if self.has_edge_dimension else 0

    @property
    def face_count(self) -> int:
        return self.dataset.dims[self.face_dimension]

    @property
    def max_node_count(self) -> int:
        return self.dataset.dims[self.max_node_dimension]


class UGridKind(str, enum.Enum):
    """UGRID datasets can store data on faces, edges, or nodes."""
    face = 'face'
    edge = 'edge'
    node = 'node'


#: UGRID indices are always single integers, for all index kinds.
UGridIndex = Tuple[UGridKind, int]


class UGrid(DimensionConvention[UGridKind, UGridIndex]):
    """A :class:`.Convention` subclass to handle unstructured grid datasets.
    """

    default_grid_kind = UGridKind.face

    @classmethod
    def check_dataset(cls, dataset: xarray.Dataset) -> Optional[int]:
        """
        A UGrid dataset needs a global attribute of Conventions = 'UGRID/...',
        and a variable with attribute cf_role = 'mesh_topology'
        and topology_dimension = 2
        """
        conventions = str(dataset.attrs.get('Conventions', ''))
        if 'UGRID' not in conventions:
            return None

        topology = Mesh2DTopology(dataset)
        try:
            mesh = topology.mesh_variable
        except ValueError:
            return None

        if mesh.attrs.get('topology_dimension') != 2:
            return None

        return Specificity.HIGH

    @cached_property
    def topology(self) -> Mesh2DTopology:
        """
        The :class:`Mesh2DTopology` of this dataset - which faces connect with which edges.
        """
        return Mesh2DTopology(self.dataset)

    @cached_property
    def grid_dimensions(self) -> Dict[UGridKind, Sequence[Hashable]]:
        dimensions: Dict[UGridKind, Sequence[Hashable]] = {
            UGridKind.node: [self.topology.node_dimension],
            UGridKind.face: [self.topology.face_dimension],
        }
        if self.topology.has_edge_dimension:
            dimensions[UGridKind.edge] = [self.topology.edge_dimension]
        return dimensions

    def unpack_index(self, index: UGridIndex) -> Tuple[UGridKind, Sequence[int]]:
        return index[0], index[1:]

    def pack_index(self, grid_kind: UGridKind, indices: Sequence[int]) -> UGridIndex:
        return (grid_kind, indices[0])

    @cached_property
    def grid_kinds(self) -> FrozenSet[UGridKind]:
        items = [UGridKind.face, UGridKind.node]
        # The edge dimension is optional, not all UGRID datasets define it
        if self.topology.has_edge_dimension:
            items.append(UGridKind.edge)
        return frozenset(items)

    @cached_property
    @utils.timed_func
    def polygons(self) -> numpy.ndarray:
        """Generate list of Polygons"""
        # X,Y coords of each node
        topology = self.topology
        node_x = topology.node_x.values
        node_y = topology.node_y.values
        face_node = topology.face_node_array
        polygons = numpy.full(topology.face_count, None, dtype=numpy.object_)

        # `shapely.polygons` will make polygons with the same number of vertices.
        # UGRID polygons have arbitrary numbers of vertices.
        # Group polygons by how many vertices they have, then make them in bulk.
        polygons_of_size: Mapping[int, Dict[int, numpy.ndarray]] = defaultdict(dict)
        for index, row in enumerate(face_node):
            vertices = row.compressed()
            polygons_of_size[vertices.size][index] = numpy.c_[node_x[vertices], node_y[vertices]]

        for size, size_polygons in polygons_of_size.items():
            coords = numpy.stack(list(size_polygons.values()))
            shapely.polygons(coords, indices=list(size_polygons.keys()), out=polygons)

        return polygons

    @cached_property
    def face_centres(self) -> numpy.ndarray:
        face_x, face_y = self.topology.face_x, self.topology.face_y
        if face_x is not None and face_y is not None:
            face_centres = numpy.column_stack((face_x, face_y))
            return cast(numpy.ndarray, face_centres)
        return super().face_centres

    @cached_property
    def bounds(self) -> Bounds:
        topology = self.topology
        min_x = numpy.nanmin(topology.node_x)
        max_x = numpy.nanmax(topology.node_x)
        min_y = numpy.nanmin(topology.node_y)
        max_y = numpy.nanmax(topology.node_y)
        return (min_x, min_y, max_x, max_y)

    def make_clip_mask(
        self,
        clip_geometry: BaseGeometry,
        buffer: int = 0,
    ) -> xarray.Dataset:
        """
        Make a mask dataset from a clip geometry for this dataset.
        This mask can later be applied using :meth:`apply_clip_mask`.

        A mask for a UGRID dataset indicates which nodes, edges, and faces
        (collectively 'elements') to include, and their new indices. When
        elements are dropped from the dataset, to keep the remaining data
        contiguous, all elements gain new indices.

        The mask consists of three data arrays corresponding to nodes, edges,
        and faces. Each data array indicates the new index for that element, or
        whether that element should be dropped.

        Making a mask consists of three steps:

        * Identifying which polygons to include
        * Adding a buffer zone around these faces
        * Making a mask for the faces, edges, and nodes
        """
        # Find all faces that intersect the clip geometry
        logger.info("Making clip mask")
        face_indices = self.strtree.query(clip_geometry, predicate='intersects')
        logger.debug("Found %d intersecting faces, adding size %d buffer...", len(face_indices), buffer)

        # Include all the neighbours of the intersecting faces
        for _ in range(buffer):
            face_indices = buffer_faces(face_indices, self.topology)
        logger.debug("Total faces in mask: %d", len(face_indices))

        # Make a mask dataset
        return mask_from_face_indices(face_indices, self.topology)

    def apply_clip_mask(self, clip_mask: xarray.Dataset, work_dir: Pathish) -> xarray.Dataset:
        """
        Make a new dataset by applying a clip mask to this dataset.

        See Also
        --------
        :meth:`make_clip_mask`
        :func:`mask_from_face_indices`
        """
        logger.info("Applying clip mask")
        dataset = self.dataset
        topology = self.topology
        work_path = pathlib.Path(work_dir)

        # Each variable will be sliced and saved to a separate file in the
        # working directory, then reassembled later as a multifile dataset.
        # This list keeps track of all the individual files.
        mfdataset_paths = []

        logger.debug("Slicing topology variables...")
        # Collect all the topology variables here. These need special handling,
        # compared to data variables. The mesh variable can be reused without
        # any changes.
        topology_variables: List[xarray.DataArray] = [topology.mesh_variable]

        # This is the fill value used in the mask.
        new_fill_value = clip_mask.data_vars['new_node_index'].encoding['_FillValue']

        def integer_indices(data_array: xarray.DataArray) -> numpy.ndarray:
            masked_values = numpy.ma.masked_invalid(data_array.values)
            # numpy will emit a warning when converting an array with numpy.nan to int,
            # even if the nans are masked out.
            masked_values.data[masked_values.mask] = new_fill_value
            masked_integers: numpy.ndarray = masked_values.astype(numpy.int_)
            return masked_integers

        new_node_indices = integer_indices(clip_mask.data_vars['new_node_index'])
        new_face_indices = integer_indices(clip_mask.data_vars['new_face_index'])
        has_edges = 'new_edge_index' in clip_mask.data_vars
        if has_edges:
            new_edge_indices = integer_indices(clip_mask.data_vars['new_edge_index'])

        # Re-index the face_node_connectivity variable
        topology_variables.append(update_connectivity(
            topology.face_node_connectivity, topology.face_node_array,
            new_face_indices, new_node_indices,
            primary_dimension=topology.face_dimension, fill_value=new_fill_value))

        # Re-index each of the optional connectivity variables
        if has_edges and topology.has_valid_face_edge_connectivity:
            topology_variables.append(update_connectivity(
                topology.face_edge_connectivity, topology.face_edge_array,
                new_face_indices, new_edge_indices,
                primary_dimension=topology.edge_dimension, fill_value=new_fill_value))

        if topology.has_valid_face_face_connectivity:
            topology_variables.append(update_connectivity(
                topology.face_face_connectivity, topology.face_face_array,
                new_face_indices, new_face_indices,
                primary_dimension=topology.face_dimension, fill_value=new_fill_value))

        if has_edges and topology.has_valid_edge_face_connectivity:
            topology_variables.append(update_connectivity(
                topology.edge_face_connectivity, topology.edge_face_array,
                new_edge_indices, new_face_indices,
                primary_dimension=topology.face_dimension, fill_value=new_fill_value))

        if has_edges and topology.has_valid_edge_node_connectivity:
            topology_variables.append(update_connectivity(
                topology.edge_node_connectivity, topology.edge_node_array,
                new_edge_indices, new_node_indices,
                primary_dimension=topology.edge_dimension, fill_value=new_fill_value))

        # Save all the topology variables to one combined dataset
        topology_path = work_path / (str(topology.mesh_variable.name) + ".nc")
        topology_dataset = xarray.Dataset(
            data_vars={variable.name: variable for variable in topology_variables},
            coords=dataset.coords,
        )
        topology_dataset.to_netcdf(topology_path)
        mfdataset_paths.append(topology_path)

        topology_variable_names = list(topology_dataset.variables.keys())
        del topology_dataset
        del topology_variables

        logger.debug("Slicing data variables...")
        dimension_masks: Dict[Hashable, numpy.ndarray] = {
            topology.node_dimension: ~numpy.ma.getmask(new_node_indices),
            topology.face_dimension: ~numpy.ma.getmask(new_face_indices),
        }
        if has_edges:
            dimension_masks[topology.edge_dimension] = ~numpy.ma.getmask(new_edge_indices)
        mesh_dimensions = set(dimension_masks.keys())

        for name, data_array in dataset.data_vars.items():
            data_array_path = work_path / (str(name) + '.nc')
            if name in topology_variable_names:
                logger.debug("Skipping %r as it is a topology variable", name)

            elif set(data_array.dims).isdisjoint(mesh_dimensions):
                logger.debug("Using %r as-is, as it has no mesh dimensions", name)
                data_array = data_array.copy()
                utils.disable_default_fill_value(data_array)
                data_array.to_netcdf(data_array_path)
                mfdataset_paths.append(data_array_path)
                del data_array

            else:
                logger.debug("Slicing %r, dimensions %r", name, data_array.dims)
                # This is basically doing `data_array.isel({dimension: rows})`,
                # except that `isel` does this _very_ slowly.
                values = data_array.values
                for index, dim in enumerate(data_array.dims):
                    # For each dimension in the data array, if it is one of
                    # the dimensions that we want to subset on...
                    if dim in dimension_masks:
                        # ... make a tuple slice like (:, :, :, bool_array)
                        # where bool_array indicates which rows to include
                        slice_index = tuple([numpy.s_[:]] * index + [dimension_masks[dim]])  # type: ignore
                        values = values[slice_index]

                data_array = xarray.DataArray(data=values, dims=data_array.dims, name=name)
                utils.disable_default_fill_value(data_array)
                data_array.to_netcdf(data_array_path)
                mfdataset_paths.append(data_array_path)

                del data_array
                del values

        logger.debug("Merging individual variables...")
        new_dataset = xarray.open_mfdataset(mfdataset_paths, lock=False)
        return utils.dataset_like(dataset, new_dataset)

    def get_all_geometry_names(self) -> List[Hashable]:
        topology = self.topology

        names = [
            topology.mesh_variable.name,
            topology.face_node_connectivity.name,
            topology.node_x.name,
            topology.node_y.name,
        ]
        if topology.has_valid_face_edge_connectivity:
            names.append(topology.face_edge_connectivity.name)
        if topology.has_valid_face_face_connectivity:
            names.append(topology.face_face_connectivity.name)
        if topology.has_valid_edge_node_connectivity:
            names.append(topology.edge_node_connectivity.name)
        if topology.has_valid_edge_face_connectivity:
            names.append(topology.edge_face_connectivity.name)
        if topology.edge_x is not None:
            names.append(topology.edge_x.name)
        if topology.edge_y is not None:
            names.append(topology.edge_y.name)
        if topology.face_x is not None:
            names.append(topology.face_x.name)
        if topology.face_y is not None:
            names.append(topology.face_y.name)
        return names

    def drop_geometry(self) -> xarray.Dataset:
        dataset = super().drop_geometry()
        dataset.attrs.pop('Conventions', None)
        return dataset
