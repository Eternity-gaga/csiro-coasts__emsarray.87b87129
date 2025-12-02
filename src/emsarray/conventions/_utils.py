import logging
from typing import Any

import xarray

from emsarray.types import Pathish

logger = logging.getLogger(__name__)


def open_dataset(path: Pathish, **kwargs: Any) ->xarray.Dataset:
    """
    Open a dataset and determine the correct Convention implementation for it.
    If a valid Convention implementation can not be found, an error is raised.

    Parameters
    ----------
    path
        The path to the dataset to open
    kwargs
        These are passed straight through to :func:`xarray.open_dataset`.

    Returns
    -------
    xarray.Dataset
        The opened dataset

    Example
    -------

    .. code-block:: python

        import emsarray
        dataset = emsarray.open_dataset("./tests/datasets/ugrid_mesh2d.nc")

    See Also
    --------
    :func:`xarray.open_dataset`
    """
    dataset = xarray.open_dataset(path, **kwargs)
    
    # Try to find a matching convention for the dataset
    from emsarray.conventions import Convention
    convention = Convention.check_dataset(dataset)
    if convention is None:
        raise ValueError("Could not determine a valid Convention implementation for the dataset")
    
    return dataset
