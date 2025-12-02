import argparse
import contextlib
import logging
import tempfile
from pathlib import Path
from typing import ContextManager

import emsarray
from emsarray.cli import BaseCommand
from emsarray.cli.utils import geometry_argument
from emsarray.types import Pathish

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Clip a dataset to the given geographic bounds'

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add command line arguments for the clip operation"""
        parser.add_argument(
            'input', type=Path,
            help='Path to the input netCDF file to clip')
        parser.add_argument(
            'output', type=Path,
            help='Path to save the clipped output netCDF file')
        geometry_argument(parser)

    def handle(self, options: argparse.Namespace) -> None:
        """Clip the input dataset to the specified geometry and save to output"""
        input_path: Path = options.input
        output_path: Path = options.output
        geometry = options.geometry

        logger.info("Clipping %s to geometry", input_path)
        with emsarray.open_dataset(input_path) as dataset:
            clipped = dataset.ems.clip(geometry)
            
            # Use a temporary file to ensure atomic write operation
            with tempfile.NamedTemporaryFile(
                dir=output_path.parent,
                prefix=output_path.name,
                suffix='.tmp',
            ) as temp_file:
                temp_path = Path(temp_file.name)
                clipped.to_netcdf(temp_path)
                temp_path.replace(output_path)
        
        logger.info("Saved clipped dataset to %s", output_path)
