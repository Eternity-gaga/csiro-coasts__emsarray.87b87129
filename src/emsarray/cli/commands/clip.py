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
    help = "Clip a dataset to the given geographic bounds"

    def add_arguments(self, parser: argparse.ArgumentParser) ->None:
        """TODO: Implement this function"""
        parser.add_argument(
            'input_path', type=Path,
            help="Path to the input netCDF file")
        parser.add_argument(
            'output_path', type=Path,
            help="Path to save the clipped netCDF file")
        geometry_argument(
            parser, 'clip_geometry',
            help="Geometry to clip the dataset to")
        parser.add_argument(
            '--work-dir', type=Path,
            help="Working directory to use for temporary files")

    def handle(self, options: argparse.Namespace) -> None:
        work_context: ContextManager[Pathish]
        if options.work_dir:
            work_context = contextlib.nullcontext(options.work_dir)
        else:
            work_context = tempfile.TemporaryDirectory(prefix="emsarray-clip.")

        logger.info("Clipping %r", str(options.input_path))
        dataset = emsarray.open_dataset(options.input_path)
        with work_context as work_path:
            logger.debug("Using %r as work dir", str(work_path))
            out = dataset.ems.clip(options.clip_geometry, work_dir=work_path)
            logger.debug("Saving to %r", str(options.output_path))
            out.ems.to_netcdf(options.output_path)
        logger.info("Saved to %r", str(options.output_path))
