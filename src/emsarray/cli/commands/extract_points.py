import argparse
import logging
from pathlib import Path

import pandas

import emsarray
from emsarray.cli import BaseCommand, CommandException
from emsarray.operations import point_extraction
from emsarray.utils import to_netcdf_with_fixes

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Extract points from a dataset'
    description = """
    Extract points in a CSV file from a dataset
    and save this point file to a new dataset.
    All columns in the CSV are merged in to the new point dataset.
    """

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            'input_path', type=Path,
            help='Path to the input dataset')
        parser.add_argument(
            'points_path', type=Path,
            help='Path to the CSV file containing points to extract')
        parser.add_argument(
            'output_path', type=Path,
            help='Path to save the extracted points to')
        parser.add_argument(
            '-v', '--verbose', action='store_true',
            help='Enable verbose output')

    def handle(self, options: argparse.Namespace) -> None:
        if options.verbose:
            logger.setLevel(logging.INFO)

        logger.info("Loading dataset from %s", options.input_path)
        dataset = emsarray.open_dataset(options.input_path)

        logger.info("Loading points from %s", options.points_path)
        points = pandas.read_csv(options.points_path)

        logger.info("Extracting points...")
        extracted = point_extraction.extract_points(dataset, points)

        logger.info("Saving extracted points to %s", options.output_path)
        to_netcdf_with_fixes(extracted, options.output_path)
