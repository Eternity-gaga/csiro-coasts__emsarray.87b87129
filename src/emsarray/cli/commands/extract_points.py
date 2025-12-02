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
    help = "Extract points from a dataset"
    description = """
    Extract points in a CSV file from a dataset
    and save this point file to a new dataset.
    All columns in the CSV are merged in to the new point dataset.
    """

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "input_path", type=Path,
            metavar='input-dataset',
            help="Path to input netCDF4 file")
        parser.add_argument(
            'points', type=Path, metavar='points',
            help=(
                "Path to a CSV file with the points to extract"
            ))
        parser.add_argument(
            "output_path", type=Path,
            metavar='output-dataset',
            help="Path to output netCDF4 file")

        parser.add_argument(
            "-c", "--coordinate-columns", type=str, nargs=2,
            metavar=('LON', 'LAT'),
            default=("lon", "lat"),
            help=(
                "Names of the longitude and latitude columns in the CSV file. "
                "Defaults to 'lon' and 'lat'."
            ))

        parser.add_argument(
            "-d", "--point-dimension", type=str,
            metavar=('DIM'),
            default="point",
            help=(
                "Name of the new dimension to index the point data."
            ))

        parser.add_argument(
            "--missing-points",
            choices=['error', 'drop', 'fill'],
            default='error',
            help=(
                "What to do when a point does not intersect the dataset geometry. "
                "Defaults to 'error'."
            ))

    def handle(self, options: argparse.Namespace) ->None:
        """TODO: Implement this function"""
        # Load the input dataset
        dataset = emsarray.open_dataset(options.input_path)
    
        # Read the points CSV file
        points_df = pandas.read_csv(options.points)
    
        # Extract points from the dataset
        result = point_extraction(
            dataset=dataset,
            points=points_df,
            coordinate_columns=options.coordinate_columns,
            point_dimension=options.point_dimension,
            missing_points=options.missing_points,
        )
    
        # Save the result to the output path
        to_netcdf_with_fixes(result, options.output_path)
