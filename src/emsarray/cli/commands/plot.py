import argparse
import functools
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Text, TypeVar

import emsarray
from emsarray.cli import BaseCommand, CommandException

T = TypeVar('T')

logger = logging.getLogger(__name__)


def key_value(arg: str, value_type: Callable = str) -> Dict[str, T]:
    try:
        name, value = arg.split("=", 2)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Coordinate / dimension indexes must be given as `name=value` pairs")
    return {name: value_type(value)}


class UpdateDict(argparse.Action):
    def __init__(
        self,
        option_strings: List[str],
        dest: str,
        *,
        value_type: Callable = str,
        default: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        if default is None:
            default = {}
        type = functools.partial(key_value, value_type=value_type)
        super().__init__(
            option_strings, dest, default=default, type=type, **kwargs)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: Optional[Text] = None,
    ) -> None:
        super().__call__
        holder = getattr(namespace, self.dest, {})
        print(namespace, holder, values, option_string)
        holder.update(values)
        setattr(namespace, self.dest, holder)


class Command(BaseCommand):
    help = 'Plot a dataset variable'

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            'input_path', type=Path,
            help='Path to the input dataset')
        parser.add_argument(
            'variable', type=str,
            help='Name of the variable to plot')
        parser.add_argument(
            '--output', '-o', type=Path, default=None,
            help='Path to save the plot to (default: show plot)')
        parser.add_argument(
            '--index', '-i', action=UpdateDict, value_type=int, default={},
            help='Coordinate/dimension indexes as name=value pairs')

    def handle(self, options: argparse.Namespace) -> None:
        dataset = emsarray.open_dataset(options.input_path)
        plot = dataset.ems.plot(options.variable, **options.index)
        
        if options.output is not None:
            plot.savefig(options.output)
            logger.info("Saved plot to %s", options.output)
        else:
            plot.show()
