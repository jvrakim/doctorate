"""
This module provides a class-based approach for parsing command-line arguments
for neural network experiments.

It includes a base parser with common arguments and specialized parsers for
different training methods.
"""

import argparse
from pathlib import Path

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


class BaseParser:
    """
    A base class for parsing command-line arguments that are common across
    all experiment types (PDARTS search, training, testing).
    
    Contains arguments related to data loading, basic training parameters,
    and reproducibility.
    """

    def __init__(self, description: str):
        """
        Initializes the parser with a description.

        Args:
            description (str): A brief description of the experiment.
        """
        self.parser = argparse.ArgumentParser(
            description=description, 
            fromfile_prefix_chars="@"
        )
        self._add_common_arguments()

    def _add_common_arguments(self):
        """
        Adds common arguments to the parser that are shared across all
        experiments (PDARTS search and regular training/testing).
        """
        # Data-related arguments
        self.parser.add_argument(
            "--path_to_data",
            type=Path,
            default="./",
            help="The root directory containing all datasets.",
        )
        self.parser.add_argument(
            "--experiment_path",
            type=Path,
            help="The path to the experiment folder.",
        )
        self.parser.add_argument(
            "--sampling_method",
            type=str,
            default="none",
            choices=["none", "undersample", "stratified"],
            help="The method to use for handling class imbalance.",
        )
        self.parser.add_argument(
            "--split",
            type=str,
            default="complete",
            choices=["complete", "outer", "inner"],
            help="The data split to use for the experiment.",
        )
        self.parser.add_argument(
            "--training_hadronic_model",
            type=str,
            default="epos",
            choices=["epos", "sibyll"],
            help="The hadronic model used in the simulation of the training dataset.",
        )
        self.parser.add_argument(
            "--first_hadronic_model",
            type=str,
            default="epos",
            choices=["epos", "sibyll"],
            help="The hadronic model used in the simulation of the first dataset.",
        )
        self.parser.add_argument(
            "--eval_freq",
            type=int,
            default=1,
            help="The number of epochs between two evaluations.",
        )

        # Training hyperparameters
        self.parser.add_argument(
            "--simplify_classes",
            type=str2bool,
            default=False,
            help="Whether to simplify the classes to binary (0 vs. 1+).",
        )
        self.parser.add_argument(
            "--batch_size",
            type=int,
            default=128,
            help="The batch size for the dataloader.",
        )
        self.parser.add_argument(
            "--learning_rate",
            type=float,
            default=0.025,
            help="The initial learning rate.",
        )
        self.parser.add_argument(
            "--workers",
            type=int,
            default=2,
            help="The number of workers to load the dataset.",
        )
        self.parser.add_argument(
            "--epochs",
            type=int,
            default=500,
            help="The number of training epochs.",
        )
        self.parser.add_argument(
            "--classes",
            type=int,
            default=2,
            help="The number of classes to be predicted by the network.",
        )
        self.parser.add_argument(
            "--grad_clip",
            type=float,
            default=5,
            help="The maximum size of the gradient before clipping.",
        )

        # Reproducibility and checkpointing
        self.parser.add_argument(
            "--seed",
            type=int,
            default=0,
            help="The random seed for experiment reproducibility.",
        )
        self.parser.add_argument(
            "--checkpoint_freq",
            type=int,
            default=10,
            help="The number of epochs between two checkpoint saves.",
        )

    def parse_args(self):
        """
        Parses the command-line arguments and returns them.

        Returns:
            argparse.Namespace: An object containing the parsed arguments.
        """
        return self.parser.parse_args()


class BaseExperimentParser(BaseParser):
    """
    A specialized parser for standard neural network training and testing
    experiments that extends the base parser.
    
    Adds arguments specific to the train/test workflow including mode selection,
    experiment paths, evaluation, and testing on multiple datasets.
    """

    def __init__(self, description: str = "Run neural network experiment"):
        """
        Initializes the experiment parser with a description.

        Args:
            description (str): A brief description of the experiment.
        """
        super().__init__(description=description)
        self._add_experiment_arguments()

    def _add_experiment_arguments(self):
        """
        Adds arguments specific to training/testing experiments.
        """
        # Mode and experiment management
        self.parser.add_argument(
            "--mode",
            type=str,
            required=True,
            choices=["train", "test", "full"],
            help="The mode to run the experiment in.",
        )

        # Testing arguments
        self.parser.add_argument(
            "--test_dataset",
            nargs='*',
            type=str,
            help="One or more test dataset filenames. "
                 "Use 'all' to run on all test datasets found in the data path.",
        )

        # Data preprocessing
        self.parser.add_argument(
            "--second_hadronic_model",
            type=str,
            default="sibyll",
            choices=["epos", "sibyll"],
            help="The hadronic model used in the simulation of the second dataset.",
        )