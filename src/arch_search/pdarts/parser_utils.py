

from src.common.base_parser import BaseParser

class PdartsParser(BaseParser):
    """
    A specialized parser for PDARTS (Progressive Differentiable Architecture Search)
    experiments that extends the base parser with PDARTS-specific arguments.
    
    Includes arguments for multi-stage search, architecture learning, progressive
    network growth, and operation pruning.
    """

    def __init__(self, description: str = "Run PDARTS architecture search"):
        """
        Initializes the PDARTS parser with a description and adds PDARTS-specific
        arguments.

        Args:
            description (str): A brief description of the PDARTS experiment.
        """
        super().__init__(description=description)
        self._add_pdarts_arguments()

    def _add_pdarts_arguments(self):
        """
        Adds PDARTS-specific arguments to the parser.
        """
        # Stage and layer configuration
        self.parser.add_argument(
            "--num_of_stages",
            default=3,
            type=int,
            help="Number of search stages. With each stage the network becomes deeper.",
        )
        self.parser.add_argument(
            "--layers",
            nargs="+",
            type=int,
            default=[5, 11, 17],
            help="Total number of layers. Must have num_of_stages length.",
        )
        self.parser.add_argument(
            "--num_nodes",
            type=int,
            default=4,
            help="Number of nodes inside the graph, equivalent to the number of neurons inside of the cell.",
        )

        # Architecture learning parameters
        self.parser.add_argument(
            "--arch_learning_rate",
            type=float,
            default=6e-4,
            help="Learning rate for architecture encoding.",
        )
        self.parser.add_argument(
            "--arch_weight_decay",
            type=float,
            default=1e-3,
            help="Weight decay for architecture encoding.",
        )

        # Weight decay for network parameters
        self.parser.add_argument(
            "--weight_decay",
            type=float,
            default=3e-4,
            help="Weight decay for network parameters.",
        )

        # Adam optimizer betas
        self.parser.add_argument(
            "--betas",
            type=float,
            nargs=2,
            default=[0.9, 0.999],
            help="Adam optimizer betas.",
        )

        # Dropout configuration
        self.parser.add_argument(
            "--dropout_rate",
            nargs="+",
            type=float,
            default=[0.0, 0.3, 0.6],
            help="Dropout rate of skip connect. Must have num_of_stages length.",
        )
        self.parser.add_argument(
            "--scale_factor",
            type=float,
            default=0.2,
            help="Scale factor of the dropout probability.",
        )

        # Progressive network growth
        self.parser.add_argument(
            "--add_width",
            nargs="+",
            type=int,
            default=[0, 0, 0],
            help="Add channels. Must have num_of_stages length.",
        )
        self.parser.add_argument(
            "--add_layers",
            nargs="+",
            type=int,
            default=[0, 0, 0],
            help="Add layers. Must have num_of_stages length.",
        )

        # Operation pruning configuration
        self.parser.add_argument(
            "--num_to_keep",
            nargs="+",
            type=int,
            default=[5, 3, 1],
            help="Number of edges to keep. Must have num_of_stages length.",
        )
        self.parser.add_argument(
            "--num_to_drop",
            nargs="+",
            type=int,
            default=[3, 2, 2],
            help="Number of edges to drop. Must have num_of_stages length.",
        )
        self.parser.add_argument(
            "--max_skip_connect",
            type=int,
            default=2,
            help="Number of skip connections allowed at the end of the search.",
        )

        # Training schedule
        self.parser.add_argument(
            "--eps_no_archs",
            nargs="+",
            type=int,
            default=[10, 10, 10],
            help="Number of epochs that only the weights are trained. Must have num_of_stages length.",
        )

        # Save frequency
        self.parser.add_argument(
            "--save_freq",
            type=int,
            default=10,
            help="Saving frequency for checkpoints.",
        )

    def parse_args(self):
        """
        Parses the command-line arguments, validates PDARTS-specific constraints,
        and returns them.

        Returns:
            argparse.Namespace: An object containing the parsed arguments.

        Raises:
            AssertionError: If any PDARTS-specific constraint is violated.
        """
        args = super().parse_args()
        
        # Validate that list arguments have correct length
        assert len(args.layers) == args.num_of_stages, \
            f"Length of 'layers' ({len(args.layers)}) must equal 'num_of_stages' ({args.num_of_stages})"
        assert len(args.add_width) == args.num_of_stages, \
            f"Length of 'add_width' ({len(args.add_width)}) must equal 'num_of_stages' ({args.num_of_stages})"
        assert len(args.add_layers) == args.num_of_stages, \
            f"Length of 'add_layers' ({len(args.add_layers)}) must equal 'num_of_stages' ({args.num_of_stages})"
        assert len(args.num_to_keep) == args.num_of_stages, \
            f"Length of 'num_to_keep' ({len(args.num_to_keep)}) must equal 'num_of_stages' ({args.num_of_stages})"
        assert len(args.num_to_drop) == args.num_of_stages, \
            f"Length of 'num_to_drop' ({len(args.num_to_drop)}) must equal 'num_of_stages' ({args.num_of_stages})"
        assert len(args.eps_no_archs) == args.num_of_stages, \
            f"Length of 'eps_no_archs' ({len(args.eps_no_archs)}) must equal 'num_of_stages' ({args.num_of_stages})"
        assert len(args.dropout_rate) == args.num_of_stages, \
            f"Length of 'dropout_rate' ({len(args.dropout_rate)}) must equal 'num_of_stages' ({args.num_of_stages})"
        
        return args