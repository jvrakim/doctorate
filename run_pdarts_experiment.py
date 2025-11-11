"""
This script provides a unified interface for running PDARTS architecture search
experiments.

The search is divided into stages, where each stage increases the depth of the
network and prunes the search space. It supports architecture search and
evaluation modes with a single command.
"""

import sys
import time
import torch
import numpy as np
import torch.nn as nn
import torch.backends.cudnn as cudnn

from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from src.common import data_utils
from src.common import print_utils
from src.arch_search.pdarts import pdarts_utils
from src.common import base_saver as save_utils
from src.arch_search.pdarts.model import Network
from src.arch_search.pdarts.genotype import PRIMITIVES
from src.arch_search.pdarts.parser_utils import PdartsParser


def setup_experiment(args):
    """
    Set up the experiment environment.

    This function prepares the data loaders, device, model components, and criterion
    based on the experiment configuration.

    Args:
        args (argparse.Namespace): Command-line arguments.

    Returns:
        dict: A dictionary containing the setup components:
              'device', 'train_loader', 'arch_loader', 'image_dims',
              'criterion', and other experiment-specific data.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataloader_kwargs = {"return_dimensions": True}

    results = {
        "device": device,
        "criterion": None,
    }

    (
        train_loader,
        arch_loader,
        *other_info,
    ) = data_utils.get_training_data_loaders(
        data_path=args.path_to_data,
        sampling_method=args.sampling_method,
        hadronic_model=args.training_hadronic_model,
        batch_size=args.batch_size,
        num_workers=args.workers,
        num_classes=args.classes,
        simplify_classes=args.simplify_classes,
        **dataloader_kwargs,
    )
    
    results["train_loader"] = train_loader
    results["arch_loader"] = arch_loader

    image_dims = other_info[0]
    image_C, image_H, image_W = image_dims
    results["image_dims"] = (image_C, image_H, image_W)
    
    results["criterion"] = nn.CrossEntropyLoss().to(device)

    return results


def search(args, setup):
    """
    Runs the PDARTS architecture search.

    Args:
        args: An argparse.Namespace object containing the experiment
              arguments.
        setup: A dictionary containing the setup components.
    """
    if not torch.cuda.is_available():
        sys.exit(1)

    np.random.seed(args.seed)
    cudnn.benchmark = True
    torch.manual_seed(args.seed)
    cudnn.enabled = True
    torch.cuda.manual_seed(args.seed)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
    experiment_name = f"pdarts_{args.sampling_method}_{args.first_hadronic_model}_{timestamp}"
    args.experiment_path = args.experiment_path / experiment_name

    search_files_path = args.experiment_path / "search_files"
    checkpoints_path = search_files_path / "checkpoints"
    architectures_path = search_files_path / "architectures"
    logs_path = search_files_path / "logs"

    checkpoints_path.mkdir(parents=True, exist_ok=True)
    architectures_path.mkdir(parents=True, exist_ok=True)
    logs_path.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=logs_path)

    device = setup["device"]
    train_loader = setup["train_loader"]
    arch_loader = setup["arch_loader"]
    criterion = setup["criterion"]
    image_C, image_H, image_W = setup["image_dims"]

    num_to_keep = args.num_to_keep
    num_to_drop = args.num_to_drop
    eps_no_archs = args.eps_no_archs
    drop_rate = args.dropout_rate
    sm_dim = -1
    epochs = args.epochs
    scale_factor = args.scale_factor
    grad_clip = args.grad_clip
    max_skip_connect = args.max_skip_connect

    trainer = pdarts_utils.ArchTrainer(device)
    manager = save_utils.Manager(
        num_epochs=epochs,
        save_freq=args.checkpoint_freq,
        eval_freq=args.eval_freq,
        save_dir=search_files_path,
    )

    nodes = args.num_nodes
    num_edges = int(nodes * (nodes + 3) / 2)
    num_op = int(len(PRIMITIVES))

    edges_operations_switches_normal = torch.ones(
        (num_edges, num_op), dtype=torch.bool
    )
    edges_operations_switches_reduce = torch.ones(
        (num_edges, num_op), dtype=torch.bool
    )

    train_accs = torch.zeros(epochs)
    train_losses = torch.zeros(epochs)
    num_eval_points = (epochs + args.eval_freq - 1) // args.eval_freq
    val_accs = torch.zeros(num_eval_points)
    val_losses = torch.zeros(num_eval_points)

    # Main architecture search loop
    for stage in range(args.num_of_stages):
        print(f"\n{'='*60}")
        print(f"Starting Stage {stage}")
        print(f"{'='*60}\n")

        model = Network(
            image_C + args.add_width[stage],
            args.classes,
            args.layers[stage] + args.add_layers[stage],
            edges_operations_switches_normal=edges_operations_switches_normal,
            edges_operations_switches_reduce=edges_operations_switches_reduce,
            p=float(drop_rate[stage]),
            H_in=image_H,
            W_in=image_W,
        )

        model = model.to(device)

        network_params = nn.ParameterList(
            [
                v
                for k, v in model.named_parameters()
                if not (
                    k.endswith("alphas_normal") or k.endswith("alphas_reduce")
                )
            ]
        )

        optimizer = torch.optim.Adam(
            network_params,
            lr=args.learning_rate,
            betas=(0.5, 0.999),
            weight_decay=args.weight_decay,
        )

        arch_optimizer = torch.optim.Adam(
            model.arch_parameters(),
            lr=args.arch_learning_rate,
            betas=(0.5, 0.999),
            weight_decay=args.arch_weight_decay,
        )

        eps_no_arch = eps_no_archs[stage]

        for epoch in range(epochs):
            epoch_start = time.time()

            if epoch < eps_no_arch:
                model.p = (
                    float(drop_rate[stage]) * (epochs - epoch - 1) / epochs
                )
                model.update_p()
                train_loss, train_acc = trainer.train_epoch(
                    model, train_loader, criterion, optimizer, grad_clip, epoch
                )

            else:
                model.p = float(drop_rate[stage]) * np.exp(
                    -(epoch - eps_no_arch) * scale_factor
                )
                model.update_p()
                train_loss, train_acc = trainer.train_arch_epoch(
                    model,
                    train_loader,
                    arch_loader,
                    criterion,
                    optimizer,
                    arch_optimizer,
                    grad_clip,
                    epoch,
                )

            train_losses[epoch] = train_loss
            train_accs[epoch] = train_acc

            writer.add_scalar(f"loss/train_stage{stage}", train_loss, epoch)
            writer.add_scalar(f"acc/train_stage{stage}", train_acc, epoch)

            epoch_duration = time.time() - epoch_start
            writer.add_scalar(f"epoch_duration_stage{stage}", epoch_duration, epoch)

            if manager.should_evaluate(epoch):
                val_loss, val_acc = trainer.evaluate(
                    model, arch_loader, criterion, epoch
                )
                
                eval_idx = epoch // args.eval_freq
                val_losses[eval_idx] = val_loss
                val_accs[eval_idx] = val_acc

                writer.add_scalar(f"loss/val_stage{stage}", val_loss, epoch)
                writer.add_scalar(f"acc/val_stage{stage}", val_acc, epoch)

            loss_fmt = "{:.3f}"
            acc_fmt = "{:.1f}"

            train_loss_str = loss_fmt.format(train_loss)
            train_acc_str = acc_fmt.format(train_acc * 100)
            val_loss_str = loss_fmt.format(val_loss)
            val_acc_str = acc_fmt.format(val_acc * 100)

            msg = (
                f"Stage {stage}\n"
                "\n"
                "Training: \n"
                f"Loss = {train_loss_str}\n"
                f"Accuracy = {train_acc_str}\n"
                "\n"
                "Validation: \n"
                f"Loss = {val_loss_str}\n"
                f"Accuracy = {val_acc_str}"
            )

            print_utils.print_msg_box(msg=msg, title=f"Epoch {epoch}")

            if manager.should_save(epoch):
                eval_idx = epoch // args.eval_freq
                manager.save_checkpoint(
                    epoch,
                    model,
                    optimizer,
                    train_losses[: epoch + 1],
                    train_accs[: epoch + 1],
                    val_losses[: eval_idx + 1],
                    val_accs[: eval_idx + 1],
                    stage,
                )

        # Save end of stage checkpoint
        eval_idx = (epochs - 1) // args.eval_freq
        manager.save_checkpoint(
            epochs - 1,
            model,
            optimizer,
            train_losses,
            train_accs,
            val_losses[: eval_idx + 1],
            val_accs[: eval_idx + 1],
            f"end_of_stage_{stage}",
        )

        # Architecture operations
        arch_param = model.arch_parameters()
        architect = pdarts_utils.Architect(
            arch_param,
            sm_dim,
            edges_operations_switches_normal,
            edges_operations_switches_reduce,
        )

        last = stage == len(num_to_keep) - 1

        edges_operations_switches_normal, edges_operations_switches_reduce = (
            architect.drop_k_operations(num_edges, num_to_drop[stage], last)
        )

        best_architecture = architect.generate_architecture(
            nodes, max_skip_connect, num_edges
        )

        # Save architecture artifacts
        torch.save(
            best_architecture,
            architectures_path / f"best_architecture_stage{stage}.pt",
        )

        torch.save(
            edges_operations_switches_normal,
            architectures_path / f"switches_normal_stage{stage}.pt",
        )
        torch.save(
            edges_operations_switches_reduce,
            architectures_path / f"switches_reduce_stage{stage}.pt",
        )

        print(f"\n{'='*60}")
        print(f"Completed Stage {stage}")
        print(f"Architecture saved to {architectures_path}")
        print(f"{'='*60}\n")

    writer.close()
    print(f"Finished architecture search. Results saved in {search_files_path}")


def main():
    """
    The main function of the script.

    It parses the command-line arguments and calls the appropriate
    function based on the specified mode.
    """
    parser = PdartsParser()
    args = parser.parse_args()

    setup = setup_experiment(args)

    search(args, setup)

if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    duration = end_time - start_time
    formatted_time = time.strftime("%H:%M:%S", time.gmtime(duration))
    print(f"The script took {formatted_time} to run.")