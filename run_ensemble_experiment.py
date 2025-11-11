"""
This script provides a unified interface for running ensemble-based
neural network experiments.

It supports training, testing, and running a full experiment (both training and
testing) with a single command.
"""

import sys
import time
import copy
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

from pathlib import Path
from datetime import datetime
from torch.func import stack_module_state
from torch.utils.tensorboard import SummaryWriter

from src.common import data_utils
from src.common import print_utils
from src.common.base_model import Network
from src.training_methods.ensemble import save_utils
from src.training_methods.ensemble import train_utils
from src.training_methods.ensemble.parser_utils import EnsembleParser

def setup_experiment(args):
    """
    Set up the experiment environment.

    This function prepares the data loaders, device, model, and criterion
    based on the experiment type and objective.

    Args:
        args (argparse.Namespace): Command-line arguments.

    Returns:
        dict: A dictionary containing the setup components:
              'device', 'train_loader', 'val_loader', 'test_loader',
              'model', 'criterion', and other experiment-specific data.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataloader_kwargs = {"return_dimensions": True}

    results = {
        "device": device,
        "model": None,
        "criterion": None,
    }

    args.path_to_data = args.path_to_data / args.training_hadronic_model / args.split

    if args.split == "inner" or args.split == "outer":
        args.simplify_classes = True

    if args.simplify_classes:
        args.classes = 2

    if args.mode == "train" or args.mode == "full":
        (
            train_loader,
            val_loader,
            *other_info,
        ) = data_utils.get_training_data_loaders(
            data_path=args.path_to_data,
            sampling_method=args.sampling_method,
            hadronic_model=args.path_to_data.parent.stem,
            batch_size=args.batch_size,
            num_workers=args.workers,
            num_classes=args.classes,
            simplify_classes=args.simplify_classes,
            **dataloader_kwargs,
        )
    elif args.mode == "test":
        (
            _,
            _,
            *other_info,
        ) = data_utils.get_training_data_loaders(
            data_path=args.path_to_data,
            sampling_method=args.sampling_method,
            hadronic_model=args.path_to_data.parent.stem,
            batch_size=args.batch_size,
            num_workers=args.workers,
            num_classes=args.classes,
            simplify_classes=args.simplify_classes,
            **dataloader_kwargs,
        )

    image_dims = other_info[0]
    image_C, image_H, image_W = image_dims

    if args.mode == "train" or args.mode == "full":
        results["train_loader"] = train_loader
        results["val_loader"] = val_loader

    results["model"] = [
        Network(
            C_in=image_C,
            C=6,
            H_in=image_H,
            W_in=image_W,
            num_classes=args.classes,
        ).to(device)
        for _ in range(args.num_models)
    ]
    results["criterion"] = nn.CrossEntropyLoss().to(device)

    return results


def train(args, setup):
    """
    Trains an ensemble of models based on the provided arguments.

    Args:
        args: An argparse.Namespace object containing the experiment
              arguments.
    """
    if not torch.cuda.is_available():
        sys.exit(1)

    np.random.seed(args.seed)
    cudnn.benchmark = True
    torch.manual_seed(args.seed)
    cudnn.enabled = True
    torch.cuda.manual_seed(args.seed)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
    if args.simplify_classes:
        experiment_name = f"ensemble_{args.sampling_method}_{args.path_to_data.parent.stem}_{args.path_to_data.stem}_simplified_{timestamp}"
    else:
        experiment_name = f"ensemble_{args.sampling_method}_{args.path_to_data.parent.stem}_{args.path_to_data.stem}_{timestamp}"
    args.experiment_path = args.experiment_path / experiment_name

    training_files_path = args.experiment_path / "training_files"
    checkpoints_path = training_files_path / "checkpoints"
    best_model_path = training_files_path / "best_model"
    logs_path = training_files_path / "logs"

    checkpoints_path.mkdir(parents=True, exist_ok=True)
    best_model_path.mkdir(parents=True, exist_ok=True)
    logs_path.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=logs_path)

    hparams = {
        k: str(v) if isinstance(v, (Path, torch.device, list)) else v
        for k, v in vars(args).items()
    }

    writer.add_hparams(hparams, {})

    device = setup["device"]
    train_loader = setup["train_loader"]
    val_loader = setup["val_loader"]
    model_list = setup["model"]
    criterion = setup["criterion"]

    params, buffers = stack_module_state(model_list)
    base_model = copy.deepcopy(model_list[0]).to(device)
    optimizer = optim.SGD(list(params.values()), lr=args.learning_rate)

    trainer = train_utils.EnsembleTrainer(device, args.num_models, params, buffers)
    manager = save_utils.EnsembleManager(
        num_epochs=args.epochs,
        save_freq=args.checkpoint_freq,
        eval_freq=args.eval_freq,
        save_dir=training_files_path,
        num_models=args.num_models,
    )

    train_accs = torch.zeros(args.epochs, args.num_models)
    train_losses = torch.zeros(args.epochs, args.num_models)
    num_eval_points = (args.epochs + args.eval_freq - 1) // args.eval_freq
    val_accs = torch.zeros(num_eval_points, args.num_models)
    val_losses = torch.zeros(num_eval_points, args.num_models)

    for epoch in range(args.epochs):
        epoch_start = time.time()

        train_loss, train_acc = trainer.train_epoch(
            base_model, train_loader, criterion, optimizer, args.grad_clip, epoch
        )

        train_losses[epoch] = train_loss
        train_accs[epoch] = train_acc

        for i in range(args.num_models):
            writer.add_scalar(f"model_{i}_loss/train", train_loss[i], epoch)
            writer.add_scalar(f"model_{i}_acc/train", train_acc[i], epoch)

        epoch_duration = time.time() - epoch_start
        writer.add_scalar("epoch_duration", epoch_duration, epoch)

        if manager.should_evaluate(epoch):
            val_loss, val_acc = trainer.evaluate(
                base_model, val_loader, criterion, epoch
            )

            eval_idx = epoch // args.eval_freq
            val_losses[eval_idx] = val_loss
            val_accs[eval_idx] = val_acc

            for i in range(args.num_models):
                writer.add_scalar(f"model_{i}_loss/val", val_loss[i], epoch)
                writer.add_scalar(f"model_{i}_acc/val", val_acc[i], epoch)

            manager.save_best(
                epoch,
                params,
                buffers,
                optimizer,
                train_losses[: epoch + 1],
                train_accs[: epoch + 1],
                val_losses[: eval_idx + 1],
                val_accs[: eval_idx + 1],
            )

        loss_fmt = "{:.3f}"
        acc_fmt = "{:.1f}"

        train_loss_str = [loss_fmt.format(loss) for loss in train_loss]
        train_acc_str = [acc_fmt.format(acc * 100) for acc in train_acc]
        val_loss_str = [loss_fmt.format(loss) for loss in val_loss]
        val_acc_str = [acc_fmt.format(acc * 100) for acc in val_acc]

        msg = (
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
            eval_idx = (epoch) // args.eval_freq
            manager.save_checkpoint(
                epoch,
                params,
                buffers,
                optimizer,
                train_losses[: epoch + 1],
                train_accs[: epoch + 1],
                val_losses[: eval_idx + 1],
                val_accs[: eval_idx + 1],
            )

    writer.close()
    print(f"Finished training. Best model saved in {best_model_path}")


def test(args, setup):
    """
    Tests an ensemble of models based on the provided arguments.

    Args:
        args: An argparse.Namespace object containing the experiment
              arguments.
    """
    if not torch.cuda.is_available():
        sys.exit(1)

    if "all" in args.test_dataset:
            args.test_dataset = data_utils.discover_test_datasets(
                args.path_to_data, args.sampling_method, 
                args.first_hadronic_model, args.second_hadronic_model
            )

    device = setup["device"]
    model_list = setup["model"]
    criterion = setup["criterion"]

    best_model_path = args.experiment_path / "training_files" / "best_model"
    model_list = save_utils.load_ensemble_models(best_model_path, model_list)
    params, buffers = stack_module_state(model_list)
    base_model = copy.deepcopy(model_list[0]).to(device)

    for test_dataset_name in args.test_dataset:
        print(f"\n--- Testing on: {test_dataset_name} ---")

        test_loader = data_utils.get_testing_data_loaders(
            data_path=args.path_to_data,
            testing_dataset=test_dataset_name,
            batch_size=args.batch_size,
            num_workers=args.workers,
            num_classes=args.classes,
            simplify_classes=args.simplify_classes,
        )

        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
        test_folder_name = f"{test_dataset_name.stem}_{timestamp}"
        test_path = args.experiment_path / "test_results" / test_folder_name
        print(test_path)
        test_path.mkdir(parents=True, exist_ok=True)

        predictor = train_utils.EnsembleTrainer(
            device, args.num_models, params, buffers
        )
        targets, outputs, ids = predictor.evaluate(
            base_model, test_loader, criterion, 0, return_outputs=True
        )
        probs = F.softmax(outputs.mean(dim=0), dim=1)
        individual_probs = F.softmax(outputs, dim=2)

        results = {}

        if args.simplify_classes:
            results["original_targets"] = test_loader.dataset.data_dict["original_primary"]

        results["ids"] = ids
        results["targets"] = targets
        results["probs"] = probs
        results["individual_probs"] = individual_probs

        torch.save(results, test_path / "test_results.pt")
        print(f"Finished testing. Test results saved in {test_path}")


def main():
    """
    The main function of the script.

    It parses the command-line arguments and calls the appropriate
    function based on the specified mode.
    """
    parser = EnsembleParser()
    args = parser.parse_args()

    setup = setup_experiment(args)

    if args.mode == "train":
        train(args, setup)
    elif args.mode == "test":
        test(args, setup)
    elif args.mode == "full":
        train(args, setup)
        test(args, setup)
    else:
        print(f"Unknown mode: {args.mode}")
        sys.exit(1)


if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    duration = end_time - start_time
    formatted_time = time.strftime("%H:%M:%S", time.gmtime(duration))
    print(f"The script took {formatted_time} to run.")
