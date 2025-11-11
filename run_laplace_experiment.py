"""
This script provides a unified interface for running Laplace-based
neural network experiments.

It supports training, testing, and running a full experiment (both training and
testing) with a single command.
"""

import sys
import time
import torch
import numpy as np
import torch.nn as nn
import torch.backends.cudnn as cudnn

from pathlib import Path
from laplace import Laplace
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from src.common import data_utils
from src.common import print_utils
from src.common import base_saver as save_utils
from src.training_methods.laplace import collate
from src.training_methods.laplace import train_utils
from src.training_methods.laplace.parser_utils import LaplaceParser
from src.training_methods.laplace import model as laplace_model_module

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

    dataloader_kwargs = {
        "return_dimensions": True,
        "return_tuple": True,
        "collate_fn": collate.custom_collate_fn
    }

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

    if args.simplify_classes:
        args.classes = 2

    results["model"] = laplace_model_module.LaplaceModel(
        C_in=image_C,
        C=6,
        H_in=image_H,
        W_in=image_W,
        num_classes=args.classes,
    ).to(device)
    
    results["criterion"] = nn.CrossEntropyLoss().to(device)

    return results

def train(args, setup):
    """
    Trains a model and applies the Laplace approximation.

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
        experiment_name = f"laplace_{args.sampling_method}_{args.path_to_data.parent.stem}_{args.path_to_data.name}_simplified_{timestamp}"
    else:
        experiment_name = f"laplace_{args.sampling_method}_{args.path_to_data.parent.stem}_{args.path_to_data.name}_{timestamp}"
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
    model = setup["model"]
    criterion = setup["criterion"]

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    trainer = train_utils.LaplaceTrainer(device=device)
    manager = save_utils.Manager(
        num_epochs=args.epochs,
        save_freq=args.checkpoint_freq,
        eval_freq=args.eval_freq,
        save_dir=training_files_path,
    )

    train_accs = torch.zeros(args.epochs)
    train_losses = torch.zeros(args.epochs)
    num_eval_points = (args.epochs + args.eval_freq - 1) // args.eval_freq
    val_accs = torch.zeros(num_eval_points)
    val_losses = torch.zeros(num_eval_points)

    for epoch in range(args.epochs):
        epoch_start = time.time()

        train_loss, train_acc = trainer.train_epoch(
            model, train_loader, criterion, optimizer, args.grad_clip, epoch
        )

        train_losses[epoch] = train_loss
        train_accs[epoch] = train_acc

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("acc/train", train_acc, epoch)

        epoch_duration = time.time() - epoch_start
        writer.add_scalar("epoch_duration", epoch_duration, epoch)

        if manager.should_evaluate(epoch):
            val_loss, val_acc = trainer.evaluate(
                model, val_loader, criterion, epoch
            )

            eval_idx = epoch // args.eval_freq
            val_losses[eval_idx] = val_loss
            val_accs[eval_idx] = val_acc

            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("acc/val", val_acc, epoch)
            manager.save_best(
                epoch,
                model,
                optimizer,
                train_losses[: epoch + 1],
                train_accs[: epoch + 1],
                val_losses[: eval_idx + 1],
                val_accs[: eval_idx + 1],
            )

        loss_fmt = "{:.3f}"
        acc_fmt = "{:.1f}"

        train_loss_str = loss_fmt.format(train_loss)
        train_acc_str = acc_fmt.format(train_acc * 100)
        val_loss_str = loss_fmt.format(val_loss)
        val_acc_str = acc_fmt.format(val_acc * 100)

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
                model,
                optimizer,
                train_losses[: epoch + 1],
                train_accs[: epoch + 1],
                val_losses[: eval_idx + 1],
                val_accs[: eval_idx + 1],
            )

    path = best_model_path / "model_best.pt"
    checkpoint = torch.load(path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    la = Laplace(
        model,
        "classification",
        subset_of_weights=args.subset_of_weights,
        hessian_structure=args.hessian_structure,
    )
    la.fit(train_loader)

    la.optimize_prior_precision(
        method="gridsearch",
        pred_type="glm",
        link_approx="mc",
        val_loader=val_loader,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "laplace_state_dict": la.state_dict(),
        },
        best_model_path / "laplace_model.pt",
    )

    writer.close()
    print(f"Finished training. Best model saved in {best_model_path}")


def test(args, setup):
    """
    Tests a Laplace-approximated model.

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
    model = setup["model"]

    best_model_path = args.experiment_path / "training_files" / "best_model"
    path = best_model_path / "laplace_model.pt"
    checkpoint = torch.load(path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    la = Laplace(
        model,
        "classification",
        subset_of_weights=args.subset_of_weights,
        hessian_structure=args.hessian_structure,
    )
    la.load_state_dict(checkpoint["laplace_state_dict"])

    for test_dataset_name in args.test_dataset:
        print(f"\n--- Testing on: {test_dataset_name} ---")

        test_loader = data_utils.get_testing_data_loaders(
            data_path=args.path_to_data,
            testing_dataset=test_dataset_name,
            batch_size=args.batch_size,
            num_workers=args.workers,
            num_classes=args.classes,
            simplify_classes=args.simplify_classes,
            collate_fn=collate.custom_collate_fn,
        )

        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
        test_folder_name = f"{test_dataset_name.stem}_{timestamp}"
        test_path = args.experiment_path / "test_results" / test_folder_name
        print(test_path)
        test_path.mkdir(parents=True, exist_ok=True)

        preds = []
        targets = []
        ids = []
        for input, target, id in test_loader: 
            input = input.to(device=device)
            target = target.to(device=device)
            ids.append(id)
            preds.append(
                la.predictive_samples(input, pred_type="glm", n_samples=1000)
            )
            targets.append(target)

        predictions = torch.cat(preds, dim=1)
        targets = torch.cat(targets)

        results = {}

        if args.simplify_classes:
            results["original_targets"] = test_loader.dataset.data_dict["original_primary"]
        
        results["ids"] = np.concatenate([arr.flatten() for arr in ids])
        results["targets"] = targets
        results["predictions"] = predictions

        torch.save(results, test_path / "test_results.pt")
        print(f"Finished testing. Test results saved in {test_path}")


def main():
    """
    The main function of the script.

    It parses the command-line arguments and calls the appropriate
    function based on the specified mode.
    """
    parser = LaplaceParser()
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