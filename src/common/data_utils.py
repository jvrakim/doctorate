"""
Provides utility functions and classes for handling data.

This module contains functions for creating data loaders, splitting datasets,
and computing statistics. It also includes the `CustomDataset` and `MultiInput`
classes for handling the specific data format of this project.
"""

import torch
from pathlib import Path
import torch.nn.functional as F
from dataclasses import dataclass
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Any, Optional


def get_class_counts(dataset: Dataset, num_classes: int) -> torch.Tensor:
    """
    Counts the number of instances for each class in a dataset.

    Args:
        dataset (Dataset): The dataset to count the class instances of.
        num_classes (int): The total number of classes.

    Returns:
        torch.Tensor: A tensor containing the counts for each class.
    """
    if isinstance(dataset, CustomDataset):
        targets = dataset.data_dict["primary_array"]
    else:
        targets = torch.tensor(
            [dataset[i]["target"] for i in range(len(dataset))]
        )

    classes, counts = torch.unique(targets, return_counts=True)
    class_counts = torch.zeros(num_classes, dtype=torch.int64)
    class_counts[classes.long()] = counts

    return class_counts

def create_binary_classification_dataset(data_dict: Dict[str, Any], conserve_original: bool = False) -> Dict[str, Any]:
    """
    Creates a binary classification dataset from the original multi-class data.
    Light class (0): proton and helium (original classes 0, 1)
    Heavy class (1): oxygen and iron (original classes 2, 3)
    
    Args:
        data_dict (Dict[str, Any]): Original data dictionary with multi-class labels
        
    Returns:
        Dict[str, Any]: New data dictionary with binary labels
    """
    original_labels = data_dict["primary_array"]

    if conserve_original:
        data_dict["original_primary"] = original_labels.clone()
    
    # Convert to binary: 0,1 -> 0 (light), 2,3 -> 1 (heavy)
    binary_labels = torch.where(original_labels < 2, 0, 1)
    data_dict["primary_array"] = binary_labels
    
    return data_dict

def compute_mean_std(array: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the mean and standard deviation of a tensor.

    Args:
        array (torch.Tensor): The input tensor.

    Returns:
        tuple: A tuple containing the mean and standard deviation of the
            tensor.
    """
    array_mean = torch.mean(array)
    array_std = torch.std(array)
    array_std[array_std == 0] = 1.0
    return array_mean, array_std


def standardize_data(
    data: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """
    Standardizes a tensor using the given mean and standard deviation.

    Args:
        data (torch.Tensor): The tensor to standardize.
        mean (torch.Tensor): The mean to use for standardization.
        std (torch.Tensor): The standard deviation to use for standardization.

    Returns:
        torch.Tensor: The standardized tensor.
    """
    return data.sub(mean).div(std)


def get_dimensions(data_dict: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Gets the dimensions of the shower plane array in a data dictionary.

    Args:
        data_dict (dict): The data dictionary.

    Returns:
        tuple: A tuple containing the number of channels, height, and width
            of the shower plane array.
    """
    C = torch.tensor(data_dict["shower_plane_array"].shape[1])
    H = torch.tensor(data_dict["shower_plane_array"].shape[2])
    W = torch.tensor(data_dict["shower_plane_array"].shape[3])
    return C, H, W


def get_training_data_loaders(
    data_path: Path,
    sampling_method: str,
    hadronic_model: str,
    batch_size: int,
    num_workers: int,
    num_classes: int,
    return_dimensions: bool = False,
    return_class_counts: bool = False,
    return_tuple: bool = False,
    simplify_classes: bool = False,
    collate_fn: Optional[callable] = None,
) -> tuple:
    """
    Creates train, validation, and test data loaders.

    Args:
        data_path (Path): The path to the folder containing the data files.
        training_dataset (str): The preffix for the training and validation
            data files.
        val_dataset (str): The preffix for the validation data files.
        batch_size (int): The batch size for the data loaders.
        num_workers (int): The number of workers for data loading.
        num_classes (int): The number of classes in the dataset.
        return_dimensions (bool, optional): Whether to return the image
            dimensions. Defaults to False.
        return_class_counts (bool, optional): Whether to return the class
            counts. Defaults to False.
        return_tuple (bool, optional): Whether to return the data as a tuple
            of (inputs, target) or a dictionary. Defaults to False.
        simplify_classes (bool, optional): Whether to simplify the classes
            to binary (light vs heavy). Defaults to True.
        collate_fn (callable, optional): The collate function to use for the
            data loaders. Defaults to None.

    Returns:
        tuple: A tuple containing the train, validation, and test data
            loaders, and optionally the image dimensions and class counts.
    """

    if sampling_method == "undersample":
        prefix = "u"
    elif sampling_method == "stratified":
        prefix = "s"

    train_name = f"{prefix}_{hadronic_model}_train_data.pt"
    val_name = f"{prefix}_{hadronic_model}_val_data.pt"

    train_path = data_path / train_name
    val_path = data_path / val_name

    train_dict = torch.load(train_path, weights_only=False)
    val_dict = torch.load(val_path, weights_only=False)

    if simplify_classes:
        # Simplify classes: 0 (proton) and 1 (helium) -> 0 (light)
        #                   2 (oxygen) and 3 (iron) -> 1 (heavy)
        train_dict = create_binary_classification_dataset(train_dict)

        val_dict = create_binary_classification_dataset(val_dict)

    train_dataset = CustomDataset(train_dict, num_classes, return_tuple)
    val_dataset = CustomDataset(val_dict, num_classes, return_tuple)

    train_loader = DataLoader(
        train_dataset,
        pin_memory=True,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        pin_memory=True,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    return_values = [train_loader, val_loader]

    if return_dimensions:
        dimensions = get_dimensions(train_dataset.data_dict)
        return_values.append(dimensions)

    if return_class_counts:
        class_counts = get_class_counts(train_dataset, num_classes)
        return_values.append(class_counts)

    return tuple(return_values)

def get_testing_data_loaders(
    data_path: Path,
    testing_dataset: str,
    batch_size: int,
    num_workers: int,
    num_classes: int,
    simplify_classes: bool = True,
    collate_fn: Optional[callable] = None,
) -> tuple:
    """
    Creates train, validation, and test data loaders.

    Args:
        data_path (Path): The path to the folder containing the data files.
        testing_dataset (str): The filename of the testing data.
        batch_size (int): The batch size for the data loaders.
        num_workers (int): The number of workers for data loading.
        num_classes (int): The number of classes in the dataset.
        simplify_classes (bool, optional): Whether to simplify the classes
            to binary (light vs heavy). Defaults to True.
        collate_fn (callable, optional): The collate function to use for the
            data loaders. Defaults to None.

    Returns:
        test_loader (Dataloader): A test data loader.
    """
    test_path = data_path / testing_dataset

    test_dict = torch.load(test_path, weights_only=False)

    if simplify_classes:
        # Simplify classes: 0 (proton) and 1 (helium) -> 0 (light)
        #                   2 (oxygen) and 3 (iron) -> 1 (heavy)
        test_dict = create_binary_classification_dataset(test_dict, conserve_original=True)

        num_classes = 2

    test_dataset = CustomDataset(test_dict, num_classes, False, True)

    test_loader = DataLoader(
        test_dataset,
        pin_memory=True,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    return test_loader

def discover_test_datasets(data_path: Path, sampling_method: str, first_hadronic_model: str, second_hadronic_model: str) -> List[str]:
    """
    Discovers all available test datasets in the given data path.

    It looks for files ending with '_test_data.pt' and returns their
    prefixes.

    Args:
        data_path (Path): The path to the folder containing the data files.

    Returns:
        List[str]: A list of test dataset name prefixes.
    """

    if sampling_method == "undersample":
        prefix = "u"
    elif sampling_method == "stratified":
        prefix = "s"
    
    test_files = data_path.glob(f'{prefix}_{first_hadronic_model}*_{second_hadronic_model}*_test_data.pt')

    return test_files

@dataclass
class MultiInput:
    """
    A container for multiple input types with GPU support.

    This class is a dataclass that holds the fully connected and CNN input
    tensors, and provides methods for moving them to a device, detaching them
    from the computation graph, and getting their properties.
    """

    fc_input: torch.Tensor
    cnn_input: torch.Tensor

    def to(self, device: str) -> "MultiInput":
        """
        Moves all tensors to the specified device.

        Args:
            device (str): The device to move the tensors to.

        Returns:
            MultiInput: A new MultiInput object with the tensors on the
                specified device.
        """
        return MultiInput(
            fc_input=self.fc_input.to(device),
            cnn_input=self.cnn_input.to(device),
        )

    def cuda(self) -> "MultiInput":
        """
        Moves all tensors to the CUDA device.

        Returns:
            MultiInput: A new MultiInput object with the tensors on the CUDA
                device.
        """
        return self.to("cuda")

    def cpu(self) -> "MultiInput":
        """
        Moves all tensors to the CPU device.

        Returns:
            MultiInput: A new MultiInput object with the tensors on the CPU
                device.
        """
        return self.to("cpu")

    def detach(self) -> "MultiInput":
        """
        Detaches all tensors from the computation graph.

        Returns:
            MultiInput: A new MultiInput object with the detached tensors.
        """
        return MultiInput(
            fc_input=self.fc_input.detach(), cnn_input=self.cnn_input.detach()
        )

    @property
    def device(self) -> torch.device:
        """
        Gets the device of the tensors.

        Returns:
            torch.device: The device of the tensors.
        """
        return self.fc_input.device

    def __len__(self) -> int:
        """
        Returns the batch size.

        Returns:
            int: The batch size.
        """
        return len(self.fc_input)

    def __getitem__(self, idx: int) -> "MultiInput":
        """
        Gets a specific sample from the batch.

        Args:
            idx (int): The index of the sample to get.

        Returns:
            MultiInput: A new MultiInput object containing the specified
                sample.
        """
        return MultiInput(
            fc_input=self.fc_input[idx], cnn_input=self.cnn_input[idx]
        )

    @property
    def shape(self) -> torch.Size:
        """
        Returns the shape of the `fc_input` tensor.

        Returns:
            torch.Size: The shape of the `fc_input` tensor.
        """
        return self.fc_input.shape


class CustomDataset(Dataset):
    """
    A custom dataset class for the project's data format.

    This class can return data as either a dictionary or a tuple of
    (inputs, target), which is useful for different models.

    Args:
        data_dict (dict): A dictionary containing the data.
        num_classes (int, optional): The number of classes in the dataset.
            If not provided, it will be inferred from the data. Defaults to
            None.
        return_tuple (bool, optional): Whether to return the data as a tuple
            of (inputs, target) or a dictionary. Defaults to False.
    """

    def __init__(
        self,
        data_dict: Dict[str, Any],
        num_classes: Optional[int] = None,
        return_tuple: bool = False,
        return_id: bool = False,
    ):
        super(CustomDataset, self).__init__()
        self.data_dict = data_dict
        self.num_classes = num_classes
        self.return_tuple = return_tuple
        self.return_id = return_id

        if self.num_classes is None:
            self.num_classes = (
                torch.max(self.data_dict["primary_array"]).item() + 1
            )

    def get_hadronic_model(self, idx: int) -> str:
        """
        Gets the hadronic model from the event ID.

        Args:
            idx (int): The index of the sample to get the hadronic model for.
        Returns:
            str: The hadronic model.
        """
        event_id = self.data_dict["sd_event_id"][idx]
        hadronic_id = event_id.split("_")[-1]
        
        hadronic_model = "epos" if hadronic_id == "1" else "sybill" if hadronic_id == "2" else None

        return hadronic_model

    def __len__(self) -> int:
        """
        Returns the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.data_dict["xmax_array"])

    def __getitem__(self, idx: int) -> Any:
        """
        Gets a sample from the dataset.

        Args:
            idx (int): The index of the sample to get.

        Returns:
            Any: The sample, either as a dictionary or a tuple.
        """

        data_dict = self.data_dict
        xmax = data_dict["xmax_array"][idx]
        primary = data_dict["primary_array"][idx]
        shower_plane = data_dict["shower_plane_array"][idx]

        if self.return_tuple:
            return (xmax, shower_plane), primary
        
        sample = {
            "fc_input": xmax,
            "cnn_input": shower_plane,
            "target": primary,
            "one_hot": F.one_hot(primary, num_classes=self.num_classes),
        }
        
        if self.return_id:
            sample["ID"] = data_dict["ID"][idx]
        
        return sample