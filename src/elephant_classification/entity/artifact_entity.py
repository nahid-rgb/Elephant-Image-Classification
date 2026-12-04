from dataclasses import dataclass
from typing import Any

@dataclass
class DataIngestionArtifact:
    """
    Store the path of the ingested Elephant image dataset.
    """
    dataset_dir: str


@dataclass
class DataValidationArtifact:
    """
    Store the result of the Data Validation stage.

    - validation_status: Whether the dataset passed all validation checks.
    - valid_train_file_path: Path of the validated training dataset.
    - valid_test_file_path: Path of the validated testing dataset.
    """
    validation_status: bool
    valid_train_file_path: str
    valid_test_file_path: str


@dataclass
class DataTransformationArtifact:
    """
    Store the TensorFlow datasets created during data transformation.
    Any for the dataset types so this file does not need to import TensorFlow just for type annotations.
    Any means that a variable can contain any type of object.
    """
    train_dataset: Any
    val_dataset: Any
    test_dataset: Any
    class_names: list
    class_to_index: dict


@dataclass
class PrepareBaseModelArtifact:
    """
    Store the paths of the three prepared models.
    """
    custom_cnn_model_path: str
    efficientnetv2b0_model_path: str
    mobilenetv3large_model_path: str    