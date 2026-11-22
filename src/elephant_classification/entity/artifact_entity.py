from dataclasses import dataclass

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
