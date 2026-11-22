
import os
from pathlib import Path
from PIL import Image

from elephant_classification.entity.config_entity import DataValidationConfig
from elephant_classification.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact
)


class DataValidation:

    def __init__(self, data_validation_config: DataValidationConfig):

        self.config = data_validation_config
        self.expected_counts = {
            "train": {"African": 420, "Asian": 420},
            "test": {"African": 97, "Asian": 91}
        }
        self.allowed_extensions = (
            ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"
        )

        self.validation_errors = []

    def validate_all_folders(self, dataset_path):

        # Check folders and image counts
        for split, classes in self.expected_counts.items():

            for class_name, expected_count in classes.items():

                folder_path = dataset_path / split / class_name

                if not folder_path.is_dir():
                    self.validation_errors.append(f"Missing folder: {folder_path}")
                    continue

                # folder_path.iterdir() gets all items inside the folder.
                # if file.is_file() keeps only files.
                image_files = [file for file in folder_path.iterdir() if file.is_file()]

                print(f"{split}/{class_name}: {len(image_files)} images")

                if len(image_files) != expected_count:
                    self.validation_errors.append(f"Incorrect image count in {split}/{class_name}")

    def validate_all_files(self, dataset_path):

        # Check image formats and readability

        # Loop through train and test folders
        for split, classes in self.expected_counts.items():

            # Loop through African and Asian folders
            for class_name in classes:

                # Get the current class folder path
                folder_path = dataset_path / split / class_name

                # Skip if the folder does not exist
                if not folder_path.is_dir():
                    continue

                # iterdir() gets all items inside the current folder.
                for file_path in folder_path.iterdir():

                    # .suffix gets the file extension.
                    if file_path.suffix.lower() not in self.allowed_extensions:
                        self.validation_errors.append(f"Unsupported file: {file_path}")
                        continue

                    # Try opening and verifying the image
                    try:
                        with Image.open(file_path) as image:
                            image.verify()

                    # Record an error if the image is corrupted or unreadable
                    except Exception:
                        self.validation_errors.append(f"Unreadable image: {file_path}")

    def initiate_data_validation(self, data_ingestion_artifact: DataIngestionArtifact):

        dataset_path = Path(data_ingestion_artifact.dataset_dir)

        # Run validation checks
        self.validate_all_folders(dataset_path)
        self.validate_all_files(dataset_path)

        # Check validation status
        validation_status = len(self.validation_errors) == 0

        # Create data validation directory
        os.makedirs(self.config.data_validation_dir, exist_ok=True)

        # Save validation status
        with open(self.config.validation_status_file_path, "w") as file:
            file.write(str(validation_status))

            for error in self.validation_errors:
                file.write(f"\n{error}")

        # Display validation results
        if validation_status:
            print("Data validation completed successfully.")
        else:
            print("Data validation failed.")

            for error in self.validation_errors:
                print("-", error)

        return DataValidationArtifact(
            validation_status=validation_status,
            valid_train_file_path=str(dataset_path / "train"),
            valid_test_file_path=str(dataset_path / "test")
        )
