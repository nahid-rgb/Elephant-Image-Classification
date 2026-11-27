
import os
from pathlib import Path

import tensorflow as tf
from sklearn.model_selection import train_test_split

from elephant_classification.entity.config_entity import DataTransformationConfig
from elephant_classification.entity.artifact_entity import (
    DataValidationArtifact,
    DataTransformationArtifact
)


class DataTransformation:

    def __init__(self, data_transformation_config: DataTransformationConfig):

        self.config = data_transformation_config

        self.class_names = ["African", "Asian"]

        self.class_to_index = {"African": 0, "Asian": 1 }

        self.image_size = (224, 224)
        self.batch_size = 32

        self.allowed_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")

    def get_image_paths_and_labels(self, directory):

        # Create empty lists to store image paths and labels
        image_paths = []
        labels = []

        # Loop through each class folder
        for class_name in self.class_names:

            class_path = Path(directory) / class_name

            if not class_path.is_dir():
                raise FileNotFoundError(f"Missing class folder: {class_path}")

            # Collect image paths and their corresponding labels
            for image_path in sorted(class_path.iterdir()):

                if not image_path.is_file() or image_path.suffix.lower() not in self.allowed_extensions:
                    continue

                image_paths.append(str(image_path))
                labels.append(class_name)

        return image_paths, labels

    def split_training_data(self, image_paths, labels):

        # Split training images into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            image_paths,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=labels
        )

        return X_train, X_val, y_train, y_val

    def encode_labels(self, labels):

        # Convert class names into numerical labels
        return [self.class_to_index[label] for label in labels]

    def load_and_preprocess_image(self, image_path, label):

        # Read the image file
        image = tf.io.read_file(image_path)

        # Decode the image into three color channels
        image = tf.io.decode_image(image,channels=3,expand_animations=False)

        # Height and width can vary, but the number of channels must be 3. Image 1: 500 × 400 × 3, Image 2: 800 × 600 × 3
        image.set_shape([None, None, 3])

        # Resize the image to 224 x 224
        image = tf.image.resize(image, self.image_size)

        # Normalize pixel values from 0-255 to 0-1
        image = image / 255.0

        return image, label

    def create_dataset(self, image_paths, labels, shuffle=False):

        # Create a TensorFlow dataset from image paths and labels
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
        

        # Shuffle training samples randomly
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(image_paths))

        # Load and preprocess images
        dataset = dataset.map(self.load_and_preprocess_image)

        # Divide the data into batches
        dataset = dataset.batch(self.batch_size)

        # Prepare the next batch while the current batch is being processed
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def initiate_data_transformation(self,data_validation_artifact: DataValidationArtifact):

        # Check whether data validation was successful
        if not data_validation_artifact.validation_status:
            raise ValueError("Dataset validation failed. Cannot proceed.")

        # Get training and testing image paths and labels
        image_paths, labels = self.get_image_paths_and_labels(data_validation_artifact.valid_train_file_path)

        test_image_paths, test_labels = self.get_image_paths_and_labels(data_validation_artifact.valid_test_file_path)

        # Split training data into training and validation sets
        X_train, X_val, y_train, y_val = self.split_training_data(image_paths, labels)

        # Convert class names into numerical labels
        y_train_encoded = self.encode_labels(y_train)
        y_val_encoded = self.encode_labels(y_val)
        y_test_encoded = self.encode_labels(test_labels)

        # Create training, validation and test datasets
        train_dataset = self.create_dataset(X_train, y_train_encoded, shuffle=True)

        val_dataset = self.create_dataset(X_val, y_val_encoded)

        test_dataset = self.create_dataset(test_image_paths, y_test_encoded)

        # Create the data transformation directory
        os.makedirs(self.config.data_transformation_dir, exist_ok=True)

        print("Data transformation completed successfully.")

        return DataTransformationArtifact(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            class_names=self.class_names,
            class_to_index=self.class_to_index
        )
