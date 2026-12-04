import os
import tensorflow as tf
from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import Conv2D, BatchNormalization, MaxPooling2D, GlobalAveragePooling2D, Rescaling, Dense, Dropout

from tensorflow.keras.applications import EfficientNetV2B0, MobileNetV3Large

from elephant_classification.entity.config_entity import PrepareBaseModelConfig
from elephant_classification.entity.artifact_entity import PrepareBaseModelArtifact


class PrepareBaseModel:

    def __init__(self, prepare_base_model_config: PrepareBaseModelConfig):

        self.config = prepare_base_model_config

    def build_custom_cnn(self):

        # Initialize the model
        model = Sequential()

        # Input Layer
        model.add(tf.keras.Input(shape=(224, 224, 3)))

        # Block 1
        model.add(Conv2D(32, (3, 3), activation='relu'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))

        # Block 2
        model.add(Conv2D(64, (3, 3), activation='relu'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))

        # Block 3
        model.add(Conv2D(128, (3, 3), activation='relu'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))

        # Block 4
        model.add(Conv2D(256, (3, 3), activation='relu'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))

        # Feature Extraction Layer
        model.add(GlobalAveragePooling2D())

        # Fully Connected Layers
        model.add(Dense(256, activation='relu'))
        model.add(Dropout(0.5))

        model.add(Dense(128, activation='relu'))
        model.add(Dropout(0.3))

        # Output Layer
        model.add(Dense(2, activation='softmax'))

        # Compile the model
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

        return model

    def build_efficientnetv2b0(self):

        # Load EfficientNetV2B0 with pretrained ImageNet weights
        base_model = EfficientNetV2B0(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet',
            include_preprocessing=False
        )

        # Freeze the pretrained layers
        base_model.trainable = False

        # Initialize the model
        model = Sequential()

        # Input Layer
        model.add(tf.keras.Input(shape=(224, 224, 3)))

        # Preprocessing Layer
        # Convert pixel values from [0, 1] to [-1, 1]
        model.add(Rescaling(scale=2.0, offset=-1.0))

        # Pretrained Model
        model.add(base_model)

        # Feature Extraction Layer
        model.add(GlobalAveragePooling2D())

        # Fully Connected Layer
        model.add(Dropout(0.3))

        # Output Layer
        model.add(Dense(2, activation='softmax'))

        # Compile the model
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

        return model   

    def build_mobilenetv3large(self):

        # Load MobileNetV3Large with pretrained ImageNet weights
        base_model = MobileNetV3Large(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet',
            include_preprocessing=False
        )

        # Freeze the pretrained layers
        base_model.trainable = False

        # Initialize the model
        model = Sequential()

        # Input Layer
        model.add(tf.keras.Input(shape=(224, 224, 3)))

        # Preprocessing Layer
        # Convert pixel values from [0, 1] to [-1, 1]
        model.add(Rescaling(scale=2.0, offset=-1.0))

        # Pretrained Model
        model.add(base_model)

        # Feature Extraction Layer
        model.add(GlobalAveragePooling2D())

        # Fully Connected Layer
        model.add(Dropout(0.3))

        # Output Layer
        model.add(Dense(2, activation='softmax'))

        # Compile the model
        model.compile(optimizer='adam',loss='sparse_categorical_crossentropy', metrics=['accuracy'])

        return model  


    def initiate_prepare_base_model(self):

        # Create the directory for saving all three models
        os.makedirs(self.config.prepare_base_model_dir, exist_ok=True)

        # Build the Custom CNN model, EfficientNetV2B0 model and MobileNetV3Large model
        custom_cnn_model = self.build_custom_cnn()
        efficientnetv2b0_model = self.build_efficientnetv2b0()
        mobilenetv3large_model = self.build_mobilenetv3large()

        # Save all three prepared models
        custom_cnn_model.save(self.config.custom_cnn_model_path)
        efficientnetv2b0_model.save(self.config.efficientnetv2b0_model_path)
        mobilenetv3large_model.save(self.config.mobilenetv3large_model_path)

        print("All three base models prepared and saved successfully.")

        # Return the paths of the prepared models
        return PrepareBaseModelArtifact(
            custom_cnn_model_path=self.config.custom_cnn_model_path,
            efficientnetv2b0_model_path=self.config.efficientnetv2b0_model_path,
            mobilenetv3large_model_path=self.config.mobilenetv3large_model_path
        ) 