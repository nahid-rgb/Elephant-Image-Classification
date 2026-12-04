import sys

from elephant_classification.exception.exception import ElephantClassificationException
from elephant_classification.config.configuration import ConfigurationManager
from elephant_classification.components.prepare_base_model import PrepareBaseModel
from elephant_classification.logging.logger import logging


STAGE_NAME = "Prepare Base Model stage"


class PrepareBaseModelTrainingPipeline:

    def __init__(self):
        pass

    def main(self):
        """
        Execute the Prepare Base Model stage.
        """
        try:
            # Create ConfigurationManager to get the Prepare Base Model configuration
            config = ConfigurationManager()

            # Get the Prepare Base Model configuration
            prepare_base_model_config = config.get_prepare_base_model_config()

            # Initialize the Prepare Base Model component
            prepare_base_model = PrepareBaseModel(prepare_base_model_config)

            # Prepare and save all three models
            prepare_base_model_artifact = prepare_base_model.initiate_prepare_base_model()

            # Return the Prepare Base Model artifact
            return prepare_base_model_artifact

        except Exception as e:
            logging.exception(e)
            raise e


# Execute this stage independently when this file is run directly
if __name__ == "__main__":
    try:
        logging.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

        # Initialize and execute the Prepare Base Model stage
        prepare_base_model = PrepareBaseModelTrainingPipeline()
        prepare_base_model_artifact = prepare_base_model.main()

        logging.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<")

        print(prepare_base_model_artifact)

    except Exception as e:
        logging.exception(e)
        raise ElephantClassificationException(e, sys)
