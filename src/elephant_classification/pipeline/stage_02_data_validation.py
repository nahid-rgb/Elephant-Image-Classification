import sys
from elephant_classification.exception.exception import ElephantClassificationException
from elephant_classification.config.configuration import ConfigurationManager
from elephant_classification.components.data_validation import DataValidation
from elephant_classification.entity.artifact_entity import DataIngestionArtifact
from elephant_classification.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from elephant_classification.logging.logger import logging


STAGE_NAME = "Data Validation stage"


class DataValidationTrainingPipeline:
    def __init__(self):
        pass

    def main(self, data_ingestion_artifact: DataIngestionArtifact):
        """
        Execute the Data Validation stage.
        """
        try:
            # Create ConfigurationManager to get the Data Validation configuration
            config = ConfigurationManager()

            # Get the Data Validation configuration from config.yaml and config_entity.py
            data_validation_config = config.get_data_validation_config()

            # Initialize the Data Validation component with the required configuration
            data_validation = DataValidation(data_validation_config)

            # Execute Data Validation using the Data Ingestion artifact
            data_validation_artifact = data_validation.initiate_data_validation(data_ingestion_artifact)

            # Return the Data Validation artifact for the next pipeline stage
            return data_validation_artifact

        except Exception as e:
            logging.exception(e)
            raise e


# Execute this stage independently when this file is run directly
if __name__ == "__main__":
    try:
        logging.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

        # Run Data Ingestion first to get the required artifact
        data_ingestion = DataIngestionTrainingPipeline()
        data_ingestion_artifact = data_ingestion.main()

        # Initialize Data Validation and pass the Data Ingestion artifact
        data_validation = DataValidationTrainingPipeline()
        data_validation_artifact = data_validation.main(data_ingestion_artifact)

        logging.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<")

        print(data_validation_artifact)

    except Exception as e:
        logging.exception(e)
        raise ElephantClassificationException(e, sys)
