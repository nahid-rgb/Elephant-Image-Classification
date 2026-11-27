import sys

from elephant_classification.exception.exception import ElephantClassificationException
from elephant_classification.config.configuration import ConfigurationManager
from elephant_classification.components.data_transformation import DataTransformation
from elephant_classification.entity.artifact_entity import DataValidationArtifact
from elephant_classification.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from elephant_classification.pipeline.stage_02_data_validation import DataValidationTrainingPipeline
from elephant_classification.logging.logger import logging


STAGE_NAME = "Data Transformation stage"


class DataTransformationTrainingPipeline:

    def __init__(self):
        pass

    def main(self, data_validation_artifact: DataValidationArtifact):
        """
        Execute the Data Transformation stage.
        """
        try:
            # Create ConfigurationManager to get the Data Transformation configuration
            config = ConfigurationManager()

            # Get the Data Transformation configuration
            data_transformation_config = config.get_data_transformation_config()

            # Initialize the Data Transformation component
            data_transformation = DataTransformation(data_transformation_config)

            # Execute Data Transformation using the Data Validation artifact
            data_transformation_artifact = data_transformation.initiate_data_transformation(
                data_validation_artifact
            )

            # Return the Data Transformation artifact for the next pipeline stage
            return data_transformation_artifact

        except Exception as e:
            logging.exception(e)
            raise e


# Execute this stage independently when this file is run directly
if __name__ == "__main__":
    try:
        logging.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

        # Run Data Ingestion first
        data_ingestion = DataIngestionTrainingPipeline()
        data_ingestion_artifact = data_ingestion.main()

        # Run Data Validation using the Data Ingestion artifact
        data_validation = DataValidationTrainingPipeline()
        data_validation_artifact = data_validation.main(data_ingestion_artifact)

        # Run Data Transformation using the Data Validation artifact
        data_transformation = DataTransformationTrainingPipeline()
        data_transformation_artifact = data_transformation.main(data_validation_artifact)

        logging.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<")

        print(data_transformation_artifact)

    except Exception as e:
        logging.exception(e)
        raise ElephantClassificationException(e, sys)
