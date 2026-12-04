import sys
from elephant_classification.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from elephant_classification.pipeline.stage_02_data_validation import DataValidationTrainingPipeline
from elephant_classification.pipeline.stage_03_data_transformation import DataTransformationTrainingPipeline
from elephant_classification.logging.logger import logging
from elephant_classification.exception.exception import ElephantClassificationException

from elephant_classification.pipeline.stage_04_prepare_base_model import PrepareBaseModelTrainingPipeline

# Execute the complete pipeline only when main.py is run directly
if __name__ == "__main__":
    try:
        # ---------------------- Data Ingestion ---------------------- #
        STAGE_NAME = "Data Ingestion stage"

        logging.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

        data_ingestion = DataIngestionTrainingPipeline()
        data_ingestion_artifact = data_ingestion.main()

        logging.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

        print(data_ingestion_artifact)

        # ---------------------- Data Validation ---------------------- #
        STAGE_NAME = "Data Validation stage"

        logging.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

        data_validation = DataValidationTrainingPipeline()
        data_validation_artifact = data_validation.main(data_ingestion_artifact)

        logging.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

        print(data_validation_artifact)

        # ---------------------- Data Transformation ---------------------- #
        STAGE_NAME = "Data Transformation stage"

        logging.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

        data_transformation = DataTransformationTrainingPipeline()
        data_transformation_artifact = data_transformation.main(data_validation_artifact)

        logging.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

        print(data_transformation_artifact)

        # ---------------------- Prepare Base Model ---------------------- #
        STAGE_NAME = "Prepare Base Model stage"

        logging.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

        # No previous artifact is passed because this stage only prepares model architectures.
        prepare_base_model = PrepareBaseModelTrainingPipeline()
        prepare_base_model_artifact = prepare_base_model.main()

        logging.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

        print(prepare_base_model_artifact)

    except Exception as e:
        logging.exception(e)
        raise ElephantClassificationException(e, sys)