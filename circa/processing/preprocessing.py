from circa.ClassifierUtils import load_model, segment
from circa.processing.ImageProcessorFactory import (
    ImageProcessorFactory,
)
from circa.config import SEGMENTATION_MODEL_PATH


def get_preprocessed_segmented_image(raw_image):
    image_processor_segmentation = ImageProcessorFactory(True)

    image_processor_whole = ImageProcessorFactory(False)

    image_for_segmentation = image_processor_whole.process_for_segmentation(
        raw_image.copy(), enhance=True
    )

    segmentation_network = load_model(SEGMENTATION_MODEL_PATH)

    _, mask, _ = segment(image_for_segmentation, segmentation_network)

    mask = mask[0, :, :, 0]

    image, _ = image_processor_segmentation.process_for_classification(
        raw_image, mask
    )

    return image


def get_preprocessed_whole_image(raw_image):
    image_processor_whole = ImageProcessorFactory(False)

    image_for_segmentation = image_processor_whole.process_for_segmentation(
        raw_image.copy(), enhance=True
    )

    segmentation_network = load_model(SEGMENTATION_MODEL_PATH)

    _, mask, _ = segment(image_for_segmentation, segmentation_network)

    mask = mask[0, :, :, 0]

    image, _ = image_processor_whole.process_for_classification(raw_image, mask)

    return image
