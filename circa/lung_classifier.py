import numpy as np
from PIL import Image
from flask import request
from flask_restful import Resource
import base64
import traceback
import sys
import cv2
import io
from skimage import measure
import skimage.morphology as morph
from .dicom_converter import DicomConvert
from .processing import ImageProcessorFactory
from .classification import ClassifierFactory
from circa.ClassifierUtils import (
    segment,
    check_input_image,
    convert_data_to_numpy,
    low_resolution_image
)


class LungClass(Resource):
    """The class responsible for checking the image validity using Kasprowski filter"""

    def __init__(self, **kwargs):

        print("Serwer wystartował bez błędów. Wersja 1.0")

        self.cache = kwargs
        self.image_processor = ImageProcessorFactory(False)

    def get_kasprowski_result(self, image):
        def down_dims(image):
            image = image[0, :, :, 0]
            return image

        _, mask, _ = segment(image, self.cache["segmentation_network"])

        mask = down_dims(mask)

        kasprowski_result = check_input_image(
            mask, self.cache["scaler"], self.cache["svm"]
        )

        return kasprowski_result[0]

    def take_input(self, input_data):

        try:

            image = convert_data_to_numpy(input_data)

            image_processor_segmentation = ImageProcessorFactory(True)

            image_seg_prepared = (
                image_processor_segmentation.process_for_segmentation(
                    image.copy(), enhance=True
                )
            )

            kasprowski_result = self.get_kasprowski_result(image_seg_prepared)

            # RESOLUTION CHECK
            too_low_res = low_resolution_image(
                image.copy()  # if True --> Continue?
            )

            # SEGMENTATION
            image_segmented, mask = self.cache['AnalyzeRTG'].segmentation_model.predict(
                image.copy()
            )

            mask = mask[0, :, :, 0]

            # MASK RATIO CHECK
            bbox_ratio_quality, stats = self.cache['AnalyzeRTG'].check_bbox_quality(
                image.copy(), mask
            )

            image_quality = self.cache['AnalyzeRTG'].check_image_quality(
                image.copy(), stats
            )

            # SEGMENTATION QUALITY
            is_segmentation_bad = self.cache['AnalyzeRTG'].check_segmentation_quality(
                image.copy(), mask
            )

            dataOuput = {
                "lung": str(kasprowski_result),
                "bbox_ratio_quality": str(bbox_ratio_quality),
                "image_quality": str(image_quality),
                "is_segmentation_bad": str(is_segmentation_bad),
                "too_low_res": str(too_low_res),
                "valid": "OK"
            }

            return dataOuput

        except:
            dataOuput = {
                "valid": "FAIL",
                "error": "Server exception:\n"
                + "".join(traceback.format_exception(*sys.exc_info())),
            }
            print(dataOuput["error"])
            return dataOuput

    def post(self):

        input_data = base64.b64decode(request.json["data"])

        return self.take_input(input_data)
