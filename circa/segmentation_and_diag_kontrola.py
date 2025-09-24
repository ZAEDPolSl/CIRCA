from .ClassifierUtils import (
    fisher_results_aggregation,
    segment,
    check_input_image,
    convert_data_to_numpy,
    minmax,
)
from circa import (
    ClassifierUtils,
)
from .extraction import RadiomicFeaturesExtractorFactory as rfef
from .processing import UmapProcessorFactory as upf
import numpy as np
from flask import request
from flask_restful import Resource
import base64
import datetime
import traceback
import sys
import hashlib
from circa.classification import (
    RadiomicsClassifier,
    WholeImageClassifier,
    SegmentedImageClassifier,
    IntegratingClassifier,
    WholeUnprocessedImageClassifier,
)
from circa.segmentation import UNetSegmentationModel
from circa.superresolution.SRClassifier import SRClassifier
from PIL import Image
from skimage import transform
import io
import requests


class AnalyzeRTG(Resource):
    def init_cache(self, cache):
        self.cache = cache

        self.segmentation_model = UNetSegmentationModel(self.cache)

        self.whole_classifier = WholeImageClassifier(self.cache)
        self.classifier_segmented = SegmentedImageClassifier(self.cache)
        self.radiomics_classifier = RadiomicsClassifier(self.cache)
        self.integrating_classifier = IntegratingClassifier(self.cache)
        self.whole_unprocessed_classifier = WholeUnprocessedImageClassifier(
            self.cache
        )

        self.image_processor_segmentation = ImageProcessorFactory(True)
        self.image_processor_whole = ImageProcessorFactory(False)

        self.features_nn_factory = rfef.RadiomicFeaturesExtractorFactory(
            self.cache, "nn"
        )
        self.umap_factory = upf.UmapProcessorFactory(self.cache)
        self.sr_model = SRClassifier(self.cache)

    def __init__(self, **kwargs):

        print("Start analizy %s" % datetime.datetime.now().isoformat())

        self.cache = kwargs

        self.segmentation_model = UNetSegmentationModel(self.cache)

        self.whole_classifier = WholeImageClassifier(self.cache)
        self.classifier_segmented = SegmentedImageClassifier(self.cache)
        self.radiomics_classifier = RadiomicsClassifier(self.cache)
        self.integrating_classifier = IntegratingClassifier(self.cache)
        self.whole_unprocessed_classifier = WholeUnprocessedImageClassifier(
            self.cache
        )

        self.image_processor_segmentation = ImageProcessorFactory(True)
        self.image_processor_whole = ImageProcessorFactory(False)

        self.features_nn_factory = rfef.RadiomicFeaturesExtractorFactory(
            self.cache, "nn"
        )
        self.umap_factory = upf.UmapProcessorFactory(self.cache)
        self.sr_model = SRClassifier(self.cache)

    def decode_input_data(self, input_data, key):

        input_image = base64.b64decode(input_data.json[key])

        return input_image

    def get_final_decision(self, hull_pred, rad_pred):

        hull_pred = np.array(hull_pred)
        rad_pred = np.array(rad_pred)

        X = np.concatenate(
            (hull_pred[1:],  rad_pred[1:])
        ).reshape(1, -1)

        y_pred = self.cache["decision_tree_model"].predict_proba(X)[0]
        decision = self.cache["decision_tree_model"].predict(X)[0]

        return y_pred, decision

    def segment_image(self, image):
        def down_dims(image):
            image = image[0, :, :, 0]
            return image

        image = self.image_processor_whole.process_for_segmentation(
            image.copy(), enhance=True
        )
        _, mask, _ = segment(image, self.cache["segmentation_network"])

        mask = down_dims(mask)

        return mask

    def calculate_final_prediction(
        self, prediction_whole, prediction_segmented, is_segmentation_bad
    ):
        if is_segmentation_bad:
            final_prediction = prediction_whole
        else:
            final_prediction = fisher_results_aggregation(
                prediction_whole, prediction_segmented
            )
        return final_prediction

    def correct_prediction(self, prediction, decision):
        new_prediction = prediction.copy()
        decision2 = np.argmax(prediction)
        new_prediction[decision] = prediction[decision2]
        new_prediction[decision2] = prediction[decision]

        return new_prediction

    def check_segmentation_quality(self, raw_image, mask):

        (
            image,
            _,
        ) = self.image_processor_segmentation.process_for_classification(
            raw_image.copy(), mask
        )

        is_segmentation_bad, _ = ClassifierUtils.check_segmentation_quality(
            image
        )

        return is_segmentation_bad

    def check_bbox_quality(self, raw_image, mask):

        _, stats = self.image_processor_whole.process_for_classification(
            raw_image.copy(), mask
        )

        bbox_ratio_quality = ClassifierUtils.bbox_quality_check(stats)

        return bbox_ratio_quality, stats
    
    def check_image_quality(self, raw_image, stats):
        
        x_shape, y_shape = raw_image.shape
        
        x_shape_bbox, y_shape_bbox = stats[0]
        
        if (x_shape_bbox < 512) | (y_shape_bbox < 512):
        
            image = transform.resize(raw_image.copy(), (512, 512), preserve_range=True)
            image = self.image_processor_segmentation._processing_strategy.normalize(image, mask=None)
            image = minmax(image)
            
            low_quality = ClassifierUtils.image_quality_model_pred(
                image, x_shape, x_shape_bbox, y_shape, y_shape_bbox
            )

            return low_quality
        return False

    def umap_prediction(self, raw_image, mask):
        features = self.features_nn_factory.predict(
            raw_image.copy(), mask.copy()
        )
        umap_prediction = self.umap_factory.transform(features)
        return umap_prediction

    def subclass_prediction(self, umap_prediction, group_probabilities):
        possible_groups = ["normal", "pneumonia", "covid"]
        group = possible_groups[np.argmax(group_probabilities, axis=0)]
        sub_group = ClassifierUtils.assign_sub_type(umap_prediction, group)
        return sub_group

    def overlay_mask(self, raw_image, mask):
        '''image = self.image_processor_segmentation.process_for_segmentation(
            raw_image.copy()
        )'''
        image = self.image_processor_whole._processing_strategy.normalize(raw_image)

        return ClassifierUtils.overlay_mask(image, mask)

    def get_fancyvis(self, preds, c1, c2, lang):

        if c1 is None or c2 is None:
            return ""

        api_url = "http://fancyvis:8082/fancyVis"

        cls = "covid"

        if float(preds[0]) > float(preds[2]):
            if float(preds[0]) > float(preds[1]):
                cls = "normal"
            else:
                cls = "pneumonia"
        else:
            if float(preds[2]) > float(preds[1]):
                cls = "covid"
            else:
                cls = "pneumonia"

        data = {"new_c1": c1, "new_c2": c2, "pred_class": cls, "lang": lang}
        response = requests.post(api_url, json=data)
        r = response.json()
        i = r["image"][0]

        return i

    def input_analysis(self, input_image):
        """
        Begin analysis of CXR image.

        Parameters
        ----------
        input_image : (bytes) image read as bytes

        Returns
        -------
        (dict) collection of diagnosis and image meta information
        """

        try:

            md5 = hashlib.md5(input_image).hexdigest()
            print(md5)

            image = convert_data_to_numpy(input_image)
            input_raw_image = image.copy()
            
            # RESOLUTION CHECK
            too_low_res = ClassifierUtils.low_resolution_image(
                image.copy()  # if True --> Continue?
            )

            print('too_low_res: %s' % str(too_low_res))

            # SEGMENTATION
            _, mask = self.segmentation_model.predict(
                image.copy()
            )

            # KASPROWSKI
            mask = mask[0, :, :, 0]
            kasprowski_result = check_input_image(
                mask, self.cache["scaler"], self.cache["svm"]
            )

            print('kasprowski: %s' % str(kasprowski_result))

            # MASK RATIO CHECK
            bbox_ratio_quality, stats = self.check_bbox_quality(
                image.copy(), mask
            )

            print('bbox_ratio_quality: %s' % str(bbox_ratio_quality))

            if bbox_ratio_quality:

                # IMAGE QUALITY ASSESSMENT
                image_quality = self.check_image_quality(
                    image.copy(), stats
                )

                print('image_quality: %s' % str(image_quality))
                
                x_shape_bbox, y_shape_bbox = stats[0]
                bbox_resolution = (x_shape_bbox < 512) | (y_shape_bbox < 512)
                '''
                if not image_quality and bbox_resolution:
                    # TODO: Refactor image operations to encapsulate in sr_model.predict
                    image_rgb = gray2rgb(image.copy())
                    image_rgb = resize(image_rgb, (256, 256))
                    # SUPERRESOLUTION
                    # TODO: superres for images where too_low_res==False & bbox_ratio_quality==True & image_quality==False
                    # otherwise --> Continue?
                    image = self.sr_model.predict(image_rgb)
                    image = rgb2gray(image)
                '''
            # SEGMENTATION QUALITY
            is_segmentation_bad = self.check_segmentation_quality(
                image.copy(), mask
            )

            print('is_segmentation_bad: %s' % str(is_segmentation_bad))

            prediction_whole = self.whole_unprocessed_classifier.predict(
                image.copy()
            )

            if not is_segmentation_bad and bbox_ratio_quality and not too_low_res:
                analysis_path = "ENSEMBLE"
                prediction_radiomics = self.radiomics_classifier.predict(
                    image.copy(), mask=mask
                )

                prediction_segmented = self.classifier_segmented.predict(
                    input_raw_image.copy()
                )

                # INTEGRATED DECISION
                integrated_prediction, decision = self.get_final_decision(
                    prediction_segmented,
                    prediction_radiomics,
                )

                # CORRECTED PREDICTION
                final_prediction = self.correct_prediction(
                    integrated_prediction, decision
                )

                # UMAP PREDICTION
                umap_prediction = self.umap_prediction(image, mask=mask)

                # SUB-CLASS ASSIGMENT
                sub_group = self.subclass_prediction(
                    umap_prediction, final_prediction
                )

                # LUNG MASK OVERLAY
                image_seg_overlay = self.overlay_mask(
                    image.copy(),
                    mask=mask,
                )

                im = Image.fromarray(image_seg_overlay, mode="RGB")
                seg_byte_arr = io.BytesIO()
                im.save(seg_byte_arr, format="JPEG")
                seg_byte_arr = base64.b64encode(
                    seg_byte_arr.getvalue()
                ).decode("utf-8")

                c1 = umap_prediction[0, 0]
                c2 = umap_prediction[0, 1]

            else:
                analysis_path = "WHOLE"
                
                final_prediction = prediction_whole

                c1 = None
                c2 = None
                sub_group = ""

                # LUNG MASK OVERLAY - just a normal image
                seg_byte_arr = base64.b64encode(input_image).decode("utf-8")
            

            """
            0 - zdrowy
            1 - pneumonia
            2 - covid
            """

            partial_probabilities = {
                "whole": {
                    "covid": float(prediction_whole[2]),
                    "zdrowy": float(prediction_whole[0]),
                    "pneumonia": float(prediction_whole[1]),
                }
            }

            if not is_segmentation_bad and bbox_ratio_quality and not too_low_res:

                partial_probabilities["segmented"] = {
                    "covid": float(prediction_segmented[2]),
                    "zdrowy": float(prediction_segmented[0]),
                    "pneumonia": float(prediction_segmented[1]),
                }

                partial_probabilities["radiomics"] = {
                    "covid": float(prediction_radiomics[2]),
                    "zdrowy": float(prediction_radiomics[0]),
                    "pneumonia": float(prediction_radiomics[1]),
                }

            dataOuput = {
                "valid": "OK",
                "diag": {  # final_decision,
                    "covid": float(final_prediction[2]),
                    "zdrowy": float(final_prediction[0]),
                    "pneumonia": float(final_prediction[1]),
                },
                "partial_probabilities": partial_probabilities,
                "kasprowski": str(kasprowski_result),
                "image": base64.b64encode(input_image).decode("utf-8"),
                "image_seg": base64.b64encode(input_image).decode("utf-8"),
                "image_seg_overlay": seg_byte_arr,
                "height": 512,
                "width": 512,
                "dicom": True,
                "path": analysis_path,
                "subtype": sub_group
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

        input_image = self.decode_input_data(request, "data")

        #print(request.json)

        lang = request.json["lang"]

        return self.input_analysis(input_image, lang)


from .processing.ImageProcessorFactory import ImageProcessorFactory
