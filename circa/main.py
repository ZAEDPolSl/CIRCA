import os
import pickle
import joblib

from circa.segmentation_and_diag_kontrola import AnalyzeRTG
from circa.dicom_converter import DicomConvert

from tensorflow.keras.models import load_model, Model
from circa.config import (
    MODEL_PATH,
    SEGMENTATION_MODEL_PATH,
    WHOLE_CNN_MODEL_PATH,
    SEGMENTED_CNN_MODEL_PATH,
    INTEGRATING_CLASSIFIER_PATH,
    WHOLE_UNPROCESSED_CNN_MODEL_PATH,
    FEATURES_NN_MODEL,
    UMAP_NN_MODEL
)

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


segmentation_network = load_model(SEGMENTATION_MODEL_PATH, compile=False)
whole_image_classifier = load_model(WHOLE_CNN_MODEL_PATH)
segmented_image_classifier = load_model(SEGMENTED_CNN_MODEL_PATH)
svm = pickle.load(
    open(os.path.join(MODEL_PATH, "SVM_model_07052020.pkl"), "rb")
)
scaler_svm = pickle.load(
    open(os.path.join(MODEL_PATH, "SVM_scaler_07052020.pkl"), "rb")
)
scaler_radiomics = pickle.load(
    open(os.path.join(MODEL_PATH, "radiomics_scaler.pkl"), "rb")
)
radiomics_model = load_model(os.path.join(MODEL_PATH, "radiomics_model.h5"))
decision_tree_model = pickle.load(
    open(os.path.join(MODEL_PATH, "final_decision_model.sav"), "rb")
)
integrating_classifier = pickle.load(open(INTEGRATING_CLASSIFIER_PATH, "rb"))

whole_unprocessed_classifier = load_model(WHOLE_UNPROCESSED_CNN_MODEL_PATH)

# Features extraction model for NN based UMAP - one of models for segmented images classification made by Wojtek
# Removal of the last layer in the model
features_nn_model = load_model(FEATURES_NN_MODEL, compile=False)
features_nn_model = Model(inputs=features_nn_model.input,
                          outputs=features_nn_model.get_layer("dense").output)

umap_heart_model = joblib.load(UMAP_NN_MODEL)

cache = {
    "whole_unprocessed_classifier": whole_unprocessed_classifier,
    "segmentation_network": segmentation_network,
    "whole_image_classifier": whole_image_classifier,
    "segmented_image_classifier": segmented_image_classifier,
    "svm": svm,
    "scaler": scaler_svm,
    "rad_scaler": scaler_radiomics,
    "rad_model": radiomics_model,
    "decision_tree_model": decision_tree_model,
    "integrating_classifier": integrating_classifier,
    "features_nn_model": features_nn_model,
    "umap_heart_model": umap_heart_model
}

analyzer = AnalyzeRTG()


analyzer.init_cache(cache)

converter = DicomConvert()

converter.init_cache(cache)
