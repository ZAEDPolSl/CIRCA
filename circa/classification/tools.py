from circa.classification import (
    RadiomicsClassifier,
    SegmentedImageClassifier,
    WholeImageClassifier,
)


def predict_whole_cnn(raw_image):
    model = WholeImageClassifier()
    prediction = model.predict(raw_image)

    return prediction


def predict_segmented_cnn(raw_image):

    model = SegmentedImageClassifier()
    prediction = model.predict(raw_image)

    return prediction


def predict_radiomics_model(raw_image):
    model = RadiomicsClassifier()
    prediction = model.predict(raw_image)

    return prediction
