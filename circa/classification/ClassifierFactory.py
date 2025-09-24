from .WholeImageClassifier import WholeImageClassifier
from .SegmentedImageClassifier import SegmentedImageClassifier


class ClassifierFactory:
    
    def get_classifier(are_lungs=True):
        
        if are_lungs:
            return SegmentedImageClassifier()
        else:
            return WholeImageClassifier()