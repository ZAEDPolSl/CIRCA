from abc import ABC, abstractmethod
import tensorflow as tf

class IClassifier(ABC):

    @abstractmethod
    def build_model(self, path):
        pass
    
    @abstractmethod
    def preprocess(self, image):
        pass
    
    @abstractmethod
    def log(self):
        pass