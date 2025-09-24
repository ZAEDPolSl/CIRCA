from time import time

import imageio
import yaml
import numpy as np
from pathlib import Path

from circa.superresolution.ISR.utils.logger import get_logger
from circa.superresolution.ISR.utils.utils import get_timestamp


class Predictor:
    """The predictor class handles prediction, given an input model.

    Loads the images in the input directory, executes training given a model
    and saves the results in the output directory.
    Can receive a path for the weights or can let the user browse through the
    weights directory for the desired weights.

    Args:
        input_dir: string, path to the input directory.
        output_dir: string, path to the output directory.
        verbose: bool.

    Attributes:
        extensions: list of accepted image extensions.
        img_ls: list of image files in input_dir.

    Methods:
        get_predictions: given a model and a string containing the weights' path,
            runs the predictions on the images contained in the input directory and
            stores the results in the output directory.
    """

    def __init__(self, weights_path, model, verbose=True):

        self.logger = get_logger(__name__)
        if not verbose:
            self.logger.setLevel(40)

        self.weights_path = weights_path
        self.model = model
        self._load_weights()

    def _load_weights(self):
        """ Invokes the model's load weights function if any weights are provided. """
        if self.weights_path is not None:
            self.logger.info(
                "Loaded weights from \n > {}".format(self.weights_path)
            )
            # loading by name automatically excludes the vgg layers
            self.model.model.load_weights(str(self.weights_path))
        else:
            self.logger.error(
                "Error: Weights path not specified (check config file)."
            )
            raise ValueError("Weights path not specified (check config file).")

        session_config_path = self.weights_path.parent / "session_config.yml"
        if session_config_path.exists():
            conf = yaml.load(
                session_config_path.read_text(), Loader=yaml.FullLoader
            )
        else:
            self.logger.warning(
                "Could not find weights training configuration"
            )
            conf = {}
        conf.update({"pre-trained-weights": self.weights_path.name})
        return conf

    def _make_basename(self):
        """ Combines generators's name and its architecture's parameters. """

        params = [self.model.name]
        for param in np.sort(list(self.model.params.keys())):
            params.append("{g}{p}".format(g=param, p=self.model.params[param]))
        return "-".join(params)

    def _forward_pass(self, file_path):
        lr_img = imageio.imread(file_path)
        if lr_img.shape[2] == 3:
            sr_img = self.model.predict(lr_img)
            return sr_img
        else:
            self.logger.error(
                "{} is not an image with 3 channels.".format(file_path)
            )

    def predict(self, image):

        sr_img = self.model.predict(image)
        return sr_img