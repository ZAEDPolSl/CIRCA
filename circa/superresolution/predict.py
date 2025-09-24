import numpy as np
from PIL import Image
from circa.superresolution.ISR.models import RDN
from circa.superresolution.ISR.models import RRDN
from circa.superresolution.ISR.models import Discriminator
from circa.superresolution.ISR.models import Cut_VGG19
from circa.superresolution.ISR.predict import Predictor
import os


input_dir = r"E:\bboxes\bbox_png"
output_dir = r"E:\bboxes\superresolution_bbox"
# weights_path = r"C:\Users\wprazuch\Documents\Doktorat\coray\weights\rrdn-C4-D3-G64-G064-T10-x2\2021-09-12_1648\rrdn-C4-D3-G64-G064-T10-x2_best-val_generator_loss_epoch039.hdf5"
weights_path = r"C:\Users\wprazuch\Documents\Doktorat\coray\weights\rrdn-C4-D3-G64-G064-T10-x2\2021-10-06_0727\rrdn-C4-D3-G64-G064-T10-x2_best-val_generator_loss_epoch039.hdf5"


if not os.path.exists(output_dir):
    os.makedirs(output_dir)

lr_train_patch_size = 50
layers_to_extract = [5, 9]
scale = 2
hr_train_patch_size = lr_train_patch_size * scale

model = RRDN(
    arch_params={"C": 4, "D": 3, "G": 64, "G0": 64, "T": 10, "x": scale},
    patch_size=lr_train_patch_size,
)
predictor = Predictor(
    input_dir=input_dir,
    output_dir=output_dir,
)
predictor.get_predictions(
    model,
    weights_path=weights_path,
)
