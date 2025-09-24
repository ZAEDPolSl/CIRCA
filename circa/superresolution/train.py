from circa.superresolution.ISR.models import RRDN, RDN
from circa.superresolution.ISR.models import Discriminator
from circa.superresolution.ISR.models import Cut_VGG19
from circa.superresolution.ISR.train import Trainer
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

lr_train_patch_size = 40
layers_to_extract = [5, 7]
scale = 2
hr_train_patch_size = lr_train_patch_size * scale
n_validation = 30 * 10

rrdn = RRDN(
    arch_params={"C": 4, "D": 3, "G": 64, "G0": 64, "T": 10, "x": scale},
    patch_size=lr_train_patch_size,
)
f_ext = Cut_VGG19(
    patch_size=hr_train_patch_size, layers_to_extract=layers_to_extract
)
discr = Discriminator(patch_size=hr_train_patch_size, kernel_size=3)

loss_weights = {
    "generator": 1.0,
    "feature_extractor": 0.0,
    "discriminator": 0.0,
}
losses = {
    "generator": "mae",
    "feature_extractor": "mse",
    "discriminator": "binary_crossentropy",
}

log_dirs = {"logs": "./logs", "weights": "./weights"}

learning_rate = {
    "initial_value": 0.0004,
    "decay_factor": 0.5,
    "decay_frequency": 30,
}

flatness = {"min": 0.0, "max": 0.15, "increase": 0.01, "increase_frequency": 5}

trainer = Trainer(
    generator=rrdn,
    discriminator=discr,
    feature_extractor=f_ext,
    lr_train_dir=r"D:\Circa\Dane Superresolution\cropped\data\train\x_jpg_augmented",
    hr_train_dir=r"D:\Circa\Dane Superresolution\cropped\data\train\y_jpg_augmented",
    lr_valid_dir=r"D:\Circa\Dane Superresolution\cropped\data\val\x_jpg_augmented",
    hr_valid_dir=r"D:\Circa\Dane Superresolution\cropped\data\val\y_jpg_augmented",
    loss_weights=loss_weights,
    learning_rate=learning_rate,
    flatness=flatness,
    dataname="image_dataset",
    log_dirs=log_dirs,
    weights_generator=None,
    weights_discriminator=None,
    n_validation=n_validation,
)


trainer.train(
    epochs=40,
    steps_per_epoch=100 * 5 * 2,
    batch_size=16,
    monitored_metrics={"val_PSNR_Y": "max", "val_generator_loss": "min"},
)
