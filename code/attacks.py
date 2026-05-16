import torch
import torch.nn as nn
import numpy as np
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import (
    HopSkipJump,
    BoundaryAttack,
    SignOPTAttack,
    ProjectedGradientDescent
)

class Float32Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x.float())

def get_art_classifier(model, n_classes=1000):
    wrapped = Float32Wrapper(model)
    classifier = PyTorchClassifier(
        model=wrapped,
        loss=nn.CrossEntropyLoss(),
        input_shape=(3, 224, 224),
        nb_classes=n_classes,
        clip_values=(0.0, 1.0),
        channels_first=True,
    )
    return classifier

def get_attack(attack_name, classifier, eps=0.05):
    if attack_name == "pgd":
        return ProjectedGradientDescent(
            estimator=classifier,
            eps=eps,
            eps_step=eps/10,
            max_iter=50,
            verbose=False,
        )
    elif attack_name == "hopskipjump":
        return HopSkipJump(
            classifier=classifier,
            targeted=False,
            max_iter=20,       # reduced from 50
            max_eval=500,      # reduced from 1000
            init_eval=50,      # reduced from 100
            verbose=False,
        )
    elif attack_name == "boundary":
        return BoundaryAttack(
            estimator=classifier,
            targeted=False,
            max_iter=50,      # reduced from 1000
            epsilon=eps,
            verbose=False,
        )
    elif attack_name == "signopt":
        return SignOPTAttack(
            estimator=classifier,
            targeted=False,
            epsilon=eps,
            max_iter=50,      # reduced from 1000
            verbose=False,
        )
    else:
        raise ValueError(f"Unknown attack: {attack_name}")

ATTACKS = ["pgd", "hopskipjump", "boundary", "signopt"]

if __name__ == "__main__":
    from models import get_model
    from datasets import get_dataset

    model = get_model("vit_small_patch16_224")
    loader, n_classes, label_map = get_dataset("imagenette", n_samples=10)
    classifier = get_art_classifier(model, n_classes=1000)

    x, y = next(iter(loader))
    x_np = x.numpy().astype(np.float32)
    true_imagenet = label_map[y.item()]

    print(f"True label (folder): {y.item()}, True label (imagenet): {true_imagenet}")
    print(f"Clean prediction: {np.argmax(classifier.predict(x_np), axis=1)[0]}")

    for attack_name in ATTACKS:
        print(f"\nTesting {attack_name}...")
        attack = get_attack(attack_name, classifier, eps=0.05)
        x_adv = attack.generate(x=x_np)
        pred = np.argmax(classifier.predict(x_adv), axis=1)[0]
        perturb = np.max(np.abs(x_adv - x_np))
        print(f"  Adversarial prediction: {pred}")
        print(f"  Success: {pred != true_imagenet}")
        print(f"  Max perturbation: {perturb:.4f}")
