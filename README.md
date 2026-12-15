# Adversarial Attack Generation Techniques

## Introduction

PyTorch implementations of adversarial attacks: L-BFGS, FGSM, I-FGSM, MI-FGSM, DeepFool, C&W, JSMA, and One-Pixel.

### Examples

#### FGSM

| Untargeted                               | Targeted                               |
|------------------------------------------|----------------------------------------|
| ![nt-no.png](docs/assets/FGSM/nt-no.png) | ![t-no.png](docs/assets/FGSM/t-no.png) |

#### One-Pixel

| One pixel                                     | Multiple pixels                                 |
|-----------------------------------------------|-------------------------------------------------|
| ![nt-no.png](docs/assets/ONE-PIXEL/nt-no.png) | ![nt-yes.png](docs/assets/ONE-PIXEL/nt-yes.png) |

#### More Examples

More examples are available in [docs/assets](docs/assets).

## File Overview

```text
├── attack/         # Attack implementations
├── contrast/       # Scripts for generating adversarial examples
├── datasets/       # Default dataset location
├── output/         # Generated images
├── parameter/      # Classifier checkpoints
├── tensorboard/    # Training logs
├── classifier.py   # Classifier
├── dataset.py      # Dataset loading
└── train.py        # Classifier training
```

## Train a Classifier

Train a ResNet-18 classifier on CIFAR-10:

```shell
# Download CIFAR-10 and train for one epoch with a smaller batch
python train.py --model resnet18 --download -e 1 -b 64

# Train for longer, optionally initializing from timm pretrained weights
python train.py --model resnet18 --pretrained --download -e 100 -b 64

# Or initialize from a previously saved compatible backbone
python train.py --model resnet18 -p path/to/classifier.pth -e 100 -b 64
```

Checkpoints are saved under `parameter/model/` by default.

## Generate Adversarial Examples

Use a checkpoint that matches the model and dataset to generate examples:

```shell
# Untargeted FGSM with a chosen perturbation magnitude
python contrast/fgsm.py -p path/to/classifier.pth --model resnet18 --epsilon 0.01

# Targeted JSMA (the target is a dataset class index)
python contrast/jsma.py -p path/to/classifier.pth --model resnet18 -t 0 --skip_same_target

# Use JSMA's single-loop pair search
python contrast/jsma.py -p path/to/classifier.pth --model resnet18 -t 0 --skip_same_target --single-loop

# List FGSM options
python contrast/fgsm.py --help
```

JSMA requires a target class specified with `-t`. Its `--single-loop` option
uses more memory and may be faster. Images are saved under `output/<METHOD>/`;
press Enter to generate the next example.

## Results

### Default Hyperparameters

The following results use 100 correctly classified images selected from a
seeded sample of 256 CIFAR-10 test images (`seed=20261213`) and a ResNet-20
classifier. Each attack uses its class defaults, with the attack mode set as
shown, on an RTX 2050 with batch size 1. For targeted attacks, the target is
`(true label + 1) % 10`. Success means reaching that target, or any incorrect
class for untargeted attacks.

Each result shows **success rate / time (ms per image) / peak allocated GPU
memory (MiB)**. `—` indicates an unsupported attack mode.

| Attack | Default hyperparameters | Untargeted | Targeted |
|--------|-------------------------|-----------:|---------:|
| FGSM | `epsilon=0.06` | 92% / 6.0 / 19.0 | 9% / 6.5 / 19.0 |
| I-FGSM | `epsilon=0.2`, `alpha=0.01`, `iters=15` | 100% / 92.7 / 19.0 | 100% / 76.9 / 19.0 |
| MI-FGSM | `epsilon=0.03`, `alpha=0.01`, `decay=0.5`, `iters=10` | 100% / 68.1 / 19.0 | 100% / 50.7 / 19.0 |
| C&W | `c=1`, `kappa=1`, `steps=50`, `lr=0.1` | 100% / 358.5 / 19.1 | 100% / 318.2 / 19.1 |
| L-BFGS | `epsilon=0.1`, `alpha=0.001`, `iters=30`, `lr=1.0` | 63% / 202.7 / 19.3 | 100% / 214.5 / 19.3 |
| DeepFool | `overshoot=0.001`, `iters=10` | 100% / 114.2 / 19.8 | — |
| JSMA | `theta=1.0`, `gamma=0.1`, `single_loop=False` | — | 99% / 1556.2 / 19.7 |
| One-Pixel | `pixels_changed=1`, `pixels_size=40`, `iters=15`, `cr=0.75`, `factor=0.5` | 33% / 85.5 / 22.7 | 5% / 124.7 / 22.7 |

Time measures the attack itself; GPU memory is the PyTorch peak allocated memory.
The methods use different objectives and perturbation constraints.

## Contributors

- Liang Jianye
