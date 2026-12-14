# Adversarial Attack Generation Techniques

## Introduction

Adversarial attack generation techniques based on PyTorch: L-BFGS, FGSM, I-FGSM, MI-FGSM, DeepFool, C&W, JSMA, ONE-PIXEL

### Examples

#### FGSM

| not targeted                             | targeted                               |
|------------------------------------------|----------------------------------------|
| ![nt-no.png](docs/assets/FGSM/nt-no.png) | ![t-no.png](docs/assets/FGSM/t-no.png) |

#### ONE-PIXEL

| one pixel                                     | multi pixel                                     |
|-----------------------------------------------|-------------------------------------------------|
| ![nt-no.png](docs/assets/ONE-PIXEL/nt-no.png) | ![nt-yes.png](docs/assets/ONE-PIXEL/nt-yes.png) |

#### More Examples 

More examples in [docs/assets](docs/assets)

## File overview

```
│
├── attack  # The folder that contains the attack model class
│    └── fgsm.py
│    └── ...
│
├── datasets          # Default dataset location
│
├── parameter         # Model Parameters folder
│    └── ResNet
│    │    └── ...pth
│    └── ...
│
├── dataset.py               # Shared dataset loading and image preprocessing
│
├── classifier.py            # timm classifier and differentiable normalization
│
├── report                   # The folder used for the results of the attack effect
│ 
├── tensorboard              # Tensorboard Training process log folder
│
├── contrast                 # Independent attack visualization scripts
│    ├── fgsm.py             # Run FGSM visualization directly
│    ├── jsma.py             # Run JSMA visualization directly
│    ├── _common.py          # Shared dataset, model, and evaluation flow
│    ├── _plot.py            # Shared plotting code
│    └── ...
│
├── pyproject.toml           # Project dependencies and uv configuration
├── uv.lock                  # Locked dependency versions
├── .python-version          # Python version used by uv
│
└── train.py                 # Train a recognition model
```

## Install

The project uses Python 3.10 and CUDA 11.8 PyTorch builds for x86-64 Windows
and Linux. The same builds also run on CPU. An NVIDIA GPU needs a compatible
driver; a separately installed CUDA toolkit or cuDNN is not required. The
PyTorch download is several gigabytes.

First, clone the repository:

```shell
git clone https://github.com/gralliry/Adversarial-Attack-Generation-Techniques.git
cd Adversarial-Attack-Generation-Techniques
```

### With uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```shell
uv sync
```

This creates the project-local `.venv`, installs Python 3.10 if needed, and
installs the dependencies recorded in `uv.lock`.

### With pip

Install Python 3.10 and create and activate a virtual environment. On Windows
PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux:

```shell
python3.10 -m venv .venv
source .venv/bin/activate
```

Then install the project and its dependencies:

```shell
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -e .
```

Both installation methods use the dependencies in `pyproject.toml`. The uv
lockfile also pins transitive dependencies; pip resolves those itself.

The examples below assume the virtual environment is activated. After
`uv sync`, activate it using the command above for your system, or replace
`python` with `uv run python` in each example. Verify the installation with:

```shell
python -c "import torch; from attack import FGSM; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

After changing dependencies, run `uv lock` to update the lockfile and `uv sync`
to update the uv environment.

## Quick start

The following example runs FGSM without downloading a dataset or trained model.
Run `python` and enter:

```python
import torch
from attack import FGSM

# A toy, untrained classifier for checking the API.
model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10)).eval()
image = torch.rand(1, 3, 32, 32)
label = model(image).argmax(dim=1)
adversarial = FGSM(model, epsilon=0.03).attack(image, label)
print("Maximum perturbation:", (adversarial - image).abs().max().item())
```

For meaningful results, train or supply a compatible classifier as described
below.

## Datasets and preprocessing

`train.py` and each visualization script in `contrast/` use
`dataset.py` and share these options:

- `--dataset`: `cifar10` (default), `cifar100`, `mnist`, or `imagenet`.
- `--data-root`: dataset root directory (default `./datasets`).
- `--download`: download the dataset if its loader supports downloading.

The model output count is inferred automatically as `len(dataset.classes)`.

`load_dataset(name, root, download=False)` returns the training and evaluation datasets. ImageNet uses its `train` and `val` splits and must be prepared in the format expected by torchvision.

Images are converted to tensors without resizing or changing their channels. Choose a dataset and model with compatible inputs.

For CIFAR-100, for example, add `--dataset cifar100 --download` to any
training or visualization script when the data needs to be downloaded.

If the CIFAR-10 download fails because the torchvision source has an expired
TLS certificate, download the same archive from the Keras project mirror, then
rerun the command with `--download`. Torchvision verifies the archive checksum
and extracts it automatically:

```shell
python -c "from pathlib import Path; from urllib.request import urlretrieve; p = Path('datasets'); p.mkdir(parents=True, exist_ok=True); urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz', str(p / 'cifar-10-python.tar.gz'))"
```

## Classifiers and weights

Classification uses the root-level `classifier.py` wrapper around a timm
backbone. Training and visualization scripts accept `--model` (a timm model name, default
`resnet18`). The wrapper applies the selected model mean and standard deviation
inside the model using differentiable operations. Supply images in `[0, 1]`
without normalizing them beforehand; gradients flow through normalization to
the input.

Classifier checkpoints contain the bare timm backbone state_dict, without the
wrapper or normalization buffers. The model weights must match the architecture,
class count and class order, preprocessing, and input size used for training.
Use the same dataset options for training and attacks. Classifier weights from
the old models implementation are incompatible and require retraining or an
independently verified conversion. In `train.py`, `--pretrained` initializes
from timm pretrained weights and may download them; it cannot be combined with
`-p/--path`.

## Attack inputs

Set the classifier to evaluation mode before attacking. Images should be tensors of
shape `(batch, channels, height, width)` with values in `[0, 1]`. Targets should be
integer class indices of shape `(batch,)` and type `torch.long`, matching the
labels returned by standard classification datasets.

The constructor moves the model to the specified `device`; images and targets
must already be on that device. DeepFool ignores the target. One-Pixel
evaluates candidates in batches, so predictions must be independent of other
images in the batch.

JSMA offers two exact pair-search strategies. `JSMA(model, single_loop=False)`
uses two loops and less memory (the default); `JSMA(model, single_loop=True)`
uses one loop and more memory, and may run faster. Both select the same pair.

## Train the recognition model

Start with one epoch to check the full training flow. On CPU this can still take
some time; the resulting model is only a starting point, not a well-trained
classifier.

```shell
# Download CIFAR-10 and train for one epoch with a smaller batch
python train.py --model resnet18 --download -e 1 -b 64

# Train for longer, optionally initializing from timm pretrained weights
python train.py --model resnet18 --pretrained --download -e 100 -b 64

# Or initialize from a previously saved compatible backbone
python train.py --model resnet18 -p path/to/classifier.pth -e 100 -b 64
```

Each epoch saves a checkpoint under `parameter/model/` by default. Use one of
those `.pth` files in the visualization commands below.

## Visualize the impact of the attack

Run each method directly from the project root. Each script exposes its own
attack parameters along with shared dataset, classifier, and output filters; use
`--help` with the script to see its options and defaults.

Replace `path/to/classifier.pth` with a checkpoint produced by training or a
compatible checkpoint you already have.

```shell
# Untargeted FGSM with a chosen perturbation magnitude
python contrast/fgsm.py -p path/to/classifier.pth --model resnet18 --epsilon 0.01

# Targeted JSMA (the target is a dataset class index)
python contrast/jsma.py -p path/to/classifier.pth --model resnet18 -t 0

# Use JSMA's faster single-loop search
python contrast/jsma.py -p path/to/classifier.pth --model resnet18 -t 0 --single-loop

# List FGSM options
python contrast/fgsm.py --help
```

Other scripts are `contrast/lbfgs.py`, `contrast/ifgsm.py`,
`contrast/mifgsm.py`, `contrast/deepfool.py`, `contrast/cw.py`, and
`contrast/onepixel.py`. Use `-t` for a targeted attack. JSMA is targeted: always
supply `-t` with a dataset class index. Its `-1` default passes the original
label to the attacker and does not perform an untargeted JSMA attack. DeepFool
is untargeted. One-Pixel changes one pixel by default; use `--pixels-changed`
to choose a different number. Visualizations are saved under `output/<METHOD>/`;
press Enter to generate the next image.

## Results

* N = Not applicable
* -- = Possible but not tested / not implemented

| Attack Method | Targeted (Visible) | Targeted (Invisible) | Untargeted (Visible) | Untargeted (Invisible) |
|---------------|--------------------|-----------------------|-----------------------|-------------------------|
| L-BFGS        | 12.05%             | 50.51%                | N                     | N                       |
| FGSM          | --                 | --                    | 20.85%                | 42.05%                  |
| I-FGSM        | --                 | --                    | 0.486%                | 1.652%                  |
| JSMA          | 13.19%             | 63.20%                | N                     | N                       |
| ONE-PIXEL     | --                 | --                    | 82.23%                | 92.14%                  |
| C&W           | 50.20%             | 50.20%                | N                     | N                       |
| DeepFool      | N                  | N                     | 5.000%                | 5.200%                  |
| MI-FGSM       | 0.120%             | 0.821%                | --                    | --                      |

## Contributors

- Liang Jianye
