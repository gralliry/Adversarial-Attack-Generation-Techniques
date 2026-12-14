"""Adversarial attacks.

Images have shape (batch, channels, height, width) and values in [0, 1].
Targets are torch.long class indices of shape (batch,); DeepFool ignores them.
Use evaluation-mode models and place inputs on the requested device.
One-Pixel assumes predictions are independent of other batch samples.
"""

from .cw import CW as CW
from .deepfool import DeepFool as DeepFool
from .fgsm import FGSM as FGSM
from .ifgsm import IFGSM as IFGSM
from .jsma import JSMA as JSMA
from .lbfgs import LBFGS as LBFGS
from .mifgsm import MIFGSM as MIFGSM
from .onepixel import ONEPIXEL as ONEPIXEL
