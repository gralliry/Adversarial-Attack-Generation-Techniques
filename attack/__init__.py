"""Adversarial attacks.

Images have shape (batch, channels, height, width) and values in [0, 1].
Targets have shape (batch, classes); DeepFool and UPSET ignore them.
Use evaluation-mode models and place inputs on the requested device.
One-Pixel assumes predictions are independent of other batch samples.
"""

from .cw import CW as CW
from .deepfool import DeepFool as DeepFool
from .fgsm import FGSM as FGSM
from .i_fgsm import I_FGSM as I_FGSM
from .jsma import JSMA as JSMA
from .l_bfgs import L_BFGS as L_BFGS
from .mi_fgsm import MI_FGSM as MI_FGSM
from .one_pixel import ONE_PIXEL as ONE_PIXEL
from .upset import UPSET as UPSET
from .upset import ResidualModel as ResidualModel
