
import torch.nn as nn
from ultralytics.nn.modules import SPPF, C3k2, CBAM
from ffn import FFN


class SPPFCBAM(SPPF):
    """SPPF + CBAM pada output P5 (SPPF dulu, lalu CBAM)."""

    def __init__(self, c1, c2, k=5, *args):
        super().__init__(c1, c2, k, *args)
        self.cbam = CBAM(c2)

    def forward(self, x):
        return self.cbam(super().forward(x))


class C3k2FFN(C3k2):
    """C3k2 + FFN dengan residual (FFN dipakai setelah C3k2)."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n=n, c3k=c3k, e=e, g=g, shortcut=shortcut)
        self.ffn = FFN(c2)

    def forward(self, x):
        return self.ffn(super().forward(x))
