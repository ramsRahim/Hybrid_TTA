from .base_adapter import BaseAdapter
from .rotta import RoTTA
from .protoneo import ProtoNEO
from .forward_baselines import T3A, LAME, BNAdapt, DUA, TTNStyle
from .tent import Tent
# -*- coding: utf-8 -*-

def build_adapter(cfg) -> type(BaseAdapter):
    if cfg.ADAPTER.NAME == "rotta":
        return RoTTA
    elif cfg.ADAPTER.NAME == "protoneo":
        return ProtoNEO
    elif cfg.ADAPTER.NAME == "t3a":
        return T3A
    elif cfg.ADAPTER.NAME == "lame":
        return LAME
    elif cfg.ADAPTER.NAME == "bnadapt":
        return BNAdapt
    elif cfg.ADAPTER.NAME == "tent":
        return Tent
    elif cfg.ADAPTER.NAME == "note":
        from .note import NOTE
        return NOTE
    elif cfg.ADAPTER.NAME == "dua":
        return DUA
    elif cfg.ADAPTER.NAME == "ttn":
        return TTNStyle
    else:
        raise NotImplementedError("Implement your own adapter")

