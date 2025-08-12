from .base_adapter import BaseAdapter
from .rotta import RoTTA
from .hybrid_adapter import HybridRoTTACoTTA
from .adpter import HybridSimple
from .hybrid_step2 import HybridStep2
from .hybrid_step3 import HybridStep3
from .hybrid_step3Enhanced import HybridStep3Enhanced
# -*- coding: utf-8 -*-

def build_adapter(cfg) -> type(BaseAdapter):
    if cfg.ADAPTER.NAME == "rotta":
        return RoTTA
    elif cfg.ADAPTER.NAME == "hybrid":
        return HybridRoTTACoTTA
    elif cfg.ADAPTER.NAME == "hybrid_simple":
        return HybridSimple
    elif cfg.ADAPTER.NAME == "hybrid_step2":
        return HybridStep2
    elif cfg.ADAPTER.NAME == "hybrid_step3":
        return HybridStep3
    elif cfg.ADAPTER.NAME == "hybrid_step3Enhanced":
        return HybridStep3Enhanced
    else:
        raise NotImplementedError("Implement your own adapter")

