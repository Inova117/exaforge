"""EXAFORGE Emitted Drop-In Optimized Module for unseen_gemma3_softcap_attn.py.

Backend: local | Winner: opt_unseen_gemma3_softcap_attn_g002_i1 | 1.247x vs torch.compile | 4.471x vs Eager | 7.7% Roofline
"""

"""General Local Strategy 2 (Island 1): TorchInductor max-autotune-no-cudagraphs general sweep."""

import importlib.util
import torch

_spec = importlib.util.spec_from_file_location("_exaforge_target_m1", 'exaforge/demos/unseen_gemma3_softcap_attn.py')
_tmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tmod)
_init = _tmod.get_init_inputs() if hasattr(_tmod, "get_init_inputs") else []
_base = _tmod.Model(*_init).cuda().eval()
_runner = torch.compile(_base, mode="max-autotune-no-cudagraphs")


def run_kernel(*args):
    with torch.no_grad():
        return _runner(*args)


class OptimizedModel(torch.nn.Module):
    def forward(self, *args):
        return run_kernel(*args)
