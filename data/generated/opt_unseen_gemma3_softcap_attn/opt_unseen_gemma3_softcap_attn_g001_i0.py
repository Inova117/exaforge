"""General Local Strategy 1 (Island 0): exaforge.accelerate() runtime pass + TorchInductor fallback."""

import importlib.util
import torch
import exaforge

_spec = importlib.util.spec_from_file_location("_exaforge_target_m0", 'exaforge/demos/unseen_gemma3_softcap_attn.py')
_tmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tmod)
_init = _tmod.get_init_inputs() if hasattr(_tmod, "get_init_inputs") else []
_base = _tmod.Model(*_init).cuda().eval()
_accel = exaforge.accelerate(_base, inplace=False).eval()
_rep = getattr(_accel, "_exaforge_accel_report", None)
if _rep is not None and _rep.replaced_count > 0:
    _runner = _accel
else:
    _runner = torch.compile(_base, options={"epilogue_fusion": True, "triton.cudagraphs": False})


def run_kernel(*args):
    with torch.no_grad():
        return _runner(*args)
