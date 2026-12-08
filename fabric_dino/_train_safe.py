# Headless training launcher for dino_fabric_v10.
# Problem: mmengine's collect_env() probes for a C compiler (MSVC). This box has
# no MSVC (Visual Studio was uninstalled; only an empty "18" folder remains).
# torch / MMDetection are prebuilt wheels and need NO compiler at runtime, so we
# make the probe non-fatal and fall back to a minimal env dict.
import sys
import os
import platform

# Anchor cwd to this script's own directory so the launcher works from anywhere
# (relative paths like mmdetection/tools/train.py and work_dirs/... depend on it).
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import mmengine.utils.dl_utils as _dl

_orig = _dl.collect_env  # the function (re-exported by the package __init__)


def _safe_collect_env():
    try:
        return _orig()
    except Exception as e:  # pragma: no cover - fallback path
        return {
            'sys.platform': platform.platform(),
            'Python': platform.python_version(),
            'PyTorch': torch.__version__,
            'CUDA available': torch.cuda.is_available(),
            'CUDA version': torch.version.cuda,
            'GCC': 'n/a (MSVC probe skipped)',
            'note': f'collect_env C-compiler probe skipped: {type(e).__name__}: {e}',
        }


# Patch every binding site used by mmengine before train.py imports the runner.
_dl.collect_env = _safe_collect_env
try:
    import mmengine.utils.dl_utils.collect_env as _sub
    _sub.collect_env = _safe_collect_env
except Exception:
    pass
try:
    import mmengine.utils as _u
    if hasattr(_u, 'collect_env'):
        _u.collect_env = _safe_collect_env
except Exception:
    pass

# Run the real mmdet train.py as __main__ (same as `python -u mmdetection/tools/train.py ...`)
import runpy
sys.argv = ['train.py'] + sys.argv[1:]
runpy.run_path('mmdetection/tools/train.py', run_name='__main__')
