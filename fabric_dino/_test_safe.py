# Headless eval launcher (same MSVC-probe bypass as _train_safe.py).
import sys
import os
import platform

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import mmengine.utils.dl_utils as _dl

_orig = _dl.collect_env


def _safe_collect_env():
    try:
        return _orig()
    except Exception as e:
        return {
            'sys.platform': platform.platform(),
            'Python': platform.python_version(),
            'PyTorch': torch.__version__,
            'CUDA available': torch.cuda.is_available(),
            'CUDA version': torch.version.cuda,
            'GCC': 'n/a (MSVC probe skipped)',
            'note': f'collect_env C-compiler probe skipped: {type(e).__name__}: {e}',
        }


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

import runpy
sys.argv = ['test.py'] + sys.argv[1:]
runpy.run_path('mmdetection/tools/test.py', run_name='__main__')
