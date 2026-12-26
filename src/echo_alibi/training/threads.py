"""多进程处理时的公共设置：每个进程只用一个线程，并且少占内存。"""

from __future__ import annotations

import os
from contextlib import contextmanager

_SETTINGS = {
    **dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1"),
    "ARROW_DEFAULT_MEMORY_POOL": "system",  # 默认的内存池会给每个进程预占约 2 GB
}


@contextmanager
def single_threaded():
    """在这个范围内启动的子进程才受影响。不限制线程的话，它们会互相抢占，反而更慢。"""
    before = {name: os.environ.get(name) for name in _SETTINGS}
    os.environ.update(_SETTINGS)
    try:
        yield
    finally:
        for name, value in before.items():
            os.environ.pop(name) if value is None else os.environ.__setitem__(name, value)
