"""Checks shared by the legacy and operator OpenCL code paths."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def require_device_dtype(queue: Any, dtype: npt.DTypeLike) -> None:
    """Raise a helpful error if the devices of ``queue`` cannot handle ``dtype``.

    Without this check, double-precision data on a device lacking
    ``cl_khr_fp64`` fails much later with an opaque OpenCL error such as
    ``INVALID_KERNEL_NAME``.
    """
    if np.dtype(dtype) != np.dtype(np.float64):
        return
    devices = queue.context.devices
    if all(device.double_fp_config for device in devices):
        return
    names = ", ".join(device.name.strip() for device in devices)
    raise TypeError(
        f"The OpenCL device ({names}) does not support double precision, so "
        "float64 data cannot be processed on it. Use float32 instead, e.g. "
        "array.astype(numpy.float32) or gratopy.phantom(queue, N, "
        "dtype=numpy.float32), or choose a device with double-precision "
        "support."
    )
