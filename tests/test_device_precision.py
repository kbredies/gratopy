"""Helpful errors for double-precision data on devices without fp64."""

from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray
import pytest

import gratopy
from gratopy.operator import Radon
from gratopy._device import require_device_dtype
from gratopy.reconstruction import landweber, total_variation

MESSAGE = "does not support double precision"


def fake_queue(*double_support):
    devices = [
        SimpleNamespace(name=f"Device {i} ", double_fp_config=int(fp64))
        for i, fp64 in enumerate(double_support)
    ]
    return SimpleNamespace(context=SimpleNamespace(devices=devices))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_supported_dtypes_pass(dtype):
    require_device_dtype(fake_queue(True), dtype)


def test_float32_passes_without_fp64():
    require_device_dtype(fake_queue(False), np.float32)


@pytest.mark.parametrize("support", [(False,), (True, False)])
def test_float64_without_fp64_names_device_and_fix(support):
    with pytest.raises(TypeError, match=MESSAGE) as info:
        require_device_dtype(fake_queue(*support), np.float64)
    assert "Device 0" in str(info.value)
    assert "float32" in str(info.value)


@pytest.fixture(scope="module")
def queue_without_fp64():
    context = cl.create_some_context(interactive=False)
    if all(device.double_fp_config for device in context.devices):
        pytest.skip("requires a device without double-precision support")
    return cl.CommandQueue(context)


def test_operators_and_solvers_reject_float64_early(queue_without_fp64):
    queue = queue_without_fp64
    R = Radon(16, 10)
    image = clarray.to_device(queue, np.zeros(R.input_shape))
    sinogram = np.zeros(R.output_shape)

    with pytest.raises(TypeError, match=MESSAGE):
        R * image
    with pytest.raises(TypeError, match=MESSAGE):
        R.T.apply_to(sinogram, queue=queue)
    with pytest.raises(TypeError, match=MESSAGE):
        R.norm_estimate(dtype=np.float64, queue=queue)
    with pytest.raises(TypeError, match=MESSAGE):
        R.check_adjoint(dtype=np.float64, queue=queue)
    with pytest.raises(TypeError, match=MESSAGE):
        landweber(R, sinogram, 2, queue=queue)
    with pytest.raises(TypeError, match=MESSAGE):
        total_variation(R, sinogram, 1.0, 2, queue=queue)


def test_legacy_projections_reject_float64_early(queue_without_fp64):
    queue = queue_without_fp64
    setting = gratopy.ProjectionSettings(queue, gratopy.PARALLEL, (16, 16), 10)
    image = clarray.zeros(queue, (16, 16), np.float64)
    with pytest.raises(TypeError, match=MESSAGE):
        gratopy.forwardprojection(image, setting)
