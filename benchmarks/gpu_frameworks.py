"""Check a CUDA measurement on a GPU array owned by an external framework.

Run each framework in a fresh process. This checks value, device and, where a
public pointer is available, aliasing. It exercises eager forward execution.
"""

import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import cupy as cp
import numpy as np

import magicq as mq
from magicq import gpu


def check(name):
    rng = np.random.default_rng(795)
    vec = rng.normal(size=4096) + 1j * rng.normal(size=4096)
    vec /= np.linalg.norm(vec)
    ref = mq.measure(vec)
    if name == "torch":
        import torch

        version = torch.__version__
        # CuPy consumes the array on PyTorch's non-default stream.
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            data = torch.as_tensor(vec, device="cuda").clone()
            with cp.cuda.Stream.from_external(stream):
                assert gpu._input(cp, data).data.ptr == data.data_ptr()
                result = mq.measure(data)
                value = float(torch.from_dlpack(result.sre2))
        path = "DLPack, same pointer, external stream"
    elif name == "jax":
        import jax

        version = jax.__version__
        jax.config.update("jax_enable_x64", True)
        data = jax.device_put(vec, jax.devices("gpu")[0])
        assert gpu._input(cp, data).data.ptr == data.unsafe_buffer_pointer()
        value = float(jax.dlpack.from_dlpack(mq.measure(data).sre2))
        path = "DLPack, same pointer"
    else:
        import tensorflow as tf

        version = tf.__version__
        if not tf.config.list_physical_devices("GPU"):
            raise RuntimeError("TensorFlow has no GPU")
        with tf.device("/GPU:0"):
            data = tf.constant(vec)
            assert "GPU" in data.device
            view = cp.from_dlpack(tf.experimental.dlpack.to_dlpack(data))
            result = mq.measure(view).sre2
            cp.cuda.get_current_stream().synchronize()
            value = float(tf.experimental.dlpack.from_dlpack(result.__dlpack__()).numpy())
        path = "explicit DLPack capsule via CuPy"
    np.testing.assert_allclose(value, ref.sre2, rtol=0, atol=1e-10)
    print(name, version, path, "absolute error", abs(value - ref.sre2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=["torch", "jax", "tensorflow"])
    check(parser.parse_args().framework)
