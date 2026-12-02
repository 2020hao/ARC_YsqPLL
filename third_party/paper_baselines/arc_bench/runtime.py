"""Require an explicitly configured Linux training server and verified GPU."""
import os
import platform
import subprocess
from .io import read

def server_only():
    config = read(os.environ['ARC_RUNTIME_CONFIG'])
    if platform.system() != 'Linux' or platform.node() != config['server_hostname']:
        raise RuntimeError('Run on the configured Linux training server, never the workstation')
    return config

def gpu_base():
    config = server_only()
    index = os.environ.get('CUDA_VISIBLE_DEVICES')
    if index not in tuple(str(i) for i in config.get('allowed_gpu_indices', [0, 1])) or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        raise RuntimeError('Explicit authorized physical GPU with PCI ordering required')
    expected = config['gpu_uuids'][index]
    found = subprocess.check_output(['nvidia-smi', '-i', index, '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    if found != expected:
        raise RuntimeError('GPU UUID mismatch; verify device identity after reboot')
    return found

def torch_gpu():
    expected = gpu_base()
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('CUDA unavailable; CPU training fallback prohibited')
    actual = str(torch.cuda.get_device_properties(0).uuid)
    if actual.removeprefix('GPU-') != expected.removeprefix('GPU-'):
        raise RuntimeError('CUDA device differs from selected physical GPU')
    x = torch.ones((4, 4), device='cuda') @ torch.ones((4, 4), device='cuda')
    if not x.is_cuda or x[0, 0].item() != 4:
        raise RuntimeError('CUDA matrix multiplication failed')
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch

def tf_gpu(deterministic=False):
    gpu_base()
    import tensorflow as tf
    import keras
    if keras.backend.backend() != 'tensorflow':
        raise RuntimeError('TensorFlow Keras backend required')
    devices = tf.config.list_physical_devices('GPU')
    if len(devices) != 1:
        raise RuntimeError('CUDA unavailable; CPU training fallback prohibited')
    tf.config.experimental.set_memory_growth(devices[0], True)
    tf.config.set_soft_device_placement(False)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    if deterministic:
        tf.config.experimental.enable_op_determinism()
    keras.mixed_precision.set_global_policy('float32')
    with tf.device('/GPU:0'):
        x = tf.ones((4, 4)) @ tf.ones((4, 4))
        if 'GPU:0' not in x.device or float(x[0, 0].numpy()) != 4:
            raise RuntimeError('CUDA matrix multiplication failed')
    return tf, keras
