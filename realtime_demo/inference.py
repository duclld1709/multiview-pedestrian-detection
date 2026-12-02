"""Optional CUDA inference backends for the demo."""

from copy import deepcopy
from hashlib import file_digest, sha256
from importlib.util import find_spec
from io import BytesIO
from uuid import uuid4

import torch
from torch import nn


BACKENDS = {
    'pytorch': 'PyTorch (FP16 on CUDA)',
    'channels_last': 'PyTorch channels-last + cuDNN',
    'tensorrt': 'TensorRT FP16',
}
TENSORRT_INSTALL = "Install TensorRT and ONNX in the demo environment (see README)."


def backend_error(name, device):
    if name == 'pytorch':
        return None
    if device.type != 'cuda':
        return 'This backend requires an NVIDIA CUDA GPU.'
    if name == 'tensorrt' and not all(find_spec(module) for module in ('tensorrt', 'onnx')):
        return TENSORRT_INSTALL
    return None


class Inference:
    def __init__(self, name, model, device, checkpoint, size, cameras, cache_dir):
        if error := backend_error(name, device):
            raise ValueError(error)
        self.model = model
        self.tensorrt = None
        if name == 'channels_last':
            self.model = deepcopy(model).to(memory_format=torch.channels_last)
        elif name == 'tensorrt':
            self.tensorrt = TensorRTFeatures(model, device, checkpoint, size, cameras, cache_dir)
        self.name = name

    def __call__(self, images, grids):
        if self.name == 'channels_last':
            flat = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
            # cuDNN settings are process-wide. The demo serializes GPU work.
            benchmark = torch.backends.cudnn.benchmark
            limit = torch.backends.cudnn.benchmark_limit
            torch.backends.cudnn.benchmark_limit = 4
            torch.backends.cudnn.benchmark = True
            try:
                return self.model(flat.unflatten(0, images.shape[:2]), grids)
            finally:
                torch.backends.cudnn.benchmark = benchmark
                torch.backends.cudnn.benchmark_limit = limit
        if self.tensorrt is not None:
            with torch.cuda.stream(self.tensorrt.stream):
                features = self.tensorrt(images.flatten(0, 1))
                logits = self.model.ground_logits(features, grids)
            consumer = torch.cuda.current_stream(images.device)
            consumer.wait_stream(self.tensorrt.stream)
            logits.record_stream(consumer)
            return logits
        return self.model(images, grids)


class TensorRTFeatures:
    def __init__(self, model, device, checkpoint, size, cameras, cache_dir):
        try:
            import tensorrt as trt
        except (ImportError, OSError) as exc:
            raise RuntimeError(f'Could not load TensorRT. {TENSORRT_INSTALL} {exc}') from exc

        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.stream = torch.cuda.Stream(device=device)
        with checkpoint.open('rb') as weights:
            digest = file_digest(weights, 'sha256').hexdigest()
        gpu = torch.cuda.get_device_properties(device)
        # Invalidate cached engines when shape, weights, runtime or GPU changes.
        signature = (1, digest, size, cameras, trt.__version__, torch.__version__,
                     gpu.name, gpu.major, gpu.minor)
        key = sha256(repr(signature).encode()).hexdigest()[:24]
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f'{key}.plan'
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes()) if path.is_file() else None
        if self.engine is None:
            plan = self._build(trt, model, device, size, cameras)
            self.engine = self.runtime.deserialize_cuda_engine(plan)
            if self.engine is None:
                raise RuntimeError('TensorRT could not load the engine it built.')
            temporary = path.with_suffix(f'.{uuid4().hex}.tmp')
            try:
                temporary.write_bytes(plan)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('TensorRT could not allocate its inference context.')
        if any(self.engine.get_tensor_dtype(name) != trt.float16 for name in ('images', 'features')):
            raise RuntimeError('TensorRT engine inputs and outputs must use FP16.')
        self.max_views = cameras

    def _build(self, trt, model, device, size, cameras):
        width, height = size
        backbone = deepcopy(nn.Sequential(model.backbone, model.reduce)).half().eval()
        example = torch.zeros((cameras, 3, height, width), device=device, dtype=torch.float16)
        graph = BytesIO()
        with torch.no_grad():
            torch.onnx.export(backbone, (example,), graph, dynamo=False, opset_version=17,
                              input_names=['images'], output_names=['features'],
                              dynamic_axes={'images': {0: 'views'}, 'features': {0: 'views'}})
        builder = trt.Builder(self.logger)
        network = builder.create_network()
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse(graph.getvalue()):
            errors = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f'TensorRT could not parse the backbone. {errors}')
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        profile = builder.create_optimization_profile()
        shape = (3, height, width)
        # Each frame is independent until view fusion. Optimize for one full camera set.
        profile.set_shape('images', (1, *shape), (cameras, *shape), (cameras, *shape))
        config.add_optimization_profile(profile)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError('TensorRT could not build an FP16 backbone for this input size.')
        return bytes(plan)

    def __call__(self, images):
        features = []
        for views in images.split(self.max_views):
            if views.data_ptr() % 256:
                views = views.clone()
            if not self.context.set_input_shape('images', tuple(views.shape)):
                raise RuntimeError('TensorRT rejected the input shape.')
            output = views.new_empty(tuple(self.context.get_tensor_shape('features')))
            if not (self.context.set_tensor_address('images', views.data_ptr())
                    and self.context.set_tensor_address('features', output.data_ptr())):
                raise RuntimeError('TensorRT rejected the input or output buffer.')
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError('TensorRT backbone execution failed.')
            features.append(output)
        return features[0] if len(features) == 1 else torch.cat(features)
