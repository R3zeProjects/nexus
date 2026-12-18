"""Public facade composing independent memory, generation, and expert runtimes."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from threading import RLock
from typing import Mapping

from .memory import NexusMemory
from .components import ComponentFactories
from .config import NexusConfig, ACSOESettings, WeightOptSettings
from .contracts import GenerationBackend, ExpertPredictor
from .distributed.config import DistributedConfig
from .runtimes.generation import LocalGeneration, WeightOptGeneration, ACSOEGeneration


class NexusEngine:
    """One API, independent backend lifecycles, no global plugin registry.

    Legacy constructor options remain supported. Numeric experts are lazy and
    separate from text generation. Explicit factory injection is trusted code.
    """

    def __init__(self, *, config: NexusConfig | None = None,
                 components: ComponentFactories | None = None,
                 distributed_config: DistributedConfig | None = None,
                 expert_backend: ExpertPredictor | None = None,
                 generation_backends: Mapping[str, GenerationBackend] | None = None,
                 weightopt_archive=None, weightopt_mode='packed',
                 acsoe_model_path=None, acsoe_work_dir=None, acsoe_executable=None,
                 acsoe_retain_latest=False, **memory_options):
        self.components = components or ComponentFactories()
        if config is not None:
            if (memory_options or distributed_config is not None or weightopt_archive is not None
                    or weightopt_mode != 'packed' or acsoe_model_path is not None
                    or acsoe_work_dir is not None or acsoe_executable is not None or acsoe_retain_latest):
                raise ValueError('use NexusConfig or legacy configuration options, not both')
            memory_options = config.memory_options()
            weightopt, acsoe, distributed_config = config.weightopt, config.acsoe, config.distributed
        else:
            weightopt = WeightOptSettings(archive=weightopt_archive, mode=weightopt_mode)
            acsoe = ACSOESettings(model_path=acsoe_model_path, work_dir=acsoe_work_dir,
                                  executable=acsoe_executable, retain_latest=acsoe_retain_latest)
        self.distributed_config = distributed_config or DistributedConfig()
        self._expert = expert_backend
        self._lock = RLock()
        self._closed = False
        self.weightopt = None
        self.acsoe = None
        self._generation = {}
        if expert_backend is not None and self.distributed_config.mode != 'disabled':
            raise ValueError('provide either expert_backend or distributed settings')
        overrides = dict(generation_backends or {})
        if any(not isinstance(name, str) or not name.strip() for name in overrides):
            raise ValueError('generation backend names must be nonempty strings')
        if (weightopt.archive is not None and 'weightopt' in overrides) or (acsoe.model_path is not None and 'acsoe' in overrides):
            raise ValueError('do not configure a built-in runtime and replace it at the same time')
        with ExitStack() as rollback:
            # Constructor-supplied custom backends are owned once construction starts.
            if self._expert is not None:
                rollback.callback(self._expert.close)
            seen = set()
            for backend in overrides.values():
                if id(backend) not in seen:
                    rollback.callback(backend.close)
                    seen.add(id(backend))
            self.memory = NexusMemory(**memory_options, components=self.components)
            rollback.callback(self.memory.close)
            self._generation['local'] = LocalGeneration()
            if acsoe.model_path is not None:
                self.acsoe = self.components.acsoe_client(
                    acsoe.model_path, work_dir=acsoe.work_dir, executable=acsoe.executable,
                    page_tokens=acsoe.page_tokens, cache_pages=acsoe.cache_pages,
                    chunk_tokens=acsoe.chunk_tokens, max_context=acsoe.max_context,
                    allow_extended=acsoe.allow_extended, retain_latest=acsoe.retain_latest)
                backend = ACSOEGeneration(self.acsoe)
                self._generation['acsoe'] = backend
                rollback.callback(backend.close)
            if weightopt.archive is not None:
                self.weightopt = self.components.weightopt_client(
                    weightopt.archive, mode=weightopt.mode, max_new_bytes=weightopt.max_new_bytes)
                backend = WeightOptGeneration(self.weightopt)
                self._generation['weightopt'] = backend
                rollback.callback(backend.close)
            self._generation.update(overrides)
            rollback.pop_all()

    @classmethod
    def from_config(cls, config, **options):
        return cls(config=config, **options)

    @property
    def generation_backends(self):
        return tuple(self._generation)

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError('NexusEngine is closed')

    def _text_backend(self, model):
        self._ensure_open()
        try:
            return self._generation[model]
        except KeyError:
            if model in ('weightopt', 'acsoe'):
                raise RuntimeError(f'configure the {model} runtime before using it') from None
            raise ValueError(f'unknown text backend {model!r}; configured: {self.generation_backends}') from None

    def ask(self, question, *, model='local', max_new_bytes=None, max_new_tokens=64):
        with self._lock:
            return self._text_backend(model).ask(self.memory, question, max_new_bytes=max_new_bytes,
                                                 max_new_tokens=max_new_tokens)

    def chat(self, message, *, model='local', max_new_bytes=None, max_new_tokens=64, **options):
        with self._lock:
            return self._text_backend(model).chat(self.memory, message, max_new_bytes=max_new_bytes,
                                                  max_new_tokens=max_new_tokens, **options)

    def predict_experts(self, features, tasks):
        """Run numeric features through configured experts, preserving sample order."""
        with self._lock:
            self._ensure_open()
            if self._expert is None:
                if self.distributed_config.mode == 'disabled':
                    raise RuntimeError('configure distributed experts before prediction')
                self._expert = self.components.expert_predictor(self.distributed_config)
            return self._expert.predict(features, tasks)

    def expert_stats(self):
        with self._lock:
            self._ensure_open()
            if self._expert is None:
                return {'mode': self.distributed_config.mode, 'initialized': False}
            return {'initialized': True, **self._expert.stats()}

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with ExitStack() as stack:
                stack.callback(self.memory.close)
                seen = set()
                if self._expert is not None:
                    stack.callback(self._expert.close)
                    seen.add(id(self._expert))
                for backend in self._generation.values():
                    if id(backend) not in seen:
                        stack.callback(backend.close)
                        seen.add(id(backend))
                self._generation.clear()
                self._expert = None
                self.weightopt = self.acsoe = None

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    @staticmethod
    def compress_core(output_path, *, seed=11, bits=8):
        from .bpcn.compressed import compress_core
        return compress_core(Path(output_path), seed=seed, bits=bits)
