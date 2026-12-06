"""Validated, dependency-free settings for the distributed expert subsystem."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import math


@dataclass(frozen=True, slots=True)
class NetworkSettings:
    upload_mbps: float = 0
    download_mbps: float = 0
    workers: int = 4
    max_rows: int = 4096
    timeout_s: float = 30
    compression: bool = True
    trusted_network: bool = False

    def __post_init__(self):
        for rate in (self.upload_mbps, self.download_mbps):
            if not math.isfinite(rate) or rate < 0 or 0 < rate < .01:
                raise ValueError('rate must be zero or at least 0.01 Mbps')
        if (type(self.workers) is not int or type(self.max_rows) is not int
                or min(self.workers, self.max_rows) < 1
                or not math.isfinite(self.timeout_s) or self.timeout_s <= 0):
            raise ValueError('invalid network limits')

    def kwargs(self):
        return dict(upload=self.upload_mbps, download=self.download_mbps, workers=self.workers,
                    max_rows=self.max_rows, timeout=self.timeout_s, compress=self.compression,
                    trusted=self.trusted_network)


def _models(models):
    result = {}
    for key, path in models.items():
        if type(key) is not int and not (isinstance(key, str) and key.isdecimal()):
            raise ValueError('invalid expert ID')
        i = int(key)
        if not 0 <= i < 2**32 or i in result or not isinstance(path, (str, Path)) or not str(path):
            raise ValueError('invalid or duplicate expert entry')
        result[i] = str(path)
    return MappingProxyType(result)


def _budgets(weights, activations):
    if type(weights) is not int or type(activations) is not int or min(weights, activations) < 1:
        raise ValueError('resource budgets must be positive byte counts')


@dataclass(frozen=True, slots=True)
class DistributedConfig:
    """Numeric experts are disabled by default; local and remote modes are explicit."""
    mode: str = 'disabled'
    network: NetworkSettings = field(default_factory=NetworkSettings)
    routes_file: str | Path | None = None
    models: Mapping[int, str] = field(default_factory=dict)
    target_ms: float = 50
    ca_file: str | Path | None = None
    auth_env: str = 'NEXUS_AUTH_KEY'
    max_weight_bytes: int = 256 * 1024**2
    max_activation_bytes: int = 64 * 1024**2

    def __post_init__(self):
        object.__setattr__(self, 'models', _models(self.models))
        if self.mode not in ('disabled', 'local', 'remote'):
            raise ValueError('expert mode must be disabled, local or remote')
        if (self.mode == 'remote') != (self.routes_file is not None):
            raise ValueError('routes_file is required only in remote mode')
        if (self.mode == 'local') != bool(self.models):
            raise ValueError('models are required only in local mode')
        if self.ca_file is not None and self.mode != 'remote':
            raise ValueError('ca_file is only used in remote mode')
        if not math.isfinite(self.target_ms) or self.target_ms <= 0 or not self.auth_env:
            raise ValueError('invalid router settings')
        if not isinstance(self.network, NetworkSettings):
            raise TypeError('network must be NetworkSettings')
        _budgets(self.max_weight_bytes, self.max_activation_bytes)

    @classmethod
    def from_mapping(cls, data):
        values = dict(data)
        if 'network' in values:
            values['network'] = NetworkSettings(**values['network'])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class NodeConfig:
    models: Mapping[int, str]
    host: str = '127.0.0.1'
    port: int = 8000
    network: NetworkSettings = field(default_factory=NetworkSettings)
    max_weight_bytes: int = 256 * 1024**2
    max_activation_bytes: int = 64 * 1024**2
    cert_file: str | Path | None = None
    private_key_file: str | Path | None = None
    auth_env: str = 'NEXUS_AUTH_KEY'

    def __post_init__(self):
        object.__setattr__(self, 'models', _models(self.models))
        if not self.models or not self.host or type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError('invalid node settings')
        if (self.cert_file is None) != (self.private_key_file is None):
            raise ValueError('both certificate and private key are required')
        if not self.auth_env or not isinstance(self.network, NetworkSettings):
            raise ValueError('invalid node authentication or network settings')
        _budgets(self.max_weight_bytes, self.max_activation_bytes)
