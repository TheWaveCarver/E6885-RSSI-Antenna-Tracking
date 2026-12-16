"""Run a saved Stable-Baselines3 DQN model with NumPy only (no PyTorch needed).

The online Q-network (28 -> 128 -> 128 -> 25 with ReLU) is read from the model's
policy.pth and evaluated greedily, as DQN.predict(obs, deterministic=True) does.
"""
from pathlib import Path
from types import SimpleNamespace
import collections
import io
import pickle
import zipfile
import numpy as np

_DTYPES = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16,
           'LongStorage': np.int64, 'IntStorage': np.int32}


def _rebuild_tensor(storage, offset, size, stride, *_):
    if not size:
        return storage[offset].copy()
    itemsize = storage.dtype.itemsize
    view = np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size), strides=tuple(s * itemsize for s in stride))
    return np.array(view)


class _StateDictReader(pickle.Unpickler):
    def __init__(self, archive, prefix):
        super().__init__(io.BytesIO(archive.read(f'{prefix}data.pkl')))
        self.archive, self.prefix = archive, prefix

    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return _rebuild_tensor
        if module == 'torch' and name in _DTYPES:
            return name
        raise pickle.UnpicklingError(f'Unexpected object in weight file: {module}.{name}')

    def persistent_load(self, pid):
        kind, storage_type, key, _location, _numel = pid
        if kind != 'storage':
            raise pickle.UnpicklingError(f'Unexpected persistent id {kind!r}')
        dtype = _DTYPES[storage_type if isinstance(storage_type, str) else storage_type.__name__]
        return np.frombuffer(self.archive.read(f'{self.prefix}data/{key}'), dtype=np.dtype(dtype).newbyteorder('<'))


def read_state_dict(pth_bytes):
    with zipfile.ZipFile(io.BytesIO(pth_bytes)) as archive:
        pickle_name = next(name for name in archive.namelist() if name.endswith('data.pkl'))
        return _StateDictReader(archive, pickle_name[:-len('data.pkl')]).load()


class NumpyDQNPolicy:
    """Greedy policy from a saved DQN model file, with the predict() interface of SB3."""

    def __init__(self, layers):
        self.layers = layers
        self.observation_space = SimpleNamespace(shape=(layers[0][0].shape[1],))
        self.action_space = SimpleNamespace(n=layers[-1][0].shape[0])

    @classmethod
    def load(cls, path):
        with zipfile.ZipFile(Path(path)) as model_file:
            state = read_state_dict(model_file.read('policy.pth'))
        layers = [(state[f'q_net.q_net.{i}.weight'].astype(np.float32), state[f'q_net.q_net.{i}.bias'].astype(np.float32)) for i in (0, 2, 4)]
        return cls(layers)

    def q_values(self, observation):
        x = np.asarray(observation, dtype=np.float32).reshape(-1)
        for number, (weight, bias) in enumerate(self.layers):
            x = weight @ x + bias
            if number < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        return x

    def predict(self, observation, deterministic=True):
        if deterministic is not True:
            raise ValueError('Only greedy (deterministic) prediction is supported')
        return np.asarray([int(np.argmax(self.q_values(observation)))], dtype=np.int64), None
