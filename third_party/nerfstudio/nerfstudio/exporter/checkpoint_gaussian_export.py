"""Export Splatfacto and SuGaR checkpoints to binary PLY."""
from collections import OrderedDict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml


class UnsupportedCheckpointExport(ValueError):
    """The configuration or checkpoint is outside the builder format."""


def _field(node, name):
    if not isinstance(node, yaml.MappingNode):
        raise UnsupportedCheckpointExport('Expected a configuration mapping')
    for key, value in node.value:
        if key.value == name:
            return value
    raise UnsupportedCheckpointExport(f'Missing configuration field: {name}')


def _text(node):
    if not isinstance(node, yaml.ScalarNode):
        raise UnsupportedCheckpointExport('Expected a scalar configuration field')
    return node.value


def _path(node):
    if node.tag == 'tag:yaml.org,2002:python/object/apply:pathlib.PosixPath':
        if not isinstance(node, yaml.SequenceNode):
            raise UnsupportedCheckpointExport('Unsupported serialized path')
        return Path(*(_text(part) for part in node.value))
    if node.tag == 'tag:yaml.org,2002:str':
        return Path(_text(node))
    raise UnsupportedCheckpointExport(f'Unsupported path type: {node.tag}')


def checkpoint_from_config(config_path):
    """Resolve the trained checkpoint from the output directory in the YAML config."""
    config = yaml.compose(Path(config_path).read_text())
    if config.tag != 'tag:yaml.org,2002:python/object:nerfstudio.engine.trainer.TrainerConfig':
        raise UnsupportedCheckpointExport('Unsupported trainer configuration')
    pipeline = _field(config, 'pipeline')
    if _field(pipeline, '_target').tag != 'tag:yaml.org,2002:python/name:nerfstudio.pipelines.base_pipeline.VanillaPipeline':
        raise UnsupportedCheckpointExport('Unsupported pipeline class')
    model = _field(pipeline, 'model')
    model_targets = {
        'splatfacto': 'nerfstudio.models.splatfacto.SplatfactoModel',
        'splatfacto-sugar': 'nerfstudio.models.splatfacto_sugar.SplatfactoSugarModel',
    }
    method = _text(_field(config, 'method_name'))
    target = 'tag:yaml.org,2002:python/name:' + model_targets.get(method, '')
    if method not in model_targets or _field(model, '_target').tag != target:
        raise UnsupportedCheckpointExport('Unsupported Gaussian model class')
    degree = int(_text(_field(model, 'sh_degree')))
    if degree < 1:
        raise UnsupportedCheckpointExport('SH degree zero requires the reference color conversion')
    name = _field(config, 'experiment_name')
    if name.tag == 'tag:yaml.org,2002:null':
        raise UnsupportedCheckpointExport('Unresolved experiment name')
    output_dir = _path(_field(config, 'output_dir'))
    base = Path(f'{output_dir}/{_text(name)}/{method}/{_text(_field(config, "timestamp"))}')
    directory = base / _path(_field(config, 'relative_model_dir'))
    step_node = _field(config, 'load_step')
    if step_node.tag == 'tag:yaml.org,2002:null':
        # Use the same numeric step selection as eval_load_checkpoint, not ctime.
        step = sorted(int(p.name[p.name.find('-') + 1:p.name.find('.')]) for p in directory.iterdir())[-1]
    else:
        step = int(_text(step_node))
    checkpoint = directory / f'step-{step:09d}.ckpt'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint, degree


def gaussian_fields(state, sh_degree):
    """Return reference-export fields, preserving stored logits/log scales/quats."""
    if sh_degree < 1:
        raise UnsupportedCheckpointExport('Checkpoint export requires a positive spherical harmonic degree')
    if 'pipeline' not in state:
        raise UnsupportedCheckpointExport('Missing pipeline state')
    # Mirror the supported pipeline/DDP prefixes rather than matching arbitrary suffixes.
    pipeline = {(key[len('module.'):] if key.startswith('module.') else key): value
                for key, value in state['pipeline'].items()}
    params = {}
    for name in ('means', 'features_dc', 'features_rest', 'opacities', 'scales', 'quats'):
        keys = [prefix + name for prefix in ('_model.gauss_params.', '_model.module.gauss_params.')
                if prefix + name in pipeline]
        if len(keys) != 1:
            raise UnsupportedCheckpointExport(f'Unsupported Gaussian parameter key: {name}')
        value = pipeline[keys[0]]
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise UnsupportedCheckpointExport('Fast export requires float32 checkpoint tensors')
        params[name] = value.detach().cpu()
    n = params['means'].shape[0]
    shapes = {'means': (n, 3), 'features_dc': (n, 3),
              'features_rest': (n, (sh_degree + 1) ** 2 - 1, 3),
              'opacities': (n, 1), 'scales': (n, 3), 'quats': (n, 4)}
    if any(tuple(params[name].shape) != shape for name, shape in shapes.items()):
        raise UnsupportedCheckpointExport('Unsupported Gaussian tensor shapes')
    positions = params['means'].numpy()
    fields = OrderedDict((name, positions[:, i]) for i, name in enumerate(('x', 'y', 'z')))
    fields.update((name, np.zeros(n, dtype=np.float32)) for name in ('nx', 'ny', 'nz'))
    dc = params['features_dc'].contiguous().numpy()
    fields.update((f'f_dc_{i}', dc[:, i, None]) for i in range(3))
    rest = params['features_rest'].transpose(1, 2).contiguous().numpy().reshape(n, -1)
    fields.update((f'f_rest_{i}', rest[:, i, None]) for i in range(rest.shape[1]))
    fields['opacity'] = params['opacities'].numpy()
    for name, prefix in (('scales', 'scale'), ('quats', 'rot')):
        values = params[name].numpy()
        fields.update((f'{prefix}_{i}', values[:, i, None]) for i in range(values.shape[1]))

    select = np.ones(n, dtype=bool)
    for values in fields.values():
        # For 1D positions, a non-finite value invalidates the entire array.
        select = np.logical_and(select, np.isfinite(values).all(axis=-1))
    select[fields['opacity'].squeeze(axis=-1) < -5.5373] = False
    return OrderedDict((name, values[select]) for name, values in fields.items())


def write_gaussian_ply(filename, fields):
    """Vectorized writer with the same header, field order and float32 bytes."""
    count = len(next(iter(fields.values())))
    if count == 0 or any(value.size != count or value.dtype.kind != 'f' for value in fields.values()):
        raise ValueError('All tensors must be nonempty float arrays of the same length')
    vertices = np.empty(count, dtype=[(name, '<f4') for name in fields])
    for name, values in fields.items():
        vertices[name] = values.reshape(-1)
    header = ['ply', 'format binary_little_endian 1.0',
              f'comment Generated by Nerstudio {version("nerfstudio")}',
              'comment Vertical Axis: z', f'element vertex {count}']
    header.extend(f'property float {name}' for name in fields)
    header.append('end_header')
    with Path(filename).open('wb') as stream:
        stream.write(('\n'.join(header) + '\n').encode())
        stream.write(vertices.tobytes())


def export_checkpoint(config_path, output_path):
    checkpoint, degree = checkpoint_from_config(config_path)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    fields = gaussian_fields(state, degree)
    write_gaussian_ply(output_path, fields)
    print(f'[Export] CPU checkpoint export: {checkpoint} ({len(fields["x"])} Gaussians)')
    return checkpoint
