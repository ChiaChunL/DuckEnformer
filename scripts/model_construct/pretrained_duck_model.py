from pathlib import Path
import sys

import numpy as np
import sonnet as snt
import tensorflow as tf

PROJECT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
OFFICIAL = BASE / 'official_enformer'
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(OFFICIAL))
from src.models import enformer
import enformer as official_enformer


def load_official_model(cfg, pooling_type=None):
    checkpoint_path = Path(cfg['pretrained']['checkpoint_path'])
    if not Path(str(checkpoint_path) + '.index').is_file():
        raise FileNotFoundError(f'Missing official checkpoint index: {checkpoint_path}.index')
    if not list(checkpoint_path.parent.glob(checkpoint_path.name + '.data-*')):
        raise FileNotFoundError(f'Missing official checkpoint data: {checkpoint_path}.data-*')
    pooling = pooling_type or cfg['pretrained'].get('pooling_type', 'max')
    model = official_enformer.Enformer(pooling_type=pooling)
    dummy = tf.zeros((1, 196608, 4), dtype=tf.float32)
    outputs = model(dummy, is_training=False)
    if outputs['human'].shape != (1, 896, 5313) or outputs['mouse'].shape != (1, 896, 1643):
        raise RuntimeError('Unexpected official Enformer output shapes')
    status = tf.train.Checkpoint(module=model).restore(str(checkpoint_path))
    status.assert_existing_objects_matched()
    return model


class PretrainedDuckEnformer(snt.Module):
    """Official non-pooling Enformer weights, Duck max pooling, and a new duck head."""

    def __init__(self, checkpoint_path, pooling_type='max', official_model=None, name='pretrained_duck_enformer'):
        super().__init__(name=name)
        cfg = {'pretrained': {'checkpoint_path': str(checkpoint_path), 'pooling_type': pooling_type}}
        pretrained = official_model if official_model is not None else load_official_model(cfg)
        self._pretrained_trunk = pretrained.trunk
        self._checkpoint_path = str(checkpoint_path)
        self._pooling_type = pooling_type
        with tf.name_scope('heads'):
            self._head = enformer.Sequential(
                lambda: [snt.Linear(240), tf.nn.softplus], name='head_duck')

    @property
    def trunk(self):
        return self._pretrained_trunk

    @property
    def heads(self):
        return {'duck': self._head}

    def __call__(self, inputs, is_training):
        embedding = self._pretrained_trunk(inputs, is_training=is_training)
        return {'duck': self._head(embedding, is_training=is_training)}


def setup_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise RuntimeError('A GPU is required for pretrained Enformer fine-tuning')
    tf.config.set_visible_devices(gpus[0], 'GPU')
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    return gpus[0].name


def build_model(cfg, official_model=None):
    model = PretrainedDuckEnformer(
        cfg['pretrained']['checkpoint_path'],
        pooling_type=cfg['pretrained'].get('pooling_type', 'max'),
        official_model=official_model)
    dummy = tf.zeros((1, 196608, 4), dtype=tf.float32)
    trunk_embedding = model.trunk(dummy, is_training=False)
    if trunk_embedding.shape != (1, 896, 3072):
        raise RuntimeError(f'Unexpected pretrained trunk shape: {trunk_embedding.shape}')
    output = model(dummy, is_training=False)['duck']
    if output.shape != (1, 896, 240) or not np.isfinite(output.numpy()).all():
        raise RuntimeError('Duck head forward-pass validation failed')
    if len(model.trunk.trainable_variables) == 0:
        raise RuntimeError('No trainable variables in the pretrained trunk')
    return model, trunk_embedding, output


def model_summary(model, cfg):
    count = lambda variables: int(sum(np.prod(variable.shape) for variable in variables))
    return {
        'model_type': 'Official non-pooling Enformer weights with Duck max pooling and a new 240-track duck head',
        'initialization': 'Official DeepMind Sonnet checkpoint restores every max-pooling trunk variable; official softmax-pooling matrices are not used; new duck head',
        'checkpoint_path': cfg['pretrained']['checkpoint_path'],
        'source_commit': cfg['pretrained'].get('source_commit'),
        'hub_handle_for_reference_comparison': cfg['pretrained'].get('hub_handle'),
        'pooling_type': cfg['pretrained'].get('pooling_type', 'max'),
        'input_length': 196608,
        'output_shape': [1, 896, 240],
        'pretrained_trunk_output_shape': [1, 896, 3072],
        'fine_tune_mode': 'All max-pooling trunk parameters and the new duck head are trainable',
        'trainable_parameter_count': count(model.trainable_variables),
        'pretrained_trunk_trainable_parameter_count': count(model.trunk.trainable_variables),
        'non_trainable_scalar_parameter_count': count([v for v in model.variables if not v.trainable]),
        'dataset': cfg['data']['dataset_name'],
        'selection': 'Best validation mean Pearson; test data are not used to select the checkpoint',
    }
