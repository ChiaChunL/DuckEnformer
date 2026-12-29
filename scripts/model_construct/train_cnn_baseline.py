from pathlib import Path
import argparse
import json
import random
import sys

import numpy as np
import sonnet as snt
import tensorflow as tf
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.models import enformer
from src.datasets.dataset import get_dataset
from src.engine.evaluate import evaluate_model
from src.engine.trainer import Trainer
from src.utils.logger_util import get_logger


def setup_gpu(logger):
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        logger.warning('No GPU detected; CPU training is not supported for this baseline')
        raise RuntimeError('A GPU is required for CNN baseline training')
    tf.config.set_visible_devices(gpus[0], 'GPU')
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    logger.info(f'Using GPU: {gpus[0].name}')


def main(args):
    logger = get_logger(name=Path(__file__).stem,
                        output_dir=args.Proj_dir / 'logs', log_type='Train', level='INFO')
    setup_gpu(logger)
    config_path = PROJECT / 'configs/cnn_only.yaml'
    cfg = yaml.safe_load(config_path.read_text())
    seed = int(cfg['train']['seed'])
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    run_id = args.run_id or 'cnn_only_20261027'
    logger.info(f'Run ID: {run_id}; seed: {seed}')
    logger.info('Config:\n' + yaml.dump(cfg, sort_keys=False))

    batch_size = int(cfg['train']['batch_size'])
    train_ds = (
        get_dataset(cfg['data']['dataset_name'], 'train', dataset_root=cfg['data']['dataset_root'])
        .shuffle(int(cfg['data']['shuffle_buffer']), seed=seed, reshuffle_each_iteration=True)
        .batch(batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        get_dataset(cfg['data']['dataset_name'], 'valid', dataset_root=cfg['data']['dataset_root'])
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = enformer.Enformer(
        channels=cfg['model']['channels'],
        num_heads=cfg['model']['num_heads'],
        num_transformer_layers=cfg['model']['num_transformer_layers'],
        pooling_type=cfg['model']['pooling_type'],
    )
    dummy = tf.zeros((1, 196608, 4), dtype=tf.float32)
    output = model(dummy, is_training=False)['duck']
    assert output.shape == (1, 896, 240)
    model_summary = {
        'run_id': run_id,
        'model_type': 'CNN-only structural ablation without Transformer layers',
        'transformer_layers': cfg['model']['num_transformer_layers'],
        'trainable_parameter_count': int(sum(np.prod(v.shape) for v in model.trainable_variables)),
        'dataset': cfg['data']['dataset_name'],
        'seed': seed,
        'output_shape': list(output.shape),
    }
    run_dir = args.Proj_dir / 'checkpoints/duck_enformer' / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'model_summary.json').write_text(json.dumps(model_summary, ensure_ascii=False, indent=2))
    logger.info(json.dumps(model_summary))

    lr = tf.Variable(0.0, trainable=False)
    optimizer = snt.optimizers.Adam(lr)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        lr_var=lr,
        train_ds=train_ds,
        val_ds=val_ds,
        cfg=cfg,
        proj_dir=args.Proj_dir,
        run_id=run_id,
        logger=logger,
        config_path=config_path,
        resume=args.resume,
    )
    trainer.train(evaluator_fn=evaluate_model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train the CNN-only DuckEnformer ablation.')
    parser.add_argument('--Proj_dir', type=Path,
                        default=PROJECT)
    parser.add_argument('--run_id', type=str, default=None)
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
