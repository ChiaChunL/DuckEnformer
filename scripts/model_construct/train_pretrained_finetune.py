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
from pretrained_duck_model import build_model, model_summary, setup_gpu
from src.datasets.dataset import get_dataset
from src.engine.evaluate import evaluate_model
from accumulating_trainer import AccumulatingTrainer
from src.utils.logger_util import get_logger


class InitializationLogger:
    def __init__(self, logger, pretrained):
        self.logger = logger
        self.pretrained = pretrained

    def info(self, message):
        if self.pretrained and message == 'Training from scratch (resume disabled)':
            message = 'Checkpoint resume disabled; initialized from the official pretrained Enformer trunk'
        self.logger.info(message)

    def __getattr__(self, name):
        return getattr(self.logger, name)


def main(args):
    raw_logger = get_logger(name=Path(__file__).stem, output_dir=args.Proj_dir / 'logs',
                            log_type='Train', level='INFO')
    gpu_name = setup_gpu()
    raw_logger.info(f'Using GPU: {gpu_name}')
    config_path = PROJECT / 'configs/duck_sft.yaml'
    cfg = yaml.safe_load(config_path.read_text())
    pretrained = cfg['pretrained']
    availability_path = Path(pretrained['checkpoint_path']).parent / pretrained['availability_check_required']
    if not availability_path.is_file():
        raise FileNotFoundError('Run scripts/model_construct/inspect_pretrained_enformer.py first.')
    availability = json.loads(availability_path.read_text())
    if availability.get('checkpoint_path') != pretrained['checkpoint_path'] or availability.get('source_commit') != pretrained['source_commit']:
        raise ValueError('The Enformer source or checkpoint changed. Repeat the pretrained model check.')
    if not availability.get('success') or not availability.get('fine_tune_trunk_possible'):
        raise RuntimeError('Pretrained availability check has not passed; refusing to start fine-tuning')
    seed = int(cfg['train']['seed'])
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    run_id = args.run_id or 'pretrained_enformer_full_ft_20261104'
    raw_logger.info(f'Run ID: {run_id}; seed: {seed}; initialization: official pretrained Enformer trunk')
    raw_logger.info('Config:\n' + yaml.dump(cfg, sort_keys=False))

    model, trunk_embedding, output = build_model(cfg)
    summary = model_summary(model, cfg)
    if summary['pretrained_trunk_trainable_parameter_count'] != availability['num_trunk_trainable_scalar_parameters']:
        raise RuntimeError('Trainable pretrained-trunk parameter count differs from the availability check')
    summary.update({'run_id': run_id, 'seed': seed, 'gpu_name': gpu_name,
                    'availability_check': str(availability_path),
                    'availability_check_success': availability['success']})

    micro_batch_size = int(cfg['pretrained']['micro_batch_size'])
    accumulation_steps = int(cfg['pretrained']['gradient_accumulation_steps'])
    if micro_batch_size * accumulation_steps != int(cfg['train']['batch_size']):
        raise ValueError('Gradient accumulation must preserve the effective train.batch_size')
    summary.update({'micro_batch_size': micro_batch_size,
                    'gradient_accumulation_steps': accumulation_steps,
                    'effective_batch_size': int(cfg['train']['batch_size'])})
    run_dir = args.Proj_dir / 'checkpoints/duck_enformer' / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'model_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    raw_logger.info(f'Effective batch {cfg["train"]["batch_size"]} = micro batch {micro_batch_size} × {accumulation_steps}')
    train_ds = (get_dataset(cfg['data']['dataset_name'], 'train', dataset_root=cfg['data']['dataset_root'])
                .shuffle(int(cfg['data']['shuffle_buffer']), seed=seed, reshuffle_each_iteration=True)
                .batch(micro_batch_size, drop_remainder=True)
                .prefetch(tf.data.AUTOTUNE))
    val_ds = (get_dataset(cfg['data']['dataset_name'], 'valid', dataset_root=cfg['data']['dataset_root'])
              .batch(micro_batch_size)
              .prefetch(tf.data.AUTOTUNE))
    lr = tf.Variable(0.0, trainable=False)
    optimizer = snt.optimizers.Adam(lr)
    trainer = AccumulatingTrainer(model=model, optimizer=optimizer, lr_var=lr,
                                  train_ds=train_ds, val_ds=val_ds, cfg=cfg,
                                  proj_dir=args.Proj_dir, run_id=run_id,
                                  logger=InitializationLogger(raw_logger, not args.resume),
                                  config_path=config_path, resume=args.resume,
                                  accumulation_steps=accumulation_steps)
    trainer.train(evaluator_fn=evaluate_model)
    raw_logger.info('Fine-tuning epochs completed; best checkpoint was selected only by validation Pearson')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tune the Enformer trunk and the 240-track duck head.')
    parser.add_argument('--Proj_dir', type=Path, default=PROJECT)
    parser.add_argument('--run_id', type=str, default=None)
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
