from pathlib import Path
import hashlib
import json
import traceback

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import yaml

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def comparison(reference, restored, species):
    x = reference[species].numpy().ravel().astype(np.float64)
    y = restored[species].numpy().ravel().astype(np.float64)
    difference = np.abs(x - y)
    return {
        'shape': list(reference[species].shape),
        'reference_all_finite': bool(np.isfinite(x).all()),
        'restored_all_finite': bool(np.isfinite(y).all()),
        'flattened_pearson': float(np.corrcoef(x, y)[0, 1]),
        'max_abs_difference': float(difference.max()),
        'mean_abs_difference': float(difference.mean()),
    }


def main():
    config_path = PROJECT / 'configs/duck_sft.yaml'
    cfg = yaml.safe_load(config_path.read_text())
    checkpoint_path = Path(cfg['pretrained']['checkpoint_path'])
    report = checkpoint_path.parent / cfg['pretrained']['availability_check_required']
    report.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        'load_method': 'tf.train.Checkpoint(module=official_enformer.Enformer()).restore(...)',
        'checkpoint_path': str(checkpoint_path),
        'source_commit': cfg['pretrained']['source_commit'],
    }
    try:
        from pretrained_duck_model import build_model, load_official_model, model_summary
        official = load_official_model(cfg, pooling_type='attention')
        summary['official_restore_assertion'] = 'assert_existing_objects_matched passed for both the attention-pooling reference and max-pooling Duck model'
        summary['official_softmax_pooling_weights'] = 'Used only in the reference comparison; intentionally not transferred to the max-pooling Duck architecture'
        wrapper, embedding, output = build_model(cfg)
        summary.update(model_summary(wrapper, cfg))
        summary['num_trunk_trainable_scalar_parameters'] = summary['pretrained_trunk_trainable_parameter_count']
        summary['num_trainable_scalar_parameters'] = summary['trainable_parameter_count']
        summary['duck_input_trunk_all_finite'] = bool(np.isfinite(embedding.numpy()).all())
        summary['wrapper_output_all_finite'] = bool(np.isfinite(output.numpy()).all())

        inputs = tf.zeros((1, 196608, 4), dtype=tf.float32)
        reference = official(inputs, is_training=False)
        hub_module = hub.load(cfg['pretrained']['hub_handle']).model
        padded = tf.pad(inputs, [[0, 0], [98304, 98304], [0, 0]])
        restored = hub_module.predict_on_batch(padded)
        summary['reference_comparison'] = {
            species: comparison(reference, restored, species) for species in ['human', 'mouse']
        }
        summary['reference_comparison_rule'] = 'The 196608-bp input is centered in a 393216-bp zero-padded TF Hub input; flattened Pearson must exceed 0.99 for both species.'

        del hub_module, restored, reference, padded, official
        from src.datasets.dataset import get_dataset
        train_dataset = get_dataset(cfg['data']['dataset_name'], 'train', dataset_root=cfg['data']['dataset_root'])
        train_batch = next(iter(train_dataset.batch(1).take(1)))
        train_inputs = train_batch['sequence']
        targets = train_batch['target'][:, 320:1216, :]
        variables = wrapper.trainable_variables
        trunk_ids = {id(variable) for variable in wrapper.trunk.trainable_variables}
        head_ids = {id(variable) for variable in wrapper.heads['duck'].trainable_variables}
        with tf.GradientTape() as tape:
            predictions = wrapper(train_inputs, is_training=True)['duck']
            loss = tf.reduce_mean(tf.keras.losses.poisson(targets, predictions))
        prediction_values = predictions.numpy()
        summary['training_predictions_all_finite'] = bool(np.isfinite(prediction_values).all())
        summary['training_predictions_min'] = float(prediction_values.min())
        summary['training_predictions_max'] = float(prediction_values.max())
        summary['gradient_input'] = 'One real training sequence and its observed target; original Poisson loss and is_training=True'
        gradients = tape.gradient(loss, variables)
        gradient_summary = {'variables': len(variables), 'none_gradients': 0,
                            'nonfinite_gradients': 0, 'trunk_nonzero_gradients': 0,
                            'head_nonzero_gradients': 0}
        for variable, gradient in zip(variables, gradients):
            if gradient is None:
                gradient_summary['none_gradients'] += 1
                continue
            values = gradient.numpy()
            gradient_summary['nonfinite_gradients'] += int((~np.isfinite(values)).sum())
            if np.any(values != 0) and id(variable) in trunk_ids:
                gradient_summary['trunk_nonzero_gradients'] += 1
            if np.any(values != 0) and id(variable) in head_ids:
                gradient_summary['head_nonzero_gradients'] += 1
        summary['gradient_smoke'] = gradient_summary
        summary['gradient_loss'] = float(loss.numpy())

        summary['checkpoint_files'] = {}
        for path in [Path(str(checkpoint_path) + '.index'),
                     *sorted(checkpoint_path.parent.glob(checkpoint_path.name + '.data-*'))]:
            summary['checkpoint_files'][path.name] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
        source_commit = json.loads((BASE / 'official_enformer/source_commit.json').read_text())
        summary['official_source'] = source_commit
        summary['official_source']['enformer_sha256'] = sha256(BASE / 'official_enformer/enformer.py')
        summary['official_source']['attention_module_sha256'] = sha256(BASE / 'official_enformer/attention_module.py')

        reference_ok = all(item['reference_all_finite'] and item['restored_all_finite']
                           and item['flattened_pearson'] > 0.99
                           for item in summary['reference_comparison'].values())
        gradients_ok = (gradient_summary['none_gradients'] == 0
                        and gradient_summary['nonfinite_gradients'] == 0
                        and gradient_summary['trunk_nonzero_gradients'] > 0
                        and gradient_summary['head_nonzero_gradients'] > 0
                        and summary['training_predictions_all_finite']
                        and np.isfinite(summary['gradient_loss']))
        summary['pooling_and_parameter_count_match_duck'] = summary['trainable_parameter_count'] == 222227184
        summary['fine_tune_trunk_possible'] = bool(
            summary['duck_input_trunk_all_finite'] and summary['wrapper_output_all_finite']
            and summary['pretrained_trunk_trainable_parameter_count'] > 0
            and summary['pooling_and_parameter_count_match_duck']
            and reference_ok and gradients_ok)
        summary['success'] = summary['fine_tune_trunk_possible']
    except Exception as exc:
        summary.update({'success': False, 'fine_tune_trunk_possible': False,
                        'error_type': type(exc).__name__, 'error': str(exc),
                        'traceback': traceback.format_exc()})
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not summary['success']:
        raise RuntimeError('Pretrained checkpoint restoration or gradient validation failed')


if __name__ == '__main__':
    main()
