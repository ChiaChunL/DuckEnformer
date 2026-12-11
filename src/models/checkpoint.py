"""Construct and strictly restore the model described by a DuckEnformer checkpoint config."""

from pathlib import Path
from typing import Dict

import tensorflow as tf

from .enformer import Enformer
from .finetuned import DuckEnformerSFT


def build_model_from_cfg(cfg: Dict) -> tf.Module:
    """
    Strictly build model from cfg to match checkpoint shapes.
    Expected keys:
      cfg['model']['channels']
      cfg['model']['num_heads']
      cfg['model']['num_transformer_layers']
      cfg['model']['pooling_type']
    """
    m = cfg.get("model", {})
    required = ["channels", "num_heads", "num_transformer_layers", "pooling_type"]
    missing = [k for k in required if k not in m]
    if missing:
        raise KeyError(f"Config missing model keys: {missing}")

    model_type = m.get("name", "enformer")
    if model_type == "cnn_only_baseline" and int(m["num_transformer_layers"]) != 0:
        raise ValueError("CNN-only requires num_transformer_layers: 0.")
    constructor = DuckEnformerSFT if model_type == "pretrained_enformer_full_finetune" else Enformer
    return constructor(
        channels=int(m["channels"]),
        num_heads=int(m["num_heads"]),
        num_transformer_layers=int(m["num_transformer_layers"]),
        pooling_type=str(m["pooling_type"]),
    )


def restore_model(model: tf.Module, ckpt_dir: Path, logger=None, seq_length: int = 196_608):
    ckpt = tf.train.Checkpoint(model=model)
    latest = tf.train.latest_checkpoint(str(ckpt_dir))
    if latest is None:
        raise RuntimeError(f"No checkpoint found under: {ckpt_dir}")

    if logger:
        logger.info(f"Restoring from: {latest}")

    # Sonnet creates its variables at first call. Materialize them before checking
    # the restore, so an incompatible trunk or head cannot silently stay random.
    inputs = tf.zeros((1, seq_length, 4), dtype=tf.float32)
    if tf.distribute.in_cross_replica_context():
        # Sonnet's CrossReplicaBatchNorm requires a replica context.
        tf.distribute.get_strategy().run(model, args=(inputs,), kwargs={"is_training": False})
    else:
        model(inputs, is_training=False)
    status = ckpt.restore(latest)
    status.assert_existing_objects_matched()
    status.expect_partial()  # Training checkpoints also contain optimizer state.

    # A CNN is a subset of the non-SFT transformer model: matching every live
    # variable alone would accept a transformer checkpoint for a CNN config.
    saved_weights = [
        name for name, _ in tf.train.list_variables(latest)
        if name.startswith("model/") and name.endswith("/.ATTRIBUTES/VARIABLE_VALUE")
        and "/.OPTIMIZER_SLOT/" not in name
    ]
    if len(saved_weights) != len(model.variables):
        raise ValueError(
            f"Model config expects {len(model.variables)} variables, "
            f"but checkpoint {latest} contains {len(saved_weights)} model variables."
        )

    if logger:
        logger.info("Model loaded successfully ✅")
