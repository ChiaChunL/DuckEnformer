from pathlib import Path

import tensorflow as tf
from tqdm import tqdm

from src.engine.trainer import Trainer, center_crop_target


class AccumulatingTrainer(Trainer):
    """Trainer with the original effective-batch schedule and micro-batch gradients."""

    def __init__(self, *args, accumulation_steps, **kwargs):
        super().__init__(*args, **kwargs)
        self.accumulation_steps = int(accumulation_steps)
        if self.accumulation_steps < 1:
            raise ValueError('accumulation_steps must be positive')
        self.compute_step = self._make_compute_step()
        self.apply_step = self._make_apply_step()

    def _make_compute_step(self):
        @tf.function
        def compute_step(batch, head):
            with tf.GradientTape() as tape:
                outputs = self.model(batch['sequence'], is_training=True)[head]
                targets = center_crop_target(batch['target'], tf.shape(outputs)[1])
                loss = tf.reduce_mean(tf.keras.losses.poisson(targets, outputs))
            gradients = tape.gradient(loss, self.model.trainable_variables)
            return loss, gradients
        return compute_step

    def _make_apply_step(self):
        @tf.function
        def apply_step(gradients):
            gradients, _ = tf.clip_by_global_norm(gradients, self.clip_norm)
            self.optimizer.apply(gradients, self.model.trainable_variables)
        return apply_step

    def train(self, evaluator_fn):
        stats = self._load_dataset_stats()
        num_train = int(stats['train_seqs'])
        num_valid = int(stats['valid_seqs'])
        steps_per_epoch = num_train // self.batch_size
        total_steps = self.num_epochs * steps_per_epoch
        micro_batch_size = int(self.cfg['pretrained']['micro_batch_size'])
        if micro_batch_size * self.accumulation_steps != self.batch_size:
            raise ValueError('micro_batch_size * accumulation_steps must equal the effective train.batch_size')
        max_val_steps = self.valid_max_steps or max(1, num_valid // micro_batch_size)
        log_every = int(self.cfg['train'].get('log_every_steps', 500))
        self.logger.info(
            f'Gradient accumulation: micro_batch_size={micro_batch_size}, '
            f'accumulation_steps={self.accumulation_steps}, effective_batch_size={self.batch_size}; '
            'optimizer steps, warmup, cosine schedule, and validation checkpoint selection follow the effective batch')

        for epoch in range(self.num_epochs):
            epoch_losses = []
            accumulators = None
            micro_batches = self.train_ds.take(steps_per_epoch * self.accumulation_steps)
            total_micro_batches = steps_per_epoch * self.accumulation_steps
            for micro_index, batch in enumerate(tqdm(
                    micro_batches, total=total_micro_batches,
                    desc=f'Epoch {epoch}', dynamic_ncols=True, leave=True)):
                loss, gradients = self.compute_step(batch, head=self.head)
                if any(gradient is None for gradient in gradients):
                    raise RuntimeError('A trainable variable has no gradient')
                if accumulators is None:
                    accumulators = [tf.Variable(tf.zeros_like(gradient), trainable=False)
                                    for gradient in gradients]
                for accumulator, gradient in zip(accumulators, gradients):
                    accumulator.assign_add(gradient)
                epoch_losses.append(loss)

                if (micro_index + 1) % self.accumulation_steps == 0:
                    self.global_step.assign_add(1)
                    step = int(self.global_step.numpy())
                    lr_value = self._compute_lr(step, total_steps)
                    self.lr_var.assign(lr_value)
                    averaged = [accumulator / self.accumulation_steps for accumulator in accumulators]
                    self.apply_step(averaged)
                    accumulators = None
                    if self.save_every_steps and step % int(self.save_every_steps) == 0:
                        self.manager.save(checkpoint_number=step)
                    if log_every and step % log_every == 0:
                        self.logger.info(f'Epoch {epoch} | Step {step} | lr = {lr_value:.6e}')
            if accumulators is not None:
                raise RuntimeError('Epoch ended with an incomplete gradient-accumulation group')

            train_loss = float(tf.reduce_mean(epoch_losses))
            self.logger.info('Running validation on the complete validation split')
            val_pearson = float(evaluator_fn(
                self.model, self.val_ds, head=self.head,
                max_steps=max_val_steps).numpy().mean())
            self.logger.info(
                f'Epoch {epoch} | train loss {train_loss:.4f} | val PearsonR {val_pearson:.4f}')
            self.manager.save(checkpoint_number=int(self.global_step.numpy()))
            if val_pearson > self.best_val:
                self.best_val = val_pearson
                self.best_manager.save(checkpoint_number=int(self.global_step.numpy()))
                self.best_score_file.write_text(str(self.best_val))
                self.logger.info('New BEST checkpoint saved')
