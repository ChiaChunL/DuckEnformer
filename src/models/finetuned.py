"""Model object layout of the supervised fine-tuned DuckEnformer checkpoint."""

import sonnet as snt

from .enformer import Enformer


class DuckEnformerSFT(snt.Module):
    """Restore the fine-tuned trunk and duck head directly from the duck weights."""

    def __init__(self, **architecture):
        super().__init__(name="pretrained_duck_enformer")
        network = Enformer(**architecture)
        # Keep the attribute paths used by the original TensorFlow checkpoint.
        self._pretrained_trunk = network.trunk
        self._head = network.heads["duck"]

    def __call__(self, inputs, is_training):
        embedding = self._pretrained_trunk(inputs, is_training=is_training)
        return {"duck": self._head(embedding, is_training=is_training)}
