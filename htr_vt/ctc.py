"""Mapping between text and CTC class indices (0 is the blank)."""
import torch


class CTCCodec:
    def __init__(self, charset):
        self.charset = charset
        self.index = {c: i + 1 for i, c in enumerate(charset)}

    @property
    def num_classes(self):
        return len(self.charset) + 1

    def encode(self, texts):
        """List of strings -> (concatenated targets, target lengths), as expected by nn.CTCLoss."""
        targets = [self.index[c] for text in texts for c in text]
        return torch.IntTensor(targets), torch.IntTensor([len(t) for t in texts])

    def decode(self, logits):
        """Greedy decoding of (B, T, C) model outputs: best class per frame, merge repeats, drop blanks.
        Classes beyond the charset (possible with some released checkpoints) are dropped as well."""
        best = logits.float().log_softmax(2).argmax(2).tolist()
        texts = []
        for seq in best:
            chars = [self.charset[k - 1] for i, k in enumerate(seq)
                     if k != 0 and (i == 0 or seq[i - 1] != k) and k <= len(self.charset)]
            texts.append(''.join(chars))
        return texts
