"""Loading checkpoints and transcribing line images."""
import torch

from . import metrics
from .ctc import CTCCodec
from .data import IMG_SIZE, LineDataset, load_charset, make_loader
from .model import HTRVT


def default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_checkpoint(path, charset=None, device=None):
    """Return (model in eval mode with the EMA weights, codec, image size).

    Checkpoints written by this code store their charset. The originally released checkpoints do not:
    pass `charset` as the benchmark they were trained on (IAM, READ, LAM) or a charset.json path.
    """
    device = device or default_device()
    ckpt = torch.load(path, map_location='cpu')
    state = {k.replace('module.', ''): v for k, v in ckpt.get('state_dict_ema', ckpt.get('model')).items()}

    if 'charset' in ckpt:
        chars = ckpt['charset']
    elif charset is not None:
        chars = load_charset(charset)
    else:
        raise ValueError(f'{path} does not store its charset: pass the benchmark it was trained on '
                         f'(e.g. --charset IAM) or a charset.json file')

    num_classes = state['head.weight'].shape[0]
    if len(chars) + 1 > num_classes:
        raise ValueError(f'charset has {len(chars)} characters but {path} has only {num_classes - 1} output '
                         f'classes besides the blank: wrong --charset?')

    img_size = tuple(ckpt.get('img_size', IMG_SIZE))
    model = HTRVT(num_classes, img_size=img_size)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), CTCCodec(chars), img_size


@torch.no_grad()
def transcribe(model, codec, loader, device=None):
    """Greedy transcriptions for every batch of a DataLoader yielding (images, labels)."""
    device = device or next(model.parameters()).device
    preds = []
    for images, _ in loader:
        preds += codec.decode(model(images.to(device)))
    return preds


def evaluate(model, codec, files, img_size, batch_size=8, num_workers=4):
    """Transcribe `files` and score them against their .txt transcriptions. Returns (summary, per-line rows)."""
    dataset = LineDataset(files, img_size=img_size)
    preds = transcribe(model, codec, make_loader(dataset, batch_size, num_workers))
    refs = dataset.labels
    rows = [dict(file=f, ref=r, pred=p, cer=metrics.char_errors(p, r) / max(len(r), 1))
            for f, r, p in zip(files, refs, preds)]
    summary = dict(lines=len(refs), cer=metrics.cer(preds, refs), wer=metrics.wer(preds, refs),
                   exact_match=sum(p == r for p, r in zip(preds, refs)) / max(len(refs), 1),
                   oov=metrics.oov_rate(refs, codec.charset))
    return summary, rows
