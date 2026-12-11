"""Train HTR-VT on a line-level dataset.

    python train.py --data IAM                                   # benchmark, paper settings
    python train.py --data LAM --train-split train_25pct --name lam_25pct
    python train.py --data path/to/my_dataset --name mine        # your own data (see htr_vt/data.py)
    python train.py --data IAM --resume                          # continue output/iam/ from last.pth

Writes to output/<name>/: run.log, config.json, TensorBoard events, best_CER.pth, best_WER.pth, last.pth.
"""
import argparse
import json
import logging
import os
import random
import sys

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from htr_vt import metrics
from htr_vt.augment import TrainCollate
from htr_vt.ctc import CTCCodec
from htr_vt.data import BENCHMARKS, IMG_SIZE, LineDataset, build_charset, make_loader, split_files
from htr_vt.inference import default_device, transcribe
from htr_vt.model import HTRVT
from htr_vt.optim import SAM, ModelEma, cosine_lr


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, help=f'benchmark name {list(BENCHMARKS)} or dataset root directory')
    p.add_argument('--train-split', default='train', help='list file <root>/<split>.ln used for training')
    p.add_argument('--val-split', default='val', help='list file used for model selection')
    p.add_argument('--name', help='run name; output goes to <out-dir>/<name> (default: dataset name)')
    p.add_argument('--out-dir', default='output')
    p.add_argument('--resume', action='store_true', help='continue from <out-dir>/<name>/last.pth')
    g = p.add_argument_group('optimisation (defaults = paper)')
    g.add_argument('--batch-size', type=int, default=128, help='the paper uses 128 (24 GB GPU); 32 fits 12 GB')
    g.add_argument('--total-iters', type=int, default=100_000)
    g.add_argument('--warmup-iters', type=int, default=1_000)
    g.add_argument('--lr', type=float, default=1e-3, help='peak learning rate')
    g.add_argument('--weight-decay', type=float, default=0.5)
    g.add_argument('--ema-decay', type=float, default=0.9999)
    g.add_argument('--mask-ratio', type=float, default=0.4, help='share of tokens hidden by span masking')
    g.add_argument('--max-span-length', type=int, default=8)
    g = p.add_argument_group('runtime')
    g.add_argument('--val-batch-size', type=int, default=8)
    g.add_argument('--num-workers', type=int, default=min(8, os.cpu_count() or 1))
    g.add_argument('--eval-every', type=int, default=1_000)
    g.add_argument('--log-every', type=int, default=100)
    g.add_argument('--seed', type=int, default=123)
    args = p.parse_args()
    args.name = args.name or (args.data.lower() if args.data in BENCHMARKS else os.path.basename(os.path.normpath(args.data)))
    return args


def get_logger(run_dir):
    logger = logging.getLogger('htr_vt')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    for handler in (logging.FileHandler(os.path.join(run_dir, 'run.log')), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def infinite(loader):
    while True:
        yield from loader


def ctc_loss(model, images, targets, target_lengths, args, criterion):
    logits = model(images, args.mask_ratio, args.max_span_length, use_masking=True).float()
    log_probs = logits.permute(1, 0, 2).log_softmax(2)                     # (T, B, C)
    input_lengths = torch.full((images.size(0),), log_probs.size(0), dtype=torch.int32, device=images.device)
    with torch.backends.cudnn.flags(enabled=False):
        return criterion(log_probs, targets, input_lengths, target_lengths).mean()


def main():
    args = parse_args()
    run_dir = os.path.join(args.out_dir, args.name)
    os.makedirs(run_dir, exist_ok=True)
    logger = get_logger(run_dir)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = default_device()

    train_set = LineDataset(split_files(args.data, args.train_split))
    val_set = LineDataset(split_files(args.data, args.val_split))
    charset = build_charset(train_set.labels)
    codec = CTCCodec(charset)
    logger.info(f'{len(train_set)} training / {len(val_set)} validation lines, {len(charset)} characters')
    missing = metrics.oov_rate(val_set.labels, charset)
    if missing:
        logger.warning(f'{100 * missing:.2f}% of validation characters never occur in training and cannot be predicted')

    train_iter = infinite(make_loader(train_set, args.batch_size, args.num_workers, shuffle=True,
                                      collate_fn=TrainCollate()))
    val_loader = make_loader(val_set, args.val_batch_size, args.num_workers)

    model = HTRVT(codec.num_classes, img_size=IMG_SIZE).to(device).train()
    ema = ModelEma(model, args.ema_decay)
    optimizer = SAM(model.parameters(), torch.optim.AdamW, lr=1e-7, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    criterion = torch.nn.CTCLoss(reduction='none', zero_infinity=True)
    logger.info(f'{sum(p.numel() for p in model.parameters()):,} parameters, training on {device}')

    start, best_cer, best_wer = 1, float('inf'), float('inf')
    if args.resume:
        state = torch.load(os.path.join(run_dir, 'last.pth'), map_location='cpu')
        model.load_state_dict(state['model'])
        ema.ema.load_state_dict(state['state_dict_ema'])
        optimizer.load_state_dict(state['optimizer'])
        start, best_cer, best_wer = state['iteration'] + 1, state['best_cer'], state['best_wer']
        logger.info(f'resumed from iteration {state["iteration"]}')
    else:
        with open(os.path.join(run_dir, 'config.json'), 'w') as f:
            json.dump(vars(args), f, indent=2)
    logger.info(json.dumps(vars(args), sort_keys=True))
    writer = SummaryWriter(run_dir)

    def checkpoint(iteration, with_optimizer=False):
        state = dict(model=model.state_dict(), state_dict_ema=ema.ema.state_dict(), charset=charset,
                     img_size=IMG_SIZE, iteration=iteration, best_cer=best_cer, best_wer=best_wer, args=vars(args))
        if with_optimizer:
            state['optimizer'] = optimizer.state_dict()
        return state

    running_loss = 0.0
    for it in range(start, args.total_iters + 1):
        lr = cosine_lr(it, args.warmup_iters, args.total_iters, args.lr)
        for group in optimizer.param_groups:
            group['lr'] = lr

        images, labels = next(train_iter)
        images = images.to(device, non_blocking=True)
        targets, target_lengths = (t.to(device) for t in codec.encode(labels))

        loss = ctc_loss(model, images, targets, target_lengths, args, criterion)
        loss.backward()
        optimizer.first_step()
        ctc_loss(model, images, targets, target_lengths, args, criterion).backward()
        optimizer.second_step()
        ema.update(model, num_updates=it / 2)
        running_loss += loss.item()

        if it % args.log_every == 0:
            logger.info(f'Iter : {it} \t LR : {lr:0.5f} \t training loss : {running_loss / args.log_every:0.5f}')
            writer.add_scalar('train/lr', lr, it)
            writer.add_scalar('train/loss', running_loss / args.log_every, it)
            running_loss = 0.0

        if it % args.eval_every == 0 or it == args.total_iters:
            preds = transcribe(ema.ema, codec, val_loader, device)
            val_cer, val_wer = metrics.cer(preds, val_set.labels), metrics.wer(preds, val_set.labels)
            if val_cer < best_cer:
                logger.info(f'CER improved from {best_cer:.4f} to {val_cer:.4f}')
                best_cer = val_cer
                torch.save(checkpoint(it), os.path.join(run_dir, 'best_CER.pth'))
            if val_wer < best_wer:
                logger.info(f'WER improved from {best_wer:.4f} to {val_wer:.4f}')
                best_wer = val_wer
                torch.save(checkpoint(it), os.path.join(run_dir, 'best_WER.pth'))
            torch.save(checkpoint(it, with_optimizer=True), os.path.join(run_dir, 'last.pth'))
            logger.info(f'Val. iter : {it} \t CER : {val_cer:0.4f} \t WER : {val_wer:0.4f}')
            writer.add_scalar('val/CER', val_cer, it)
            writer.add_scalar('val/WER', val_wer, it)

    logger.info(f'done: best validation CER {best_cer:.4f}, WER {best_wer:.4f}')


if __name__ == '__main__':
    main()
