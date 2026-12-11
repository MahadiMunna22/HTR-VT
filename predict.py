"""Transcribe handwritten line images (no ground truth needed).

    python predict.py line1.png line2.jpg                                    # default: IAM model
    python predict.py examples/ --checkpoint output/read/best_CER.pth --charset READ   # a whole folder
    python predict.py my_lines/ --out transcriptions.tsv

Each image should hold one line of text; any size, colour or greyscale. It is resized to 64 px height
(width capped at 512 px) and padded, exactly as during training. The default checkpoint is the IAM model
(modern English); use the READ (early modern German) or LAM (Italian) models for those scripts.
"""
import argparse
import csv
import os

from htr_vt.data import IMAGE_EXTS, LineDataset, make_loader
from htr_vt.inference import load_checkpoint, transcribe


def collect_images(inputs):
    files = []
    for item in inputs:
        if os.path.isdir(item):
            files += sorted(os.path.join(item, f) for f in os.listdir(item) if f.lower().endswith(IMAGE_EXTS))
        else:
            files.append(item)
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs', nargs='+', help='image files and/or folders of images')
    p.add_argument('--checkpoint', default='output/iam/best_CER.pth')
    p.add_argument('--charset', help='benchmark name or charset.json, for checkpoints that do not store one '
                                     '(default: IAM when using the default checkpoint)')
    p.add_argument('--out', help='also write the transcriptions to this .tsv file')
    p.add_argument('--batch-size', type=int, default=16)
    args = p.parse_args()

    files = collect_images(args.inputs)
    if not files:
        p.error('no images found')
    charset = args.charset or ('IAM' if args.checkpoint == p.get_default('checkpoint') else None)
    model, codec, img_size = load_checkpoint(args.checkpoint, charset)
    texts = transcribe(model, codec, make_loader(LineDataset(files, labelled=False, img_size=img_size),
                                                 args.batch_size, num_workers=0))

    for f, t in zip(files, texts):
        print(f'{f}\t{t}')
    if args.out:
        with open(args.out, 'w', newline='', encoding='utf-8') as fh:
            csv.writer(fh, delimiter='\t').writerows([['file', 'transcription'], *zip(files, texts)])


if __name__ == '__main__':
    main()
