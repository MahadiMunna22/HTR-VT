"""Cross-dataset generalisation: each benchmark model transcribes every benchmark's test set, without retraining.

    python -m experiments.cross_dataset              # uses output/{iam,read,lam}/best_CER.pth

Prints a source x target table and writes output/experiments/cross_dataset.json. The OOV column is the share
of target characters that the source model cannot output at all, separating vocabulary gaps from transfer.
"""
import argparse
import json
import os

from htr_vt.data import split_files
from htr_vt.inference import evaluate, load_checkpoint

RUNS = {'IAM': 'iam', 'READ': 'read', 'LAM': 'lam'}  # benchmark -> run directory under --runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', default='output', help='directory holding the iam/, read/ and lam/ runs')
    p.add_argument('--out', default='output/experiments/cross_dataset.json')
    args = p.parse_args()

    results = []
    print(f"{'source':<6} {'target':<6} {'CER':>8} {'WER':>8} {'tgt_char_OOV%':>14}", flush=True)
    for src, run in RUNS.items():
        model, codec, img_size = load_checkpoint(os.path.join(args.runs, run, 'best_CER.pth'), charset=src)
        for tgt in RUNS:
            s, _ = evaluate(model, codec, split_files(tgt, 'test'), img_size)
            results.append(dict(source=src, target=tgt, cer=s['cer'], wer=s['wer'], oov=s['oov']))
            print(f"{src:<6} {tgt:<6} {100 * s['cer']:7.2f}% {100 * s['wer']:7.2f}% {100 * s['oov']:13.2f}%", flush=True)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()
