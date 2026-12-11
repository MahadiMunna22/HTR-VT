"""Evaluate a checkpoint: character and word error rates on a labelled set of line images.

    python evaluate.py --checkpoint output/iam/best_CER.pth --data IAM                # IAM test split
    python evaluate.py --checkpoint output/iam/best_CER.pth --data IAM --split val
    python evaluate.py --checkpoint output/iam/best_CER.pth --data path/to/my_lines   # your own data
    python evaluate.py --checkpoint output/iam/best_CER.pth --data LAM --out results/iam_on_lam --html

--data is a benchmark name (IAM, READ, LAM), a dataset root with <split>.ln and lines/, or simply a
folder of line images with a same-named .txt transcription next to each image.

Checkpoints trained with this code know their charset. For the originally released checkpoints add
--charset with the benchmark they were trained on, e.g. --charset IAM.

With --out, writes metrics.json and predictions.tsv (one row per line, worst first), and with --html also
report.html, a self-contained page showing each image next to its transcription and the prediction.
"""
import argparse
import base64
import csv
import html
import json
import mimetypes
import os

from htr_vt.data import BENCHMARKS, split_files
from htr_vt.inference import evaluate, load_checkpoint


def write_html(path, title, summary, rows):
    def image_uri(f):
        with open(f, 'rb') as fh:
            return f'data:{mimetypes.guess_type(f)[0] or "image/png"};base64,{base64.b64encode(fh.read()).decode()}'

    body = ''.join(
        f'<tr class="{"ok" if r["cer"] == 0 else "bad" if r["cer"] > 0.3 else "warn"}">'
        f'<td><img src="{image_uri(r["file"])}"><div class="name">{html.escape(os.path.basename(r["file"]))}</div></td>'
        f'<td class="t">{html.escape(r["ref"])}</td><td class="t">{html.escape(r["pred"])}</td>'
        f'<td>{100 * r["cer"]:.1f}</td></tr>' for r in rows)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>
body{{font:14px system-ui,sans-serif;margin:24px;color:#222}} table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:middle}}
th{{background:#1e2761;color:#fff;position:sticky;top:0}} img{{max-width:460px;max-height:64px}}
.t{{font-family:ui-monospace,monospace;white-space:pre-wrap}} .name{{color:#888;font-size:11px}}
.ok td{{background:#eafaf0}} .warn td{{background:#fff9e6}} .bad td{{background:#fdeaea}}
</style></head><body><h2>{html.escape(title)}</h2>
<p>{summary["lines"]} lines: <b>CER {100 * summary["cer"]:.2f}%</b>, <b>WER {100 * summary["wer"]:.2f}%</b>,
{100 * summary["exact_match"]:.1f}% of lines exactly right. Worst lines first; green = exact, red = line CER &gt; 30%.</p>
<table><tr><th>Image</th><th>Ground truth</th><th>Prediction</th><th>CER %</th></tr>{body}</table></body></html>''')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data', required=True, help=f'benchmark name {list(BENCHMARKS)}, dataset root, or image folder')
    p.add_argument('--split', default='test', help='which <split>.ln of a dataset root to use')
    p.add_argument('--charset', help='benchmark name or charset.json, for checkpoints that do not store one')
    p.add_argument('--out', help='directory for metrics.json and predictions.tsv')
    p.add_argument('--html', action='store_true', help='also write <out>/report.html')
    p.add_argument('--batch-size', type=int, default=8, help='8 matches all reported results')
    p.add_argument('--num-workers', type=int, default=4)
    args = p.parse_args()
    if args.html and not args.out:
        p.error('--html needs --out')

    model, codec, img_size = load_checkpoint(args.checkpoint, args.charset)
    summary, rows = evaluate(model, codec, split_files(args.data, args.split), img_size,
                             args.batch_size, args.num_workers)
    summary.update(checkpoint=args.checkpoint, data=args.data, split=args.split)

    print(f'{summary["lines"]} lines  CER {100 * summary["cer"]:.2f}%  WER {100 * summary["wer"]:.2f}%  '
          f'exact lines {100 * summary["exact_match"]:.1f}%')
    if summary['oov'] > 0:
        print(f'note: {100 * summary["oov"]:.2f}% of reference characters are not in the model charset '
              f'and are always counted as errors')

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        rows.sort(key=lambda r: -r['cer'])
        with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        with open(os.path.join(args.out, 'predictions.tsv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f, delimiter='\t')
            w.writerow(['file', 'cer', 'reference', 'prediction'])
            w.writerows([r['file'], f'{r["cer"]:.4f}', r['ref'], r['pred']] for r in rows)
        if args.html:
            write_html(os.path.join(args.out, 'report.html'), f'{args.checkpoint} on {args.data} ({args.split})',
                       summary, rows)
        print(f'wrote {args.out}/')


if __name__ == '__main__':
    main()
