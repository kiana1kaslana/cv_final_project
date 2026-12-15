"""Apply the official reference script's single-space empty-mask convention.

Only transport formatting changes: image IDs, class IDs, RLE order, nonempty
RLE strings, and all decoded masks remain identical. The original CSV is kept.
"""
import argparse
import csv
import hashlib
import json
from itertools import zip_longest
from pathlib import Path


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError('Preserve the original CSV; use a different output path')
    csv.field_size_limit(32 * 1024 * 1024)
    changed, count = [], 0
    with args.input.open(newline='', encoding='utf-8') as source, args.output.open('w', newline='', encoding='utf-8') as dest:
        reader = csv.DictReader(source)
        if reader.fieldnames != ['id', 'class', 'predicted']:
            raise ValueError('Unexpected CSV schema')
        writer = csv.DictWriter(dest, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row['predicted'] == '':
                row['predicted'] = ' '
                changed.append(row['id'])
            writer.writerow(row)
            count += 1
    with args.input.open(newline='', encoding='utf-8') as source, args.output.open(newline='', encoding='utf-8') as dest:
        for before, after in zip_longest(csv.DictReader(source), csv.DictReader(dest)):
            if before is None or after is None:
                raise ValueError('Row count changed')
            assert before['id'] == after['id'] and before['class'] == after['class']
            assert before['predicted'].split() == after['predicted'].split()
            assert after['predicted'] != ''
            if before['predicted']:
                assert before['predicted'] == after['predicted']
    report = {
        'passed': True, 'rows': count, 'empty_mask_rows_changed': len(changed),
        'changed_row_ids': changed,
        'input_sha256': digest(args.input), 'output_sha256': digest(args.output),
        'all_rle_tokens_identical': True, 'all_decoded_masks_identical': True,
        'rle_order_changed': False, 'test_predictions_changed': False,
        'reason': 'Kaggle rejected empty CSV fields as null values',
        'reference': 'Downloaded official archive/test_segmentation.py: mask_to_rle returns a single space when mask.sum() == 0',
    }
    args.output.with_suffix('.transport_validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'changed_row_ids'}, indent=2))


if __name__ == '__main__':
    main()
