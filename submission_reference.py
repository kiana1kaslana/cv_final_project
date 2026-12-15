"""Kaggle CSV following the downloaded reference, with explicit C/F ordering.

The competition prose and reference script disagree. Use --order C for the
reference implementation. Empty classes are represented by one ASCII space.
Historical submission.py is retained unchanged for reproducing the first run.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from encode_prediction_archive import encode, decode
from segmentation.utils import write_json, file_hash


def make_submission(predictions, output, order):
    root, output = Path(predictions), Path(output)
    manifest = json.loads((root/'prediction_manifest.json').read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    seen, rows, empty = set(), 0, 0
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id','class','predicted'])
        writer.writeheader()
        for item in manifest['files']:
            stem = Path(item['input']).stem
            if stem in seen:
                raise ValueError('Duplicate image ID')
            seen.add(stem)
            path = (root/item['mask']).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError('Mask path escapes prediction directory')
            with Image.open(path) as image:
                mask = np.asarray(image)
            if mask.ndim != 2 or list(mask.shape) != item['shape'] or not np.isin(mask,range(4)).all():
                raise ValueError('Invalid class mask')
            for cls in range(4):
                binary = mask == cls
                encoded = encode(binary, order)
                if not np.array_equal(decode(encoded, mask.shape, order), binary):
                    raise ValueError('RLE reconstruction failed')
                empty += encoded == ' '
                writer.writerow({'id':f'{stem}_{cls}','class':cls,'predicted':encoded})
                rows += 1
    if not seen:
        raise ValueError('No prediction files')
    result = dict(images=len(seen), rows=rows, order=order, empty_class_rows=empty,
                  empty_class_encoding='one ASCII space', round_trip_verified=True,
                  csv_sha256=file_hash(output), submitted_to_kaggle=False)
    write_json(output.with_suffix('.validation.json'), result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--order', choices=['C','F'], required=True)
    a = p.parse_args()
    print(json.dumps(make_submission(a.predictions, a.output, a.order)))
