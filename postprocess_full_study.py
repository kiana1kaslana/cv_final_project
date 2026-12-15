"""Derive real full-study tables, select by validation, then diagnose errors."""
import argparse
import subprocess
import sys
from pathlib import Path
from summarize_experiments import collect, VARIANTS
from segmentation.utils import write_json, file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',default='/data/ground_cover/syntheworld')
    args=parser.parse_args()
    rows=collect(Path('runs'),'full')
    best=max(rows,key=lambda r:r['macro_dice'])
    checkpoint=Path('runs')/f"full_{best['variant']}"/'best.pt'
    write_json('analysis/selected_model.json',{'variant':best['variant'],'metrics':best,
               'checkpoint':str(checkpoint),'checkpoint_sha256':file_hash(checkpoint),
               'selection_rule':'highest full-validation macro Dice','test_data_used_for_selection':False})
    commands=[['summarize_experiments.py','--prefix','full'],
              ['make_analysis_figures.py','--prefix','full','--audit',str(Path(args.data_root)/'audit.json')]]
    for variant in VARIANTS:
        run=Path('runs')/f'full_{variant}'
        commands.append(['analyze_validation.py','--checkpoint',str(run/'best.pt'),
                         '--data-root',args.data_root,'--output',str(run/'diagnostics')])
    commands.extend([['bootstrap_comparison.py'],['make_qualitative_figure.py','--data-root',args.data_root]])
    try:
        for command in commands: subprocess.run([sys.executable,*command],check=True)
        write_json('analysis/postprocess_status.json',{'complete':True,'selected_variant':best['variant']})
    except Exception as error:
        write_json('analysis/postprocess_status.json',{'complete':False,'error':str(error)})
        raise


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        # Include failures during initial record validation, before the subprocess loop.
        write_json('analysis/postprocess_status.json',{'complete':False,'error':str(error)})
        raise
