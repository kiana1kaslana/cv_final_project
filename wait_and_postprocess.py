"""Wait for this study's completion and derive validation-only analysis artifacts."""
import json
import subprocess
import sys
import time
from pathlib import Path

if __name__=='__main__':
    while True:
        try:
            state=json.loads(Path('runs/full_study_status.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(30);continue
        if state.get('stage')=='failed':
            raise RuntimeError('Training supervisor failed: '+state.get('error','unknown'))
        if state.get('complete') is True:
            subprocess.run([sys.executable,'postprocess_full_study.py',*sys.argv[1:]],check=True)
            break
        time.sleep(60)
