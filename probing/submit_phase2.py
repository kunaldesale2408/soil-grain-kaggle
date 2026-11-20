"""
Phase-2 daily runner: submit the next N unscored probes from manifest_phase2.json, wait, decode (decode_lsq).

    python -I probing/submit_phase2.py -n 5
    python -I probing/submit_phase2.py --dry
"""
import argparse, json, os, subprocess, sys, time
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'probing'))
from submit_next import history, COMP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-n', type=int, default=5)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, 'probing', 'manifest_phase2.json')))
    done = set(history().fileName)
    todo = [m['file'] for m in man if m['file'] not in done][:a.n]
    print(f'{sum(m["file"] in done for m in man)}/{len(man)} phase-2 probes already submitted; next:', todo or 'none')
    if a.dry or not todo:
        return
    for f in todo:
        r = subprocess.run(['kaggle', 'competitions', 'submit', '-c', COMP, '-f',
                            os.path.join(ROOT, 'probing', 'probes', f), '-m', f'label probe {f}'],
                           capture_output=True, text=True)
        out = (r.stdout + r.stderr)
        print(f, '->', [l for l in out.splitlines() if l.strip() and not l.startswith('Warning')][-1:])
        if r.returncode or 'error' in out.lower() or 'exceeded' in out.lower():
            print('stopping: submission failed (daily limit reached?)')
            break
        time.sleep(3)
    for _ in range(40):
        h = history().set_index('fileName')
        if not [f for f in todo if f in h.index and pd.isna(h.loc[f, 'publicScore'])]:
            break
        time.sleep(10)
    subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'probing', 'decode_lsq.py')])


if __name__ == '__main__':
    main()
