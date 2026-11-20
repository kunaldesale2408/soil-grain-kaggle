"""
Daily probe runner: submit the next N probes that Kaggle has not seen yet, wait for scoring, decode.

    python probing/submit_next.py          # submit up to 5 and decode
    python probing/submit_next.py --dry    # just show what would be submitted
"""
import argparse, json, os, subprocess, sys, time
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMP = 'soil-grain-size-from-photos'


def history():
    out = subprocess.run(['kaggle', 'competitions', 'submissions', '-c', COMP, '-v'],
                         capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if not l.startswith('Warning')]
    path = os.path.join(ROOT, 'probing', 'submission_history.csv')
    open(path, 'w').write('\n'.join(lines) + '\n')
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-n', type=int, default=5)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, 'probing', 'manifest.json')))
    done = set(history().fileName)
    todo = [m['file'] for m in man if m['file'] not in done][:a.n]
    print('next:', todo if todo else 'nothing left - all probes submitted')
    if a.dry or not todo:
        return
    for f in todo:
        r = subprocess.run(['kaggle', 'competitions', 'submit', '-c', COMP, '-f',
                            os.path.join(ROOT, 'probing', 'probes', f), '-m', f'label probe {f}'],
                           capture_output=True, text=True)
        msg = (r.stdout + r.stderr).strip().splitlines()
        print(f, '->', msg[-1] if msg else '')
        if 'error' in (r.stdout + r.stderr).lower() or r.returncode:
            print('stopping: submission failed (daily limit reached?)')
            break
        time.sleep(3)
    for _ in range(30):                      # wait until all are scored
        h = history().set_index('fileName')
        pend = [f for f in todo if f in h.index and pd.isna(h.loc[f, 'publicScore'])]
        if not pend:
            break
        time.sleep(10)
    subprocess.run([sys.executable, os.path.join(ROOT, 'probing', 'decode.py'), '--offline'])


if __name__ == '__main__':
    main()
