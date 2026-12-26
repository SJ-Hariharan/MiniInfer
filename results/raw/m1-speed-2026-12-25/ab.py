"""ab.py MODEL PROMPT GEN PAIRS BIN...: short runs of each program in turn, in changing order.

A disturbed Mac slows neighbours alike, so the answer is the median over rounds of each program's speed relative to the
first program in the same round. Also prints the best run of each, which is what an idle machine would give.
"""
import re, statistics as st, subprocess, sys, time, os
model, prompt, gen, pairs, bins = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]
if not model.endswith('.gguf'): model = {'s': 'smollm2-360m-instruct-q8_0', '1b': 'Llama-3.2-1B-Instruct-Q8_0', '3b': 'Llama-3.2-3B-Instruct-Q4_K_M'}[model]
model = model if model.endswith('.gguf') else f'MODELS/{model}.gguf'
here = os.path.dirname(os.path.abspath(__file__))
runs = {b: [] for b in bins}
REPS = os.environ.get('REPS', '2')
RAW = os.environ.get('RAW')  # a file that gets one line per run
waited = 0
def busy():
    """Cores that other programs use, over the last second."""
    o = subprocess.run(['top', '-l', '2', '-s', '1', '-n', '25', '-o', 'cpu', '-stats', 'command,cpu'], capture_output=True, text=True).stdout
    rows = o.split('COMMAND')[-1].splitlines()[1:]
    return sum(float(r.split()[-1]) for r in rows if r.strip() and not r.startswith(('top', 'kernel_task'))) / 100
def quiet():
    global waited
    t = time.time()
    while busy() > 0.45 and time.time() - t < 90: time.sleep(4)
    waited += time.time() - t
def one(b):
    name, _, threads = b.partition('@')
    env = dict(os.environ, CANDLE_NUM_THREADS=threads or '4')
    if name.startswith('llama'):
        fa = '0' if name.endswith('fa0') else '1'
        import json
        def bench(*a):
            o = subprocess.run([f'{here}/llm/build/bin/llama-bench', '-m', model, '-t', threads or '4', '-ngl', '0', '-ctk', 'f16', '-ctv', 'f16', '-fa', fa, '-r', REPS, '-o', 'jsonl', *a], capture_output=True, text=True).stdout
            return max(json.loads(o.splitlines()[-1])['samples_ts'])
        return bench('-p', prompt, '-n', '0'), bench('-p', '0', '-n', gen, '-d', prompt) if int(gen) else 0
    o = subprocess.run([f'{here}/{name}', model, prompt, gen, REPS], env=env, capture_output=True, text=True).stdout
    m = re.search(r'prompt [\d.]+ \([\d.]+-([\d.]+)\) decode \S+ \(\S+-([\d.NaN]+)\)', o)
    return float(m[1]), float(m[2])
for i in range(pairs):
    quiet()
    for b in (bins if i % 2 == 0 else bins[::-1]):
        load = busy()
        runs[b].append(one(b))
        if RAW:
            import json
            print(json.dumps({'round': i, 'program': b, 'model': os.path.basename(model), 'prompt_tokens': int(prompt), 'prompt_tok_s': runs[b][-1][0], 'decode_tok_s': runs[b][-1][1],
                              'other_programs_cores': [round(load, 2), round(busy(), 2)]}), file=open(RAW, 'a'))
        time.sleep(float(os.environ.get('PAUSE', '1.5')))
for b in bins:
    out = f'{b:16}'
    for k, what in ((0, 'prompt'), (1, 'decode')):
        if k and gen == '0': continue
        rel = [x[k] / y[k] for x, y in zip(runs[b], runs[bins[0]])]
        out += f'  {what} best {max(x[k] for x in runs[b]):6.1f}, vs first {st.median(rel):.3f} ({min(rel):.3f}-{max(rel):.3f})'
    print(out, f'n={pairs}')
print(f'waited {waited:.0f} s for a quiet machine')
