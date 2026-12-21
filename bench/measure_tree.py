# Like measure.py, but for a whole process tree (Chromium is ~6 processes): samples every 50 ms and reports the
# peak of the summed PSS (shared pages split fairly between processes) and of the summed RSS (double counts).
import os, subprocess, sys, time
def kids():
    m = {}
    for p in os.listdir('/proc'):
        if p.isdigit():
            try: m.setdefault(int(open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split()[1]), []).append(int(p))
            except Exception: pass
    return m
def tree(root):
    m, out, st = kids(), [], [root]
    while st:
        p = st.pop(); out.append(p); st += m.get(p, [])
    return out
def mem(pid):
    pss = rss = 0
    try:
        for l in open(f'/proc/{pid}/smaps_rollup'):
            if l.startswith('Pss:'): pss = int(l.split()[1])
            elif l.startswith('Rss:'): rss = int(l.split()[1])
    except Exception: pass
    return pss, rss
t = time.time(); pr = subprocess.Popen(sys.argv[1:]); peak_pss = peak_rss = peak_n = 0
while pr.poll() is None:
    ps = tree(pr.pid); s = [mem(p) for p in ps]
    peak_pss = max(peak_pss, sum(a for a, _ in s)); peak_rss = max(peak_rss, sum(b for _, b in s)); peak_n = max(peak_n, len(ps))
    time.sleep(0.05)
dt = time.time() - t; ru = os.wait4 if False else None
import resource; r = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"[measure-tree] wall {dt:.2f}s  cpu {r.ru_utime + r.ru_stime:.2f}s  peak PSS {peak_pss/1024:.0f} MB  peak sum-RSS {peak_rss/1024:.0f} MB  procs {peak_n}  exit {pr.returncode}", file=sys.stderr)
