# Run a command and report wall time, CPU time and peak RSS (ru_maxrss of the child). Linux/macOS.
import resource, subprocess, sys, time
t=time.time(); r=subprocess.run(sys.argv[1:]); dt=time.time()-t
ru=resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"[measure] wall {dt:.2f}s  user {ru.ru_utime:.2f}s  sys {ru.ru_stime:.2f}s  maxRSS {ru.ru_maxrss/1024:.0f} MB  exit {r.returncode}", file=sys.stderr)
