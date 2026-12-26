"""
Read-only: how much memory Windows has left, and which programs use the most. Changes nothing.
    python mem_check.py
"""
import psutil

vm = psutil.virtual_memory()
sw = psutil.swap_memory()
print(f"RAM: {vm.used / 2**30:.1f} of {vm.total / 2**30:.1f} GB used, {vm.available / 2**30:.1f} GB free")
print(f"page file: {sw.used / 2**30:.1f} of {sw.total / 2**30:.1f} GB used")
procs = {}
for p in psutil.process_iter(["name", "memory_info"]):
    try:
        mi = p.info["memory_info"]
        name = p.info["name"] or "?"
        procs.setdefault(name, [0, 0, 0])
        procs[name][0] += mi.rss
        procs[name][1] += getattr(mi, "private", mi.vms)
        procs[name][2] += 1
    except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError):
        pass
print("\nbiggest programs (RAM / reserved):")
for name, (rss, priv, n) in sorted(procs.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"  {name:<28} {rss / 2**30:5.1f} GB / {priv / 2**30:5.1f} GB   x{n}")
for p in psutil.process_iter(["name", "cmdline", "memory_info"]):
    try:
        if (p.info["name"] or "").lower().startswith("python"):
            cmd = " ".join(p.info["cmdline"] or [])[-90:]
            print(f"\npython {p.pid}: {p.info['memory_info'].rss / 2**30:.1f} GB  {cmd}")
    except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError):
        pass
