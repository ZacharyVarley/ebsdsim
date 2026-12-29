"""Build every compute pipeline of the engine's shader modules on this GPU and report the ones
its compiler rejects, with the message. Each kernel builds in a process of its own: after one
internal compiler error, some drivers (Metal on GitHub's M1 runners) fail every later build in
the same process. Also counts the storage buffers each kernel binds: WebGPU guarantees 8 per
shader stage, and the engine holds its kernels to 6 (macOS runners have been held to fewer).
And every number stored in half precision must be rounded by the shader itself: pack2x16float
rounds on some systems and cuts off on others (Direct3D). Exit status 1 if any kernel fails a check.

    python tests/check_shaders.py        (installed wheel, or a checkout after `zig build`)
"""
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# the installed package when it has this engine (CI tests the wheel), else the checkout's
try:
    from ebsdsim.engine import shader_modules
except ImportError:
    for name in [m for m in sys.modules if m == "ebsdsim" or m.startswith("ebsdsim.")]:
        del sys.modules[name]
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
    from ebsdsim.engine import shader_modules


# storage buffers a kernel may bind (WebGPU guarantees 8 per stage; macOS runners have been held
# to fewer)
MAX_STORAGE = 6


def entries(code, name=""):
    """A module's entry points; of a module named "text/entry" only that one is ever built."""
    if "/" in name:
        return [name.split("/")[1]]
    return re.findall(r"@compute\s+@workgroup_size\([^)]*\)\s*fn\s+(\w+)", code)


def storage_buffers(code, name=""):
    """{entry point: the storage buffers it uses, itself or through the functions it calls}."""
    # (a name in a comment is neither a call nor a use)
    code = re.sub(r"//[^\n]*", "", code)
    storage = set(re.findall(r"var<storage[^>]*>\s*(\w+)\s*:", code))
    bodies = {}
    for m in re.finditer(r"\bfn\s+(\w+)\s*\(", code):
        i = code.index("{", m.end())
        depth, j = 1, i + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(code[j], 0)
            j += 1
        bodies[m.group(1)] = set(re.findall(r"\b\w+\b", code[i:j]))

    def used(fn, seen):
        seen.add(fn)
        out = bodies[fn] & storage
        for callee in bodies[fn] & bodies.keys():
            if callee not in seen:
                out |= used(callee, seen)
        return out

    return {e: used(e, set()) for e in entries(code, name)}


def one(module, entry):
    """Build one kernel in this process; print its compiler message if it fails."""
    from ebsdsim.engine import Engine

    s = Engine()
    msg = s.compile_wgsl(shader_modules()[module], entry)
    if msg is not None:
        lines = [ln.strip() for ln in msg.strip().splitlines() if ln.strip()]
        print(" | ".join(lines[:6]) if lines else msg)
        sys.exit(1)


def main():
    from ebsdsim.engine import Engine

    s = Engine()
    print("adapter:", s.adapter, flush=True)
    s.close()
    modules = shader_modules()
    jobs = [(name, entry) for name, code in modules.items() for entry in entries(code, name)]

    def run(job):
        r = subprocess.run([sys.executable, __file__, "--one", *job], capture_output=True, text=True, timeout=300)
        return job, r.returncode, (r.stdout.strip().splitlines() or [r.stderr.strip()[-600:]])[-1]

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(run, jobs))
    bad = 0
    for (name, entry), rc, msg in results:
        if rc != 0:
            bad += 1
            print(f"FAIL {name}/{entry}: {msg}")
    most = 0
    for name, code in modules.items():
        for entry, bufs in storage_buffers(code, name).items():
            most = max(most, len(bufs))
            if len(bufs) > MAX_STORAGE:
                bad += 1
                print(f"FAIL {name}/{entry}: binds {len(bufs)} storage buffers (at most {MAX_STORAGE}): {', '.join(sorted(bufs))}")
    for name, code in modules.items():
        lines = [ln.strip() for ln in code.splitlines() if re.search(r"\bpack2x16float\(", ln)]
        cut = [ln for ln in lines if "0xffffe000u" not in ln and not ln.startswith("//")]
        if cut:
            bad += 1
            print(f"FAIL {name}: pack2x16float of numbers that are not rounded: {cut[0][:160]}")
    for name in modules:
        n = sum(1 for (m, _), rc, _ in results if m == name)
        print(f"{name}: {n} kernels checked")
    print(f"most storage buffers in one kernel: {most}")
    print("shaders OK" if bad == 0 else f"{bad} kernels failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--one":
        one(sys.argv[2], sys.argv[3])
    else:
        main()
