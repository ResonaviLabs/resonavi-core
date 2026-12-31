"""Synthetic FP16 accumulation regression. Standard library, no model assets.

python -B tests/verify_accumulation.py
Add --output results/accumulation-check.json to keep the aggregate report.
The CPU fixture creates two clips A and B. Two copies of B extend the dataset
to A,B,B,B so the second effective batch of two differs from the first.
Only the native training subprocess needs CUDA. Allow ~3 GiB temporary space.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LOSSES = ("d_loss", "mel", "kl", "fm", "adv", "g_loss")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def header(stream):
    blob = stream.read(4)
    if not blob:
        return None
    length, = struct.unpack("<I", blob)
    require(0 < length <= 512, "invalid tensor name length")
    key = stream.read(length)
    dims = struct.unpack("<4I", stream.read(16))
    require(key.startswith(b"g.") and 0 < math.prod(dims) <= 64000000,
            "invalid inference tensor")
    return key, dims


def weight_error(physical, accumulated):
    # Parse all compact inference tensors in lockstep. Compare FP32 values,
    # excluding headers, without a Python object per weight in memory.
    require(sys.byteorder == "little", "requires a little-endian host")
    count = changed = tensors = 0
    sse = peak = 0.0
    with physical.open("rb") as a, accumulated.open("rb") as b:
        while True:
            h = header(a)
            require(h == header(b), "compact tensor layouts differ")
            if h is None:
                break
            tensors += 1
            left = math.prod(h[1])
            count += left
            while left:
                n = min(left, 65536)
                u, v = a.read(4*n), b.read(4*n)
                require(len(u) == len(v) == 4*n, "truncated tensor payload")
                left -= n
                if u == v:
                    continue
                for x, y in zip(memoryview(u).cast("f"), memoryview(v).cast("f")):
                    if x != y:
                        d = abs(x-y)
                        sse += d*d
                        changed += 1
                        if d > peak:
                            peak = d
    require(count > 0 and math.isfinite(sse), "empty or invalid parameter comparison")
    return dict(tensors=tensors, elements=count, changed=changed,
                max_abs=peak, rmse=math.sqrt(sse/count))


def audit(tmp, opts):
    env = dict(os.environ, VC_LAB_MEASURE="0")
    root = tmp/"run-accum"
    fixture = subprocess.run([str(opts.fixture), root.name, "1234"], cwd=tmp,
                             env=env, capture_output=True, timeout=opts.timeout)
    require(fixture.returncode == 0, "synthetic fixture failed")
    work = root/"work"
    clips = work/"mbclips"
    require(sha256(clips/"0000.bin") != sha256(clips/"0001.bin"), "expected distinct clips")
    for i in (2, 3):
        shutil.copyfile(clips/"0001.bin", clips/f"{i:04}.bin")
    report = dict(precision="FP16", activation_checkpoint=True, pool_opt=True,
                  clips=["A", "B", "B", "B"], seed=1234, runs={}, differences={})

    def run(name, batch, accum, steps=1, graph=1, save=False, resume=False, reject=False):
        print(f"{name}: batch {batch}, accum {accum}, steps {steps}, graph {graph}",
              file=sys.stderr, flush=True)
        command = [str(opts.trainer), "--dataset", "mbclips", "--prefix", name,
                   "--batch", str(batch), "--accum", str(accum), "--steps", str(steps),
                   "--warmup", "1", "--graph", str(graph), "--compact", "1",
                   "--precision", "FP16", "--scale-mode", "auto", "--growth-interval", "2",
                   "--activation-checkpoint", "1", "--pool-opt", "1"]
        if save:
            command += ["--save-state", "work/part.state"]
        if resume:
            command += ["--resume", "work/part.state"]
        child = subprocess.run(command, cwd=root, env=env, capture_output=True,
                               text=True, errors="replace", timeout=opts.timeout)
        path = work/(name+".bin")
        metrics = root/"results"/(name+".json")
        if reject:
            require(child.returncode and "checkpoint accumulation" in child.stderr
                    and not path.exists() and not metrics.exists(),
                    "expected an accumulation mismatch rejection")
            report["rejected_mismatched_accum"] = True
            return
        if child.returncode:
            raise RuntimeError(name+" failed: "+(child.stderr or child.stdout)[-600:])
        d = json.loads(metrics.read_text(encoding="utf8"))
        expected = dict(batch=batch, accum=accum, steps=steps, graph=bool(graph),
                        precision="FP16", activation_checkpoint=True, pool_opt=True,
                        effective_batch=batch*accum, processed_clips=batch*accum*steps,
                        optimizer_steps_each=int(resume)+steps, resumed_from=int(resume),
                        clips=4, scale_mode="auto")
        require(all(d[k] == v for k, v in expected.items()), name+" metadata mismatch")
        require(len(d["losses"]) == steps and all(math.isfinite(row[k])
                for row in d["losses"] for k in LOSSES), name+" invalid losses")
        require(path.stat().st_size > 0, name+" empty inference weights")
        row = dict(expected, sha256=sha256(path), losses=d["losses"],
                   scale_after_step=d["scale_after_step"], retries=d["scale_retries"])
        report["runs"][name] = row
        return row

    # The same update schedule should replay exactly for these small fixtures.
    full = run("full", 1, 2, 2)
    eager = run("eager", 1, 2, 2, graph=0)
    first = run("part", 1, 2, save=True)
    second = run("resumed", 1, 2, resume=True)
    run("mismatch", 1, 4, resume=True, reject=True)
    report["hash_match"] = full["sha256"] == eager["sha256"] == second["sha256"]
    report["trace_match"] = all(full[k] == eager[k] == first[k]+second[k]
                                for k in ("losses", "scale_after_step"))
    # Physical and accumulated FP16 reductions can round differently.
    # Measure their deltas rather than requiring a bitwise match.
    for n in ((2, 3, 4) if opts.include_three else (2, 4)):
        p, a = "batch"+str(n), ("part" if n == 2 else "accum"+str(n))
        physical = run(p, n, 1)
        accumulated = first if n == 2 else run(a, 1, n)
        delta = {k: abs(physical["losses"][0][k]-accumulated["losses"][0][k]) for k in LOSSES}
        report["differences"][str(n)] = dict(loss_abs=delta,
            inference_weights=weight_error(work/(p+".bin"), work/(a+".bin")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=ROOT/"build"/"fixture.exe")
    parser.add_argument("--trainer", type=Path, default=ROOT/"build"/"train.exe")
    parser.add_argument("--output", type=Path, help="Optional aggregate report (default stdout)")
    parser.add_argument("--include-three", action="store_true", help="Also compare physical 3 vs 1 x 3")
    parser.add_argument("--timeout", type=int, default=180, help="Seconds per subprocess")
    opts = parser.parse_args()
    opts.fixture, opts.trainer = opts.fixture.resolve(), opts.trainer.resolve()
    if not opts.fixture.is_file() or not opts.trainer.is_file() or opts.timeout <= 0:
        parser.error("Expected fixture and trainer executables and a positive timeout")
    if opts.output and (opts.output.suffix.lower() != ".json"
                        or opts.output.resolve().is_relative_to(ROOT/"work")):
        parser.error("Choose a .json output outside the project work directory")
    with tempfile.TemporaryDirectory(prefix="rvt-accum-") as folder:
        report = audit(Path(folder).resolve(), opts)
    payload = json.dumps(report, indent=2, allow_nan=False)+"\n"
    if opts.output:
        opts.output.parent.mkdir(parents=True, exist_ok=True)
        opts.output.write_text(payload, encoding="utf8")
    else:
        print(payload, end="")
    require(report["hash_match"] and report["trace_match"],
            "graph/eager or resume replay mismatch; see report")
    print("PASS: same-schedule replay and mismatch rejection; physical deltas reported",
          file=sys.stderr)


if __name__ == "__main__":
    main()
