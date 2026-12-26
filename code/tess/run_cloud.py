"""Cloud moving-target photometry for a job list (number, sector, camera, ccd), resumable.

Usage: run_cloud.py jobs.csv outdir [processes]
Writes outdir/<number>_s<sector>_c<cam>_<ccd>.npz and appends a status line to outdir/done.txt.
"""
import csv, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def one(job):
    import cloudcut, phot
    n, s, c, d = job
    OUT = os.environ["TESS_OUT"]
    t0 = time.time()
    try:
        cut = cloudcut.moving_cutout(n, s, c, d)
        if cut is None:
            return job, "off_silicon", time.time() - t0
        lc = phot.lightcurve_arrays(cut)
        np.savez_compressed(os.path.join(OUT, f"{n}_s{s}_c{c}_{d}.npz"), **lc)
        return job, f"ok{len(lc['t'])} req{cut['nreq']}", time.time() - t0
    except Exception:
        return job, "fail " + traceback.format_exc().splitlines()[-1][:200], time.time() - t0


if __name__ == "__main__":
    jobs_path, OUT = sys.argv[1], sys.argv[2]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    os.makedirs(OUT, exist_ok=True)
    os.environ["TESS_OUT"] = OUT
    donef = os.path.join(OUT, "done.txt")
    done = {tuple(map(int, l.split()[:4])) for l in open(donef)} if os.path.exists(donef) else set()
    jobs = [(int(r["number"]), int(r["sector"]), int(r["camera"]), int(r["ccd"])) for r in csv.DictReader(open(jobs_path))]
    jobs = [j for j in jobs if j not in done]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(nproc) as ex, open(donef, "a") as dn:
        futs = [ex.submit(one, j) for j in jobs]
        for fut in as_completed(futs):
            job, st, dt = fut.result()
            if not st.startswith("fail"):
                dn.write(" ".join(map(str, job)) + f" {st}\n"); dn.flush()
            print(time.strftime("%H:%M:%S"), *job, st, f"{dt:.0f}s", flush=True)
    print("done", flush=True)
