"""Download TESScut moving-target cutouts for (number, sector) pairs, extract lightcurves, delete the FITS.

Usage: fetch_run.py jobs.csv outdir [threads]
jobs.csv has columns number, sector. One lightcurve file per cutout: outdir/<number>_s<sector>_c<cam>_<ccd>.npz.
Already-processed pairs are skipped, so the run can be resumed.
"""
import csv, glob, os, shutil, sys, tempfile, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from astroquery.mast import Tesscut

sys.path.insert(0, os.path.dirname(__file__))
import phot  # noqa: E402

Tesscut.TIMEOUT = 600
jobs_path, outdir = sys.argv[1], sys.argv[2]
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4
os.makedirs(outdir, exist_ok=True)
log = open(os.path.join(outdir, "fetch.log"), "a")
jobs = [(int(r["number"]), int(r["sector"])) for r in csv.DictReader(open(jobs_path))]
done = {tuple(l.split()[:2]) for l in open(os.path.join(outdir, "done.txt"))} if os.path.exists(os.path.join(outdir, "done.txt")) else set()
jobs = [j for j in jobs if (str(j[0]), str(j[1])) not in done]
print(len(jobs), "jobs", flush=True)


def one(n, s):
    tmp = tempfile.mkdtemp(dir=outdir)
    try:
        for attempt in range(3):
            try:
                man = Tesscut.download_cutouts(objectname=str(n), moving_target=True, sector=s, size=11, path=tmp)
                break
            except Exception as e:
                err = repr(e)[:300]
                time.sleep(60 * (attempt + 1))
        else:
            return n, s, "download_failed " + err
        status = []
        for p in glob.glob(os.path.join(tmp, "*.fits")):
            try:
                with __import__("astropy.io.fits").io.fits.open(p) as f:
                    ffi = f[1].data["FFI_FILE"][0]
                cam_ccd = ffi.split("-s")[1].split("-")[1:3] if "-s" in ffi else ["x", "x"]
                lc = phot.lightcurve(p)
                np.savez_compressed(os.path.join(outdir, f"{n}_s{s}_c{cam_ccd[0]}_{cam_ccd[1]}.npz"), **lc)
                status.append(f"ok{len(lc['t'])}")
            except Exception:
                status.append("phot_failed " + traceback.format_exc().splitlines()[-1][:200])
        return n, s, ";".join(status) if status else "no_file"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


with ThreadPoolExecutor(threads) as ex, open(os.path.join(outdir, "done.txt"), "a") as dn:
    futs = [ex.submit(one, n, s) for n, s in jobs]
    for i, fut in enumerate(as_completed(futs)):
        n, s, st = fut.result()
        if not st.startswith("download_failed"):
            dn.write(f"{n} {s} {st}\n"); dn.flush()
        log.write(f"{time.strftime('%H:%M:%S')} {n} {s} {st}\n"); log.flush()
print("done", flush=True)
