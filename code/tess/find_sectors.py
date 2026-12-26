"""For every target, ask TESScut which sector/camera/CCD images contain it (moving-target mode, JPL
ephemeris on the MAST side). Results are cached one JSON line per object, so the run can be resumed."""
import csv, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from astroquery.mast import Tesscut
Tesscut.TIMEOUT = 120

sample, out = sys.argv[1], sys.argv[2]
done = set()
if os.path.exists(out):
    done = {json.loads(l)["number"] for l in open(out)}
todo = [int(r["number"]) for r in csv.DictReader(open(sample)) if int(r["number"]) not in done]
print(len(todo), "to query", flush=True)


def one(n):
    for attempt in range(4):
        try:
            t = Tesscut.get_sectors(objectname=str(n), moving_target=True)
            return dict(number=n, sectors=[[int(r["sector"]), int(r["camera"]), int(r["ccd"])] for r in t])
        except Exception as e:  # MAST timeouts are common; back off and retry
            err = repr(e)[:200]
            time.sleep(10 * (attempt + 1))
    return dict(number=n, sectors=None, error=err)


with ThreadPoolExecutor(6) as ex, open(out, "a") as f:
    futs = [ex.submit(one, n) for n in todo]
    for i, fut in enumerate(as_completed(futs)):
        res = fut.result()
        f.write(json.dumps(res) + "\n")
        f.flush()
        if i % 50 == 0:
            print(i, time.strftime("%H:%M:%S"), flush=True)
print("done", flush=True)
