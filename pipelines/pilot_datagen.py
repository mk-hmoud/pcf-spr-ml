import sys, os, json, time
sys.path.insert(0, '/home/mk-hmoud/simulation-server/src')
sys.path.insert(0, '/home/mk-hmoud/optics-sensor-research')
import numpy as np
from scipy.stats import qmc
from simserver import db, queue as q
from simserver.worker import Worker
from simserver.backend.mph_backend import MphBackend
from simserver.dataset import batch_dataset_csv

OUT = '/home/mk-hmoud/pilot_dataset'
os.makedirs(OUT, exist_ok=True)
LOG = open(OUT + '/progress.log', 'a', buffering=1)
def log(m): LOG.write('[%s] %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), m)); LOG.flush()

try:
    conn = db.connect(OUT + '/jobs.db'); db.init_db(conn)
    manifest = json.load(open('/home/mk-hmoud/optics-sensor-research/models/tier1_hex_solidcore.manifest.json'))
    q.register_model(conn, 'tier1', '/home/mk-hmoud/tier1_hex_solidcore.mph', manifest)

    # Sobol over geometry axes (dr capped at 0.75 so holes stay inside r_clad=1.4*p)
    N_GEOM = 12
    lo = np.array([1.8, 0.40, 30.0]); hi = np.array([2.6, 0.75, 60.0])   # p[um], dr, tau[nm]
    pts = qmc.scale(qmc.Sobol(d=3, scramble=True, seed=42).random(N_GEOM), lo, hi)
    na_grid = ['1.33', '1.36', '1.39']
    lam = ['%g[um]' % x for x in np.round(np.arange(1.20, 1.81, 0.04), 3)]
    log('config: %d geometries x %d na x %d lambda = %d jobs, %d solves'
        % (N_GEOM, len(na_grid), len(lam), N_GEOM*len(na_grid), N_GEOM*len(na_grid)*len(lam)))

    BATCH = 'pilot'
    if not q.list_batch_jobs(conn, BATCH):
        for gi, (p, dr, tau) in enumerate(pts):
            p, dr, tau = round(float(p), 4), round(float(dr), 4), round(float(tau), 1)
            gg = 'g%02d_p%.3f_dr%.3f_tau%.1f' % (gi, p, dr, tau)
            for na in na_grid:
                q.enqueue_job(conn, 'tier1',
                    {'l': lam, 'na': na, 'p': '%g[um]' % p, 'dr': '%g' % dr, 'tau': '%g[nm]' % tau},
                    batch_id=BATCH, outputs=manifest['outputs'], geometry_group=gg)
    njobs = len(q.list_batch_jobs(conn, BATCH))
    log('enqueued; %d jobs in batch' % njobs)

    worker = Worker(conn, MphBackend(cores=8), 'pilot-w1')
    t0 = time.time(); done = 0
    while True:
        try:
            if not worker.process_one(): break
        except Exception as e:
            log('worker exception (continuing): %s' % str(e)[:120]); continue
        done += 1
        log('job %d/%d done (%.0f min elapsed)' % (done, njobs, (time.time()-t0)/60))
        # write the growing dataset after each job so partial results survive
        try:
            csv = batch_dataset_csv(conn, BATCH)
            open(OUT + '/pilot_dataset.csv', 'w').write(csv)
        except Exception as e:
            log('csv write err: %s' % str(e)[:80])
    csv = batch_dataset_csv(conn, BATCH); open(OUT + '/pilot_dataset.csv', 'w').write(csv)
    log('FINISHED: %d jobs, %d dataset rows, %.0f min -> %s/pilot_dataset.csv'
        % (done, len(csv.splitlines())-1, (time.time()-t0)/60, OUT))
    log('DONE')
except Exception as e:
    import traceback; log('FATAL: ' + traceback.format_exc()[-400:])
    log('DONE')
