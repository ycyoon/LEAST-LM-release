"""Recompute the existing 40 contrasts from included paired deltas (requires NumPy).

No model execution. The single RNG stream and comparison order are preserved,
including bootstrap draws before the sole primary Monte Carlo sign-flip test.
"""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    settings = json.loads((HERE/'STATISTICS.json').read_text())
    observed = json.loads((HERE/'practical_contrasts.json').read_text())['comparisons']
    pairs = json.loads((HERE/'practical_pairs.json').read_text())['comparisons']
    keys = ['model','dataset','candidate','baseline']
    expected_order = [(m,d,c,b) for m in settings['models'] for d in settings['datasets']
                      for c in settings['candidates'] for b in settings['baselines']]
    assert [tuple(r[k] for k in keys) for r in pairs] == expected_order
    rng = np.random.default_rng(settings['inference_seed'])
    primary = None
    for record, saved in zip(pairs, observed):
        assert all(record[k] == saved[k] for k in keys)
        grouped = defaultdict(list)
        for r in record['pairs']:
            grouped[r['plan']].append(r)
        assert list(grouped) == sorted(grouped) and all(len(v)==4 for v in grouped.values())
        arrays = [np.asarray([np.mean([r[key] for r in batch]) for batch in grouped.values()])
                  for key in ['verified_delta','adversarial_delta_lower','adversarial_delta_upper']]
        d,lo,hi = arrays
        ix = rng.integers(0,len(d),size=(settings['bootstrap_replicates'],len(d)))
        draws,lodraws,hidraws = [v[ix].mean(axis=1) for v in arrays]
        actual = dict(delta_pp=float(d.mean()*100),
            paired_batch_percentile95_pp=(np.quantile(draws,[.025,.975])*100).tolist(),
            unresolved_adversarial_delta_bounds_pp=[float(lo.mean()*100),float(hi.mean()*100)],
            unresolved_adversarial_bootstrap95_envelope_pp=[float(np.quantile(lodraws,.025)*100),float(np.quantile(hidraws,.975)*100)])
        for k,v in actual.items():
            assert np.allclose(v,saved[k],rtol=0,atol=1e-12), (expected_order, k, v, saved[k])
        if record['primary']:
            signs = rng.integers(0,2,size=(settings['signflip_replicates'],len(d)),dtype=np.int8)*2-1
            perm = (signs*d).mean(axis=1)
            extreme = int(np.count_nonzero(perm >= d.mean()-1e-15))
            p = (extreme+1)/(len(perm)+1)
            assert p == saved['one_sided_batch_signflip_p']
            primary = dict(**actual, batch_clusters=len(d), extreme_draws=extreme,
                           signflip_p=p, passes_0p05=bool(d.mean()>0 and p<.05))
    assert len(pairs) == len(observed) == 40 and primary is not None
    print(json.dumps(dict(passed=True, numpy_version=np.__version__, contrasts=40,
                         primary=primary, scope='Recalculation of the original analysis from saved paired deltas; no new test or inference policy.'),indent=2))


if __name__ == '__main__':
    main()
