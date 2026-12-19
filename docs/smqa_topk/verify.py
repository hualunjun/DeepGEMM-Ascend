"""Recompute the published summary from adjacent CSV files, without an NPU."""
import csv
from pathlib import Path
from statistics import geometric_mean, mean


def load(name, count):
    with Path(__file__).with_name(name + '.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == count
    return rows


def total(rows, key):
    return sum(float(r[key]) for r in rows)


def main():
    ops = load('operator', 96)
    assert len({(r['batch'], r['seq'], r['kv_k']) for r in ops}) == len(ops)
    for r in ops:
        assert int(r['batch']) * int(r['seq']) == int(r['q'])
        assert r['local_pass'] == r['chain_pass'] == '1'
        assert all(int(r[key]) == 0 for key in ('local_chain_fail', 'local_bad', 'local_unstable', 'local_below'))
        assert 486 < int(r['local_chain_min']) <= 512
    for q in [48, 96, 128, 256, 512, None]:
        group = [r for r in ops if q is None or int(r['q']) == q]
        a, b = (geometric_mean(float(r[key]) for r in group) for key in ('chain_us', 'local_us'))
        wins = sum(float(r['local_us']) < float(r['chain_us']) for r in group)
        print(q or 'all', len(group), f'{a:.3f} -> {b:.3f} us, {100*(1-b/a):.2f}% saved',
              wins, 'wins, minimum', min(int(r['local_chain_min']) for r in group),
              'mean overlap %.4f%%' % (100*total(group, 'local_chain_sum')/(2*512*total(group, 'q'))))
    steps = load('profile', 64)
    shapes = load('shapes', 11)
    assert [int(r['pass_id']) for r in steps] == list(range(9, 73))
    assert total(shapes, 'steps') == 64 and total(shapes, 'calls') == 256
    assert all(float(r['B_with_aux_us']) < float(r['A_with_aux_us']) for r in steps)
    for field in ('target_us', 'with_aux_us'):
        a, b = (total(steps, x + '_' + field) for x in 'AB')
        print(field, f'{a/256:.2f} -> {b/256:.2f} us/call, {a/1000:.3f} -> {b/1000:.3f} ms, {100*(1-b/a):.2f}% saved')
    overlap = load('overlap', 64)
    assert all(total(overlap, k) == 0 for k in ('duplicate_a', 'duplicate_b', 'at_or_below_95'))
    print('sample rows', total(overlap, 'rows'), 'minimum', min(float(r['min_overlap']) for r in overlap),
          'mean', total(overlap, 'intersection')/total(overlap, 'ref'))
    formal = load('formal', 4)[1:]
    print('formal reruns (mean of pair deltas)', mean(float(r['tps_change_pct']) for r in formal), '%',
          mean(float(r['p99_change_ms']) for r in formal), 'ms')
    print('paired', mean(float(r['tps_gain_pct']) for r in load('paired', 4)), '%')


if __name__ == '__main__':
    main()
