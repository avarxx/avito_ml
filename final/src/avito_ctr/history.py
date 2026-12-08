"""Full device history index, with strict minute exclusion and no truncation."""
import numpy as np
import pandas as pd

def make_index(user, minute, row_id):
    group, _ = pd.factorize(user, sort=False)
    order = np.lexsort((row_id, minute, group)).astype('int32')
    g, t = (group[order], minute[order])
    first = np.r_[True, g[1:] != g[:-1]]
    start_sorted = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    stride = int(minute.max() - minute.min() + 1)
    composite = g.astype('int64') * stride + t - minute.min()
    assert np.all(composite[1:] >= composite[:-1])
    stop_sorted = np.searchsorted(composite, composite, side='left')
    start = np.empty(len(order), dtype='int32')
    start[order] = start_sorted
    stop = np.empty(len(order), dtype='int32')
    stop[order] = stop_sorted
    assert (stop >= start).all()
    nonempty = stop > start
    last_event = order[stop[nonempty] - 1]
    first_event = order[start[nonempty]]
    assert np.all(group[last_event] == group[nonempty])
    assert np.all(group[first_event] == group[nonempty])
    assert np.all(minute[last_event] < minute[nonempty])
    return (order, start, stop)

def self_test():
    users = np.array(['a', 'a', 'a', 'a', 'a', 'b'])
    times = np.array([5, 10, 10, 11, 3, 0])
    ids = np.array(['r0', 'r1', 'r2', 'r3', 'r4', 'r5'])

    def histories(selection):
        u, t, r = (users[selection], times[selection], ids[selection])
        order, start, stop = make_index(u, t, r)
        return {key: tuple(r[order[start[i]:stop[i]]]) for i, key in enumerate(r)}
    full = histories(np.arange(6))
    assert full['r1'] == ('r4', 'r0') and full['r2'] == full['r1']
    assert full['r3'] == ('r4', 'r0', 'r1', 'r2') and full['r5'] == ()
    shuffled = histories(np.array([5, 2, 4, 3, 1, 0]))
    assert shuffled == full
    prefix = histories(np.array([0, 1, 2, 4, 5]))
    assert all((value == full[key] for key, value in prefix.items()))
    assert all((key not in value for key, value in full.items()))

def expand(start, stop):
    lengths = stop - start
    owner = np.repeat(np.arange(len(start)), lengths)
    within = np.arange(int(lengths.sum())) - np.repeat(np.r_[0, np.cumsum(lengths)[:-1]], lengths)
    return (start[owner] + within, owner)
