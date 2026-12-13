import sys
import time
import numpy as np
CASES = [{'id': '01', 'name': '基线多路径', 'dtype': 'float32', 'seed': 0, 'params': {'l_1': 1, 'l_2': 1, 'B': 2, 'N': 32, 'Lo': 2, 'P': 4, 'path': [[
    0,
    0,
    0,
    0
], [
    1,
    0,
    0,
    1
], [
    2,
    0,
    0,
    4
], [
    2,
    0,
    0,
    4
]], 'w_mode': 'random'}}, {'id': '02', 'name': '标量路径', 'dtype': 'float32', 'seed': 1, 'params': {'l_1': 0, 'l_2': 0, 'B': 1, 'N': 1, 'Lo': 0, 'P': 1, 'path': [[
    0,
    0,
    0,
    0
]], 'w_mode': 'scalar', 'a_value': 3.0, 'b_value': 4.0, 'w_value': 2.0}}, {'id': '03', 'name': '单侧为零', 'dtype': 'float32', 'seed': 2, 'params': {'l_1': 1, 'l_2': 0, 'B': 1, 'N': 1, 'Lo': 1, 'P': 1, 'path': [[
    1,
    0,
    0,
    0
]], 'w_mode': 'diag', 'a_values': [
    1.0,
    2.0,
    3.0
], 'b_value': 0.5, 'w_diag': [
    1.0,
    2.0,
    3.0
]}}, {'id': '04', 'name': '空路径', 'dtype': 'float32', 'seed': 3, 'params': {
    'l_1': 1,
    'l_2': 0,
    'B': 2,
    'N': 2,
    'Lo': 1,
    'P': 0,
    'path': [],
    'w_mode': 'random'
}}, {'id': '05', 'name': '同l_out合并', 'dtype': 'float32', 'seed': 4, 'params': {'l_1': 1, 'l_2': 0, 'B': 1, 'N': 1, 'Lo': 1, 'P': 2, 'path': [[
    1,
    0,
    0,
    0
], [
    1,
    0,
    0,
    0
]], 'w_mode': 'diag', 'a_values': [
    1.0,
    2.0,
    3.0
], 'b_value': 0.5, 'w_diag': [1.0, 2.0, 3.0]}}, {'id': '06', 'name': '退化一致性', 'dtype': 'float32', 'seed': 5, 'params': {'l_1': 0, 'l_2': 1, 'B': 8, 'N': 1, 'Lo': 1, 'P': 1, 'path': [[1, 0, 0, 0]], 'w_mode': 'random'}}, {'id': '07', 'name': '累加顺序', 'dtype': 'float32', 'seed': 6, 'params': {'l_1': 1, 'l_2': 1, 'B': 4, 'N': 8, 'Lo': 2, 'P': 2, 'path': [[2, 0, 0, 3], [1, 0, 0, 0]], 'w_mode': 'random'}}, {'id': '08', 'name': '零输入', 'dtype': 'float32', 'seed': 7, 'params': {'l_1': 1, 'l_2': 1, 'B': 4, 'N': 4, 'Lo': 2, 'P': 2, 'path': [[0, 0, 0, 0], [2, 0, 0, 1]], 'w_mode': 'zero_b'}}, {'id': '09', 'name': '权重幅值', 'dtype': 'float32', 'seed': 8, 'params': {'l_1': 1, 'l_2': 1, 'B': 4, 'N': 4, 'Lo': 1, 'P': 1, 'path': [[1, 0, 0, 0]], 'w_mode': 'norm10'}}, {'id': '10', 'name': 'l_out不连续', 'dtype': 'float32', 'seed': 9, 'params': {'l_1': 1, 'l_2': 1, 'B': 1, 'N': 1, 'Lo': 2, 'P': 2, 'path': [[0, 0, 0, 0], [2, 0, 0, 1]], 'w_mode': 'entries', 'a_values': [0.0, 1.0, 0.0], 'b_values': [0.0, 0.0, 1.0], 'w_entries': [[0, 0, 0, 0, 2.0], [1, 2, 1, 2, 1.0]]}}, {'id': '11', 'name': '单路径幅值', 'dtype': 'float32', 'seed': 10, 'params': {'l_1': 1, 'l_2': 1, 'B': 1, 'N': 4, 'Lo': 0, 'P': 1, 'path': [[0, 0, 0, 0]], 'w_mode': 'single', 'w_entry': [0, 0, 1, 1, 2.5]}}, {'id': '12', 'name': '同段多路径', 'dtype': 'float32', 'seed': 11, 'params': {'l_1': 1, 'l_2': 1, 'B': 2, 'N': 4, 'Lo': 0, 'P': 2, 'path': [[0, 0, 0, 0], [0, 0, 0, 0]], 'w_mode': 'sum13', 'w_values': [1.0, 3.0]}}, {'id': '13', 'name': '非2幂形状', 'dtype': 'float32', 'seed': 12, 'params': {'l_1': 1, 'l_2': 1, 'B': 3, 'N': 59, 'Lo': 2, 'P': 13, 'path_cycle': [0, 1, 2], 'w_mode': 'random'}}, {'id': '14', 'name': '大规模', 'dtype': 'float32', 'seed': 13, 'params': {'l_1': 3, 'l_2': 3, 'B': 1000, 'N': 1000, 'Lo': 4, 'P': 128, 'path_cycle': [0, 1, 2, 3, 4], 'w_mode': 'random'}}, {'id': '15', 'name': '单路径单元素', 'dtype': 'float32', 'seed': 14, 'params': {'l_1': 1, 'l_2': 1, 'B': 1, 'N': 1, 'Lo': 1, 'P': 1, 'path': [[1, 0, 0, 0]], 'w_mode': 'diag', 'a_values': [1.0, 2.0, 3.0], 'b_values': [4.0, 5.0, 6.0], 'w_diag': [1.0, 1.0, 1.0]}}]
PERF_CASES = {'14'}


def _case(cid):
    for case in CASES:
        if case['id'] == cid:
            return case
    raise KeyError('unknown case id: %s' % cid)


def _build_path(pr):
    if 'path' in pr:
        return [list(row) for row in pr['path']]
    cycle = pr['path_cycle']
    offsets = {}
    col = 0
    for lo in sorted(set(cycle)):
        offsets[lo] = col
        col += 2 * lo + 1
    return [[
        cycle[i % len(cycle)],
        0,
        0,
        offsets[cycle[i % len(cycle)]]
    ] for i in range(pr['P'])]


def build_case(cid):
    case = _case(cid)
    pr = case['params']
    rng = np.random.default_rng(case['seed'])
    (l_1, l_2, Lo) = (pr['l_1'], pr['l_2'], pr['Lo'])
    (w1, w2) = (2 * l_1 + 1, 2 * l_2 + 1)
    BN = pr['B'] * pr['N']
    P = pr['P']
    path = _build_path(pr)
    assert len(path) == P, (cid, len(path), P)
    mode = pr['w_mode']
    a = rng.uniform(-1000.0, 1000.0, size=(BN, w1)).astype(np.float32)
    b = rng.uniform(-1000.0, 1000.0, size=(BN, w2)).astype(np.float32)
    W = rng.uniform(-1.0, 1.0, size=(P, 2 * Lo + 1, w1, w2)).astype(np.float32)
    if W.size:
        W /= np.float32(max(float(np.linalg.norm(W)), 1e-12))
    if mode == 'random':
        pass
    elif mode == 'scalar':
        a[...] = np.float32(pr['a_value'])
        b[...] = np.float32(pr['b_value'])
        W[...] = 0.0
        W[0, 0, 0, 0] = np.float32(pr['w_value'])
    elif mode == 'diag':
        a[...] = np.asarray(pr['a_values'], np.float32)
        if 'b_values' in pr:
            b[...] = np.asarray(pr['b_values'], np.float32)
        else:
            b[...] = np.float32(pr['b_value'])
        W[...] = 0.0
        for p in range(P):
            for (m, v) in enumerate(pr['w_diag']):
                W[p, m, m, min(m, w2 - 1)] = np.float32(v)
    elif mode == 'entries':
        a[...] = np.asarray(pr['a_values'], np.float32)
        b[...] = np.asarray(pr['b_values'], np.float32)
        W[...] = 0.0
        for (p, mo, m1, m2, v) in pr['w_entries']:
            W[p, mo, m1, m2] = np.float32(v)
    elif mode == 'single':
        W[...] = 0.0
        (p, mo, m1, m2, v) = pr['w_entry']
        W[p, mo, m1, m2] = np.float32(v)
    elif mode == 'sum13':
        W[...] = 0.0
        for (p, v) in enumerate(pr['w_values']):
            W[p, 0, 0, 0] = np.float32(v)
    elif mode == 'norm10':
        W *= np.float32(10.0 / max(float(np.linalg.norm(W)), 1e-12))
    elif mode == 'zero_b':
        b[...] = 0.0
    else:
        raise ValueError('unknown w_mode: %s' % mode)
    return ({'a': a, 'b': b, 'W': W, 'path': np.asarray(
        path,
        np.int32
    ).reshape(P, 4)}, {'l_1': l_1, 'l_2': l_2})


def cg_contract(a, b, W, path, l_1, l_2):
    BN = a.shape[0]
    groups = {}
    for (lo, oa, ob, oo) in path:
        groups.setdefault(lo, oo)
    width = sum((2 * lo + 1 for lo in sorted(groups)))
    out = np.zeros((BN, width), np.float32)
    for (p, (lo, oa, ob, oo)) in enumerate(path):
        wp = W[p][:2 * lo + 1]
        ap = a[:, oa:oa + 2 * l_1 + 1]
        bp = b[:, ob:ob + 2 * l_2 + 1]
        tmp = np.einsum('omk,nk->nom', wp, bp)
        out[:, oo:oo + 2 * lo + 1] += np.einsum('nom,nm->no', tmp, ap)
    return out


def run(cid):
    (inputs, attrs) = build_case(cid)
    path = [tuple((int(v) for v in row)) for row in inputs['path']]
    out = cg_contract(
        inputs['a'],
        inputs['b'],
        inputs['W'],
        path,
        attrs['l_1'],
        attrs['l_2']
    )
    return {'out': out}


def _selftest():
    for case in CASES:
        cid = case['id']
        (inputs, attrs) = build_case(cid)
        pr = case['params']
        (
            a,
            b,
            W,
            path
        ) = (inputs['a'], inputs['b'], inputs['W'], inputs['path'])
        (w1, w2) = (2 * attrs['l_1'] + 1, 2 * attrs['l_2'] + 1)
        (BN, P) = (pr['B'] * pr['N'], pr['P'])
        assert a.shape == (BN, w1), (cid, a.shape)
        assert b.shape == (BN, w2), (cid, b.shape)
        assert W.shape == (P, 2 * pr['Lo'] + 1, w1, w2), (cid, W.shape)
        assert path.shape == (P, 4), (cid, path.shape)
        assert path.dtype == np.int32, (cid, path.dtype)
        width = sum((2 * lo + 1 for lo in sorted({int(r[0]) for r in path})))
        head = '[%s] %-10s B*N=%d l_1=%d l_2=%d P=%d 输出宽度=%d 输出元素=%d' % (
            cid,
            case['name'],
            BN,
            attrs['l_1'],
            attrs['l_2'],
            P,
            width,
            BN * width
        )
        if cid in PERF_CASES:
            print(head + '  （大规模用例：只构造输入，不执行基准）')
            continue
        t0 = time.perf_counter()
        out = run(cid)['out']
        dt = (time.perf_counter() - t0) * 1000.0
        assert out.shape == (BN, width), (cid, out.shape)
        assert out.dtype == np.float32, (cid, out.dtype)
        print(head + '  用时=%.1f ms' % dt)
    print('selftest OK：15 条用例构造完成，形状/dtype 与题面 3.6 一致')
    return 0


def impl(a, b, W, path, l_1, l_2):
    return cg_contract(a, b, W, path, l_1, l_2)
