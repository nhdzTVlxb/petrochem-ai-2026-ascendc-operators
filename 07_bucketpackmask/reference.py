import sys
import time
import numpy as np
CASES = [{'id': '01', 'name': '基线正确性：两桶含零长度', 'dtype': 'float32', 'params': {'B': 4, 'C': 1, 'lens': [
    3,
    0,
    8,
    5
], 'boundaries': [
    4,
    8
], 'pad_value': 0.0, 'seq': 'arange'}, 'seed': 0}, {'id': '02', 'name': '边界判定：长度恰等于 boundary[0]', 'dtype': 'float32', 'params': {'B': 2, 'C': 2, 'lens': [
    4,
    8
], 'boundaries': [
    4,
    8
], 'pad_value': 0.0, 'seq': 'arange'}, 'seed': 1}, {'id': '03', 'name': '零长度序列：中间一条长度为 0', 'dtype': 'float32', 'params': {'B': 3, 'C': 2, 'lens': [
    5,
    0,
    7
], 'boundaries': [
    4,
    8
], 'pad_value': 0.0, 'seq': 'random'}, 'seed': 2}, {'id': '04', 'name': '全零退化批：Σlen = 0', 'dtype': 'float32', 'params': {'B': 3, 'C': 1, 'lens': [
    0,
    0,
    0
], 'boundaries': [
    4,
    8
], 'pad_value': 0.0, 'seq': 'random'}, 'seed': 3}, {'id': '05', 'name': '稳定顺序：长度乱序 [3,1,5,2]', 'dtype': 'float32', 'params': {'B': 4, 'C': 1, 'lens': [
    3,
    1,
    5,
    2
], 'boundaries': [8], 'pad_value': 0.0, 'seq': 'arange'}, 'seed': 4}, {'id': '06', 'name': '单桶批：所有长度落同一桶', 'dtype': 'float32', 'params': {'B': 3, 'C': 3, 'lens': [
    2,
    3,
    1
], 'boundaries': [8], 'pad_value': 0.0, 'seq': 'random'}, 'seed': 5}, {'id': '07', 'name': '满桶批：落最后一桶且长度等于边界', 'dtype': 'float32', 'params': {'B': 3, 'C': 2, 'lens': [
    8,
    8,
    8
], 'boundaries': [
    4,
    8
], 'pad_value': 0.0, 'seq': 'random'}, 'seed': 6}, {'id': '08', 'name': 'C=1：最窄通道', 'dtype': 'float32', 'params': {'B': 3, 'C': 1, 'lens': [3, 6, 8], 'boundaries': [4, 8], 'pad_value': 0.0, 'seq': 'random'}, 'seed': 7}, {'id': '09', 'name': 'C 非 2 的幂：C=17', 'dtype': 'float32', 'params': {'B': 6, 'C': 17, 'lens': [5, 9, 2, 7, 3, 6], 'boundaries': [4, 8, 16], 'pad_value': 0.0, 'seq': 'random'}, 'seed': 8}, {'id': '10', 'name': 'float16 输入', 'dtype': 'float16', 'params': {'B': 4, 'C': 3, 'lens': [3, 7, 1, 5], 'boundaries': [4, 8], 'pad_value': 0.0, 'seq': 'random'}, 'seed': 9}, {'id': '11', 'name': '容量由和决定：最长 2、和 12', 'dtype': 'float32', 'params': {'B': 6, 'C': 2, 'lens': [2, 2, 2, 2, 2, 2], 'boundaries': [4, 8], 'pad_value': 0.0, 'seq': 'random'}, 'seed': 10}, {'id': '12', 'name': 'pad_value 非零：-1.5', 'dtype': 'float32', 'params': {'B': 2, 'C': 2, 'lens': [3, 5], 'boundaries': [4, 8], 'pad_value': -1.5, 'seq': 'random'}, 'seed': 11}, {'id': '13', 'name': 'NaN 原值搬运', 'dtype': 'float32', 'params': {'B': 3, 'C': 2, 'lens': [4, 3, 5], 'boundaries': [4, 8], 'pad_value': 0.0, 'seq': 'random', 'inject_nan': 3}, 'seed': 12}, {'id': '14', 'name': '大规模：Σlen·C 接近 2²⁸', 'dtype': 'float32', 'params': {'B': 8000, 'C': 128, 'const_len': 250, 'boundaries': [256, 1024, 2048], 'pad_value': 0.0, 'seq': 'random', 'perf': True}, 'seed': 13}, {'id': '15', 'name': '超上界与空桶同时出现', 'dtype': 'float32', 'params': {'B': 5, 'C': 1, 'lens': [8, 0, 40, 0, 2], 'boundaries': [8, 16, 32], 'pad_value': 0.0, 'seq': 'arange'}, 'seed': 14}]


def _case(cid):
    for c in CASES:
        if c['id'] == cid:
            return c
    raise KeyError('未知用例编号：%s' % cid)


def _make_lens(p, B, rng):
    if 'lens' in p:
        return [int(v) for v in p['lens']]
    if 'const_len' in p:
        return [int(p['const_len'])] * B
    (lo, hi) = p['len_range']
    return [int(v) for v in rng.integers(lo, hi + 1, size=B)]


def build_case(cid):
    case = _case(cid)
    p = case['params']
    dt = np.dtype(case['dtype'])
    rng = np.random.default_rng(case['seed'])
    B = int(p['B'])
    C = int(p['C'])
    lens = _make_lens(p, B, rng)
    n = int(sum(lens))
    offsets = np.concatenate(([0], np.cumsum(lens))).astype(np.int32)
    if n == 0:
        seqs = np.zeros((0, C), dtype=dt)
    elif p.get('seq') == 'arange':
        seqs = np.arange(n * C, dtype=dt).reshape(n, C)
    else:
        seqs = rng.standard_normal((n, C), dtype=np.float32).astype(dt)
    for _ in range(int(p.get('inject_nan', 0))):
        r = int(rng.integers(0, n))
        c = int(rng.integers(0, C))
        seqs[r, c] = np.nan
    inputs = {'seqs': seqs, 'offsets': offsets}
    attrs = {
        'boundaries': [int(v) for v in p['boundaries']],
        'pad_value': float(p['pad_value'])
    }
    return (inputs, attrs)


def bucket_pack(seqs, offsets, boundaries, pad_value=0.0):
    B = len(offsets) - 1
    lens = [int(offsets[b + 1] - offsets[b]) for b in range(B)]
    K = len(boundaries)
    g = []
    for lb in lens:
        if lb == 0:
            g.append(-1)
            continue
        gb = -1
        for k in range(K):
            if lb <= boundaries[k]:
                gb = k
                break
        g.append(gb)
    used = sorted({x for x in g if x >= 0})
    remap = {k: i for (i, k) in enumerate(used)}
    G = len(used)
    caps = [0] * G
    for b in range(B):
        if g[b] < 0:
            continue
        caps[remap[g[b]]] += lens[b]
    cap = max(caps) if caps else 0
    C = seqs.shape[1] if seqs.ndim == 2 else 0
    packed = np.full((G, cap, C), pad_value, dtype=seqs.dtype)
    mask = np.zeros((G, cap), dtype=np.int8)
    inverse = np.full((B,), -1, dtype=np.int32)
    row = [0] * G
    for b in range(B):
        if g[b] < 0:
            continue
        j = remap[g[b]]
        r0 = row[j]
        n = lens[b]
        if n:
            packed[j, r0:r0 + n, :] = seqs[offsets[b]:offsets[b] + n, :]
            mask[j, r0:r0 + n] = 1
        inverse[b] = j * cap + r0
        row[j] = r0 + n
    return (packed, mask, inverse, np.array(caps, dtype=np.int32))


def run(cid):
    (inputs, attrs) = build_case(cid)
    (
        packed,
        mask,
        inverse,
        caps
    ) = bucket_pack(
        inputs['seqs'],
        inputs['offsets'],
        attrs['boundaries'],
        attrs['pad_value']
    )
    return {'packed': packed, 'mask': mask, 'inverse': inverse, 'caps': caps}


def selftest():
    for case in CASES:
        cid = case['id']
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        seqs = inputs['seqs']
        offsets = inputs['offsets']
        B = len(offsets) - 1
        C = seqs.shape[1]
        if case['params'].get('perf'):
            ms = (time.perf_counter() - t0) * 1000.0
            print('用例 %s %s：性能用例，仅构造输入 seqs=%s offsets=%s，输入 %.1f MB，构造用时 %.2f ms' % (
                cid,
                case['name'],
                seqs.shape,
                offsets.shape,
                seqs.nbytes / 1000000.0,
                ms
            ))
            continue
        (
            packed,
            mask,
            inverse,
            caps
        ) = bucket_pack(seqs, offsets, attrs['boundaries'], attrs['pad_value'])
        G = int(caps.shape[0])
        cap = int(caps.max()) if G else 0
        assert packed.shape == (G, cap, C), (cid, packed.shape, G, cap, C)
        assert packed.dtype == seqs.dtype, (cid, packed.dtype, seqs.dtype)
        assert mask.shape == (G, cap), (cid, mask.shape)
        assert mask.dtype == np.int8, (cid, mask.dtype)
        assert inverse.shape == (B,), (cid, inverse.shape)
        assert inverse.dtype == np.int32, (cid, inverse.dtype)
        assert caps.shape == (G,), (cid, caps.shape)
        assert caps.dtype == np.int32, (cid, caps.dtype)
        ms = (time.perf_counter() - t0) * 1000.0
        print('用例 %s %s：B=%d C=%d -> packed=%s mask=%s inverse=%s caps=%s，用时 %.2f ms' % (
            cid,
            case['name'],
            B,
            C,
            packed.shape,
            mask.shape,
            inverse.shape,
            caps.shape,
            ms
        ))
    print('selftest 通过：%d 条用例' % len(CASES))
    return 0


def impl(seqs, offsets, boundaries, pad_value):
    return bucket_pack(seqs, offsets, boundaries, pad_value)
