import sys
import time
import numpy as np
CASES = [{'id': '01', 'name': '拆分算术', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 1,
    'N': 1,
    'K': 1,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'split_arith'
}, 'seed': 0}, {'id': '02', 'name': '最小规模 64', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 64,
    'N': 64,
    'K': 64,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 0.1
}, 'seed': 1}, {'id': '03', 'name': '主力场景 512', 'dtype': 'float32', 'params': {
    'B': 8,
    'M': 512,
    'N': 512,
    'K': 512,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 0.1
}, 'seed': 2}, {'id': '04', 'name': '性能用例 4096', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 4096,
    'N': 4096,
    'K': 4096,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 0.1
}, 'seed': 3}, {'id': '05', 'name': '批量维上限 32', 'dtype': 'float32', 'params': {
    'B': 32,
    'M': 1024,
    'N': 1024,
    'K': 1024,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 0.1
}, 'seed': 4}, {'id': '06', 'name': '中等量级 1e-2', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 256,
    'N': 256,
    'K': 256,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 0.01
}, 'seed': 5}, {'id': '07', 'name': '非对齐尾块', 'dtype': 'float32', 'params': {
    'B': 3,
    'M': 177,
    'N': 13,
    'K': 1000,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 0.1
}, 'seed': 6}, {'id': '08', 'name': '量级 1e-4', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 256,
    'N': 256,
    'K': 256,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 0.0001
}, 'seed': 7}, {'id': '09', 'name': '累加器语义 K=2048', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 64,
    'N': 64,
    'K': 2048,
    's_a': 0,
    's_b': 0,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 1.0
}, 'seed': 8}, {'id': '10', 'name': '不放大退化路径', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 256,
    'N': 256,
    'K': 256,
    's_a': 0,
    's_b': 0,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'normal',
    'scale': 1.0
}, 'seed': 9}, {'id': '11', 'name': '放大后接近上限', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 128,
    'N': 128,
    'K': 128,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'near_limit',
    'peak': 2.0
}, 'seed': 10}, {'id': '12', 'name': 'K 极限对照', 'dtype': 'float32', 'params': {
    'B': 1,
    'M': 256,
    'N': 256,
    'K': 4096,
    'K_pair': 1,
    's_a': 11,
    's_b': 11,
    'transpose_a': False,
    'transpose_b': False,
    'gen': 'k_extreme',
    'scale': 0.1
}, 'seed': 11}, {'id': '13', 'name': '正负混合输入', 'dtype': 'float32', 'params': {'B': 2, 'M': 256, 'N': 256, 'K': 256, 's_a': 11, 's_b': 11, 'transpose_a': False, 'transpose_b': False, 'gen': 'mixed_sign', 'scale': 0.1}, 'seed': 12}, {'id': '14', 'name': '转置组合 nn/nt/tn/tt', 'dtype': 'float32', 'params': {'B': 2, 'M': 32, 'N': 48, 'K': 64, 's_a': 11, 's_b': 11, 'transpose_a': False, 'transpose_b': False, 'gen': 'transpose', 'combos': ['nn', 'nt', 'tn', 'tt'], 'scale': 0.1}, 'seed': 13}, {'id': '15', 'name': '非对称放大 s_b=7', 'dtype': 'float32', 'params': {'B': 1, 'M': 256, 'N': 256, 'K': 256, 's_a': 11, 's_b': 7, 'transpose_a': False, 'transpose_b': False, 'gen': 'normal', 'scale': 0.1}, 'seed': 14}]
PERF_CASE_ID = '04'
_CASE_BY_ID = {case['id']: case for case in CASES}
COMBOS = ((
    'nn',
    False,
    False
), ('nt', False, True), ('tn', True, False), ('tt', True, True))


def sgemm_fp16_sim(A, B, s_a=11, s_b=11, transpose_a=False, transpose_b=False):
    Aop = np.swapaxes(A, -1, -2) if transpose_a else A
    Bop = np.swapaxes(B, -1, -2) if transpose_b else B
    A2 = (Aop * np.float32(2.0 ** s_a)).astype(np.float32)
    B2 = (Bop * np.float32(2.0 ** s_b)).astype(np.float32)
    aH = A2.astype(np.float16).astype(np.float32)
    aL = (A2 - aH).astype(np.float16).astype(np.float32)
    bH = B2.astype(np.float16).astype(np.float32)
    bL = (B2 - bH).astype(np.float16).astype(np.float32)
    S = (aH @ bH).astype(np.float32)
    S = (S + (aH @ bL).astype(np.float32)).astype(np.float32)
    S = (S + (aL @ bH).astype(np.float32)).astype(np.float32)
    return (S * np.float32(2.0 ** (-(s_a + s_b)))).astype(np.float32)


def _rand(rng, shape, scale):
    a = rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)
    m = float(np.max(np.abs(a)))
    if m > 0.0:
        floor = np.float32(m / 1000.0)
        tiny = np.abs(a) < floor
        if tiny.any():
            a[tiny] = np.where(a[tiny] < 0, -floor, floor)
    return a


def _near_limit(rng, shape, peak):
    a = rng.uniform(-0.95 * peak, 0.95 * peak, size=shape).astype(np.float32)
    a.flat[0] = np.float32(peak)
    a.flat[1] = np.float32(-peak)
    floor = np.float32(peak / 1000.0)
    tiny = np.abs(a) < floor
    if tiny.any():
        a[tiny] = np.where(a[tiny] < 0, -floor, floor)
    return a


def build_case(cid):
    case = _CASE_BY_ID[cid]
    p = case['params']
    rng = np.random.default_rng(case['seed'])
    gen = p['gen']
    (B, M, N, K) = (p['B'], p['M'], p['N'], p['K'])
    if gen == 'split_arith':
        A = np.array([[[1.0 + 2.0 ** (-12)]]], np.float32)
        Bm = np.array([[[1.0]]], np.float32)
    elif gen == 'near_limit':
        A = _near_limit(rng, (B, M, K), p['peak'])
        Bm = _near_limit(rng, (B, K, N), p['peak'])
    elif gen == 'mixed_sign':
        A = _rand(rng, (B, M, K), p['scale'])
        Bm = _rand(rng, (B, K, N), p['scale'])
        (
            A.flat[0],
            A.flat[1]
        ) = (np.float32(p['scale']), np.float32(-p['scale']))
        (
            Bm.flat[0],
            Bm.flat[1]
        ) = (np.float32(-p['scale']), np.float32(p['scale']))
    else:
        A = _rand(rng, (B, M, K), p['scale'])
        Bm = _rand(rng, (B, K, N), p['scale'])
    inputs = {'A': A, 'B': Bm}
    attrs = {
        's_a': int(p['s_a']),
        's_b': int(p['s_b']),
        'transpose_a': bool(p['transpose_a']),
        'transpose_b': bool(p['transpose_b'])
    }
    if gen == 'k_extreme':
        k1 = int(p['K_pair'])
        inputs['A_k1'] = _rand(rng, (B, M, k1), p['scale'])
        inputs['B_k1'] = _rand(rng, (B, k1, N), p['scale'])
    return (inputs, attrs)


def run(cid):
    (inputs, attrs) = build_case(cid)
    p = _CASE_BY_ID[cid]['params']
    gen = p['gen']
    (A, Bm) = (inputs['A'], inputs['B'])
    common = dict(s_a=attrs['s_a'], s_b=attrs['s_b'])
    if gen == 'transpose':
        out = {}
        for (name, ta, tb) in COMBOS:
            A_raw = np.swapaxes(A, -1, -2) if ta else A
            B_raw = np.swapaxes(Bm, -1, -2) if tb else Bm
            out['C_' + name] = sgemm_fp16_sim(
                A_raw,
                B_raw,
                transpose_a=ta,
                transpose_b=tb,
                **common
            )
        return out
    if gen == 'k_extreme':
        return {'C': sgemm_fp16_sim(
            A,
            Bm,
            **common
        ), 'C_k1': sgemm_fp16_sim(inputs['A_k1'], inputs['B_k1'], **common)}
    return {'C': sgemm_fp16_sim(
        A,
        Bm,
        transpose_a=attrs['transpose_a'],
        transpose_b=attrs['transpose_b'],
        **common
    )}


def _selftest():
    for case in CASES:
        cid = case['id']
        p = case['params']
        (B, M, N, K) = (p['B'], p['M'], p['N'], p['K'])
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        (A, Bm) = (inputs['A'], inputs['B'])
        assert A.shape == (B, M, K), (cid, A.shape)
        assert Bm.shape == (B, K, N), (cid, Bm.shape)
        assert A.dtype == np.float32 and Bm.dtype == np.float32, (
            cid,
            A.dtype,
            Bm.dtype
        )
        if cid == PERF_CASE_ID:
            print('[%s] %-18s A%s B%s 元素=%d, %d 2·M·N·K·B=%.3g GFLOP 性能用例：仅构造输入，不执行基准计算' % (
                cid,
                case['name'],
                A.shape,
                Bm.shape,
                A.size,
                Bm.size,
                2.0 * M * N * K * B / 1000000000.0
            ))
            del inputs, A, Bm
            continue
        out = run(cid)
        for (key, val) in out.items():
            assert val.shape == (B, M, N), (cid, key, val.shape)
            assert val.dtype == np.float32, (cid, key, val.dtype)
        ms = (time.perf_counter() - t0) * 1000
        shapes = ' '.join(('%s%s' % (k, v.shape) for (k, v) in out.items()))
        print('[%s] %-18s A%s B%s K=%d -> %s 2·M·N·K·B=%.3g GFLOP 耗时=%.1f ms' % (
            cid,
            case['name'],
            A.shape,
            Bm.shape,
            K,
            shapes,
            2.0 * M * N * K * B / 1000000000.0,
            ms
        ))
        del inputs, out
    return 0


def impl(
    A,
    B,
    A_k1=None,
    B_k1=None,
    s_a=11,
    s_b=11,
    transpose_a=False,
    transpose_b=False,
    variant='main',
    part=0
):
    if variant == 'k_pair':
        outs = (sgemm_fp16_sim(
            A,
            B,
            s_a=s_a,
            s_b=s_b,
            transpose_a=transpose_a,
            transpose_b=transpose_b
        ), sgemm_fp16_sim(
            A_k1,
            B_k1,
            s_a=s_a,
            s_b=s_b,
            transpose_a=transpose_a,
            transpose_b=transpose_b
        ))
        return outs[int(part)]
    if variant == 'transpose':
        outs = []
        for (_name, ta, tb) in COMBOS:
            A_raw = np.swapaxes(A, -1, -2) if ta else A
            B_raw = np.swapaxes(B, -1, -2) if tb else B
            outs.append(sgemm_fp16_sim(
                A_raw,
                B_raw,
                s_a=s_a,
                s_b=s_b,
                transpose_a=ta,
                transpose_b=tb
            ))
        return outs[int(part)]
    return sgemm_fp16_sim(
        A,
        B,
        s_a=s_a,
        s_b=s_b,
        transpose_a=transpose_a,
        transpose_b=transpose_b
    )
