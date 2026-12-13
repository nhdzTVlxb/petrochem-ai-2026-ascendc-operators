import sys
import time
import numpy as np
CASES = [{'id': '01', 'name': '整除：L=8 patch_len=4 stride=4', 'dtype': 'float32', 'params': {
    'B': 1,
    'C': 1,
    'L': 8,
    'patch_len': 4,
    'stride': 4,
    'pad': 'zero',
    'seq': 'arange'
}, 'seed': 0}, {'id': '02', 'name': '重叠：L=10 patch_len=4 stride=3', 'dtype': 'float32', 'params': {
    'B': 2,
    'C': 1,
    'L': 10,
    'patch_len': 4,
    'stride': 3,
    'pad': 'zero'
}, 'seed': 1}, {'id': '03', 'name': '尾部丢弃：L=11 patch_len=4 stride=3', 'dtype': 'float32', 'params': {
    'B': 2,
    'C': 1,
    'L': 11,
    'patch_len': 4,
    'stride': 3,
    'pad': 'zero'
}, 'seed': 2}, {'id': '04', 'name': '不重叠：L=64 patch_len=8 stride=8', 'dtype': 'float32', 'params': {
    'B': 4,
    'C': 2,
    'L': 64,
    'patch_len': 8,
    'stride': 8,
    'pad': 'zero'
}, 'seed': 3}, {'id': '05', 'name': '补齐：L=2 patch_len=4 stride=2 pad=last', 'dtype': 'float32', 'params': {
    'B': 1,
    'C': 1,
    'L': 2,
    'patch_len': 4,
    'stride': 2,
    'pad': 'last',
    'seq': 'arange'
}, 'seed': 4}, {'id': '06', 'name': '补齐：L=3 patch_len=8 stride=2 pad=zero', 'dtype': 'float32', 'params': {
    'B': 1,
    'C': 1,
    'L': 3,
    'patch_len': 8,
    'stride': 2,
    'pad': 'zero'
}, 'seed': 5}, {'id': '07', 'name': 'stride=1：L=64 patch_len=8，P=57', 'dtype': 'float32', 'params': {
    'B': 2,
    'C': 1,
    'L': 64,
    'patch_len': 8,
    'stride': 1,
    'pad': 'zero'
}, 'seed': 6}, {'id': '08', 'name': '非对称形状：B=3 C=5 L=37 patch_len=6 stride=4', 'dtype': 'float32', 'params': {
    'B': 3,
    'C': 5,
    'L': 37,
    'patch_len': 6,
    'stride': 4,
    'pad': 'zero'
}, 'seed': 7}, {'id': '09', 'name': '极小长度：L=1 patch_len=4 stride=2 pad=last', 'dtype': 'float32', 'params': {
    'B': 1,
    'C': 1,
    'L': 1,
    'patch_len': 4,
    'stride': 2,
    'pad': 'last'
}, 'seed': 8}, {'id': '10', 'name': '输入含 NaN', 'dtype': 'float32', 'params': {
    'B': 2,
    'C': 2,
    'L': 16,
    'patch_len': 4,
    'stride': 4,
    'pad': 'zero',
    'inject_nan': 2
}, 'seed': 9}, {'id': '11', 'name': '主力规模（性能）：B=2048 L=336 patch_len=16 stride=8', 'dtype': 'float32', 'params': {
    'B': 2048,
    'C': 8,
    'L': 336,
    'patch_len': 16,
    'stride': 8,
    'pad': 'zero',
    'perf': True
}, 'seed': 10}, {'id': '12', 'name': '长序列：L=2048 patch_len=32 stride=16', 'dtype': 'float32', 'params': {
    'B': 64,
    'C': 1,
    'L': 2048,
    'patch_len': 32,
    'stride': 16,
    'pad': 'zero'
}, 'seed': 11}, {'id': '13', 'name': '单块最长：L=512 patch_len=512 stride=512', 'dtype': 'float32', 'params': {'B': 8, 'C': 4, 'L': 512, 'patch_len': 512, 'stride': 512, 'pad': 'zero'}, 'seed': 12}, {'id': '14', 'name': 'C 非对齐：C=63 patch_len=8 stride=3', 'dtype': 'float32', 'params': {'B': 5, 'C': 63, 'L': 97, 'patch_len': 8, 'stride': 3, 'pad': 'zero'}, 'seed': 13}, {'id': '15', 'name': '单块边界：L=32 patch_len=32 stride=32', 'dtype': 'float32', 'params': {'B': 4, 'C': 2, 'L': 32, 'patch_len': 32, 'stride': 32, 'pad': 'zero'}, 'seed': 14}]


def _case(cid):
    for c in CASES:
        if c['id'] == cid:
            return c
    raise KeyError('未知用例编号：%s' % cid)


def build_case(cid):
    case = _case(cid)
    p = case['params']
    dt = np.dtype(case['dtype'])
    rng = np.random.default_rng(case['seed'])
    B = int(p['B'])
    C = int(p['C'])
    L = int(p['L'])
    if p.get('seq') == 'arange':
        x = np.arange(B * C * L, dtype=dt).reshape(B, C, L)
    else:
        x = rng.standard_normal((B, C, L), dtype=np.float32).astype(dt)
    for _ in range(int(p.get('inject_nan', 0))):
        b = int(rng.integers(0, B))
        c = int(rng.integers(0, C))
        l = int(rng.integers(0, L))
        x[b, c, l] = np.nan
    inputs = {'x': x}
    attrs = {
        'patch_len': int(p['patch_len']),
        'stride': int(p['stride']),
        'pad': p['pad']
    }
    return (inputs, attrs)


def patch_embed(x, patch_len=16, stride=8, pad='zero'):
    (B, C, L) = x.shape
    if L < patch_len:
        k = patch_len - L
        fill = np.zeros(x.shape[:-1] + (
            k,
        ), dtype=x.dtype) if pad == 'zero' else np.repeat(x[
            ...,
            -1:
        ], k, axis=-1)
        xs = np.concatenate([x, fill], axis=-1)
        P = 1
        mask = np.zeros((B, C, P), np.int8)
    else:
        xs = x
        P = (L - patch_len) // stride + 1
        mask = np.ones((B, C, P), np.int8)
    idx = np.arange(P)[:, None] * stride + np.arange(patch_len)[None, :]
    z = xs[..., idx]
    return (z.astype(np.float32), mask)


def run(cid):
    (inputs, attrs) = build_case(cid)
    (
        z,
        pad_mask
    ) = patch_embed(
        inputs['x'],
        attrs['patch_len'],
        attrs['stride'],
        attrs['pad']
    )
    return {'z': z, 'pad_mask': pad_mask}


def selftest():
    for case in CASES:
        cid = case['id']
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        x = inputs['x']
        (B, C, L) = x.shape
        patch_len = attrs['patch_len']
        stride = attrs['stride']
        P = 1 if L < patch_len else (L - patch_len) // stride + 1
        D = patch_len
        if case['params'].get('perf'):
            ms = (time.perf_counter() - t0) * 1000.0
            print('用例 %s %s：性能用例，仅构造输入 x=%s，输入 %.1f MB，预期输出 z=(%d,%d,%d,%d) 约 %.1f MB，构造用时 %.2f ms' % (
                cid,
                case['name'],
                x.shape,
                x.nbytes / 1000000.0,
                B,
                C,
                P,
                D,
                B * C * P * D * 4 / 1000000.0,
                ms
            ))
            continue
        (z, pad_mask) = patch_embed(x, patch_len, stride, attrs['pad'])
        assert z.shape == (B, C, P, D), (cid, z.shape, (B, C, P, D))
        assert z.dtype == np.float32, (cid, z.dtype)
        assert pad_mask.shape == (B, C, P), (cid, pad_mask.shape)
        assert pad_mask.dtype == np.int8, (cid, pad_mask.dtype)
        ms = (time.perf_counter() - t0) * 1000.0
        print('用例 %s %s：x=%s -> z=%s pad_mask=%s，用时 %.2f ms' % (
            cid,
            case['name'],
            x.shape,
            z.shape,
            pad_mask.shape,
            ms
        ))
    print('selftest 通过：%d 条用例' % len(CASES))
    return 0


def impl(x, patch_len, stride, pad):
    return patch_embed(x, patch_len, stride, pad)
