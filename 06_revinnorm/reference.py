import sys
import time
import warnings
import numpy as np
CASES = [{'id': '01', 'name': '基础手算', 'dtype': 'float32', 'seed': 0, 'params': {'B': 1, 'L': 2, 'C': 1, 'affine': False, 'x_mode': 'given', 'values': [[
    [1.0],
    [3.0]
]]}}, {'id': '02', 'name': '主力场景', 'dtype': 'float32', 'seed': 1, 'params': {
    'B': 8,
    'L': 512,
    'C': 4,
    'affine': False,
    'x_mode': 'random'
}}, {'id': '03', 'name': '常数序列', 'dtype': 'float32', 'seed': 2, 'params': {
    'B': 2,
    'L': 3,
    'C': 2,
    'affine': False,
    'x_mode': 'constant',
    'value': 2.0
}}, {'id': '04', 'name': '有效长度1', 'dtype': 'float32', 'seed': 3, 'params': {
    'B': 4,
    'L': 2,
    'C': 2,
    'affine': False,
    'x_mode': 'one_valid',
    'value': 3.0
}}, {'id': '05', 'name': '缺失值传播', 'dtype': 'float32', 'seed': 4, 'params': {'B': 2, 'L': 3, 'C': 2, 'affine': False, 'x_mode': 'given', 'values': [[
    [1.0],
    [0.0],
    [3.0]
]], 'nan_rows': [1]}}, {'id': '06', 'name': '往返还原', 'dtype': 'float32', 'seed': 5, 'params': {
    'B': 4,
    'L': 32,
    'C': 2,
    'affine': False,
    'x_mode': 'random'
}}, {'id': '07', 'name': '仿射参数', 'dtype': 'float32', 'seed': 6, 'params': {
    'B': 2,
    'L': 16,
    'C': 3,
    'affine': True,
    'gamma': 2.0,
    'beta': 1.0,
    'x_mode': 'random'
}}, {'id': '08', 'name': '整通道全NaN', 'dtype': 'float32', 'seed': 7, 'params': {
    'B': 2,
    'L': 8,
    'C': 2,
    'affine': False,
    'x_mode': 'nan_channel',
    'nan_channel': 0
}}, {'id': '09', 'name': '大batch短序列', 'dtype': 'float32', 'seed': 8, 'params': {
    'B': 4096,
    'L': 3,
    'C': 2,
    'affine': False,
    'x_mode': 'random_walk'
}}, {'id': '10', 'name': '满规模性能', 'dtype': 'float32', 'seed': 9, 'params': {
    'B': 4096,
    'L': 512,
    'C': 1,
    'affine': False,
    'x_mode': 'random'
}}, {'id': '11', 'name': '长序列大通道', 'dtype': 'float32', 'seed': 10, 'params': {
    'B': 2,
    'L': 4096,
    'C': 64,
    'affine': False,
    'x_mode': 'random'
}}, {'id': '12', 'name': '大幅度输入', 'dtype': 'float32', 'seed': 11, 'params': {
    'B': 2,
    'L': 64,
    'C': 2,
    'affine': False,
    'x_mode': 'large',
    'amp': 1000000.0
}}, {'id': '13', 'name': '小方差边界', 'dtype': 'float32', 'seed': 12, 'params': {'B': 2, 'L': 32, 'C': 2, 'affine': False, 'x_mode': 'small_std', 'std': 1e-06}}, {'id': '14', 'name': '单点序列', 'dtype': 'float32', 'seed': 13, 'params': {'B': 8, 'L': 1, 'C': 3, 'affine': False, 'x_mode': 'random'}}, {'id': '15', 'name': '非对齐通道', 'dtype': 'float32', 'seed': 14, 'params': {'B': 5, 'L': 7, 'C': 3, 'affine': False, 'x_mode': 'random'}}]
PERF_CASES = {'10'}


def _case(cid):
    for case in CASES:
        if case['id'] == cid:
            return case
    raise KeyError('unknown case id: %s' % cid)


def build_case(cid):
    case = _case(cid)
    pr = case['params']
    rng = np.random.default_rng(case['seed'])
    (B, L, C) = (pr['B'], pr['L'], pr['C'])
    mode = pr['x_mode']
    if mode == 'given':
        base = np.asarray(pr['values'], np.float32)
        x = np.broadcast_to(base, (B, L, C)).astype(np.float32)
        for t in pr.get('nan_rows', []):
            x[:, t, :] = np.nan
    elif mode == 'random':
        x = rng.standard_normal((B, L, C), dtype=np.float32)
    elif mode == 'constant':
        x = np.full((B, L, C), pr['value'], np.float32)
    elif mode == 'one_valid':
        x = np.full((B, L, C), pr['value'], np.float32)
        x[:, 0, :] = np.nan
    elif mode == 'nan_channel':
        x = rng.standard_normal((B, L, C), dtype=np.float32)
        x[:, :, pr['nan_channel']] = np.nan
    elif mode == 'random_walk':
        x = np.cumsum(rng.standard_normal((B, L, C), dtype=np.float32), axis=1)
    elif mode == 'large':
        sign = np.where(rng.random((B, L, C)) < 0.5, -1.0, 1.0)
        x = (sign * pr['amp']).astype(np.float32)
    elif mode == 'small_std':
        x = (rng.standard_normal((B, L, C)) * pr['std']).astype(np.float32)
    else:
        raise ValueError('unknown x_mode: %s' % mode)
    inputs = {'x': x}
    if pr['affine']:
        inputs['gamma'] = np.full(C, pr['gamma'], np.float32)
        inputs['beta'] = np.full(C, pr['beta'], np.float32)
    return (inputs, {'eps': 1e-05, 'affine': pr['affine']})


def revin_norm(x, eps=1e-05, affine=False, gamma=None, beta=None):
    x = np.asarray(x)
    m = np.nanmean(x, axis=1, keepdims=True)
    sd = np.sqrt(np.nanmean((x - m) ** 2, axis=1, keepdims=True))
    y = (x - m) / (sd + eps)
    zero = np.broadcast_to(sd == 0, y.shape) & ~np.isnan(x)
    y = np.where(zero, 0.0, y)
    if affine:
        y = y * gamma + beta
    return (y.astype(np.float32), m[
        :,
        0,
        :
    ].astype(np.float32), sd[:, 0, :].astype(np.float32))


def run(cid):
    (inputs, attrs) = build_case(cid)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        (
            y,
            mean,
            std
        ) = revin_norm(
            inputs['x'],
            eps=attrs['eps'],
            affine=attrs['affine'],
            gamma=inputs.get('gamma'),
            beta=inputs.get('beta')
        )
    return {'y': y, 'mean': mean, 'std': std}


def _selftest():
    for case in CASES:
        cid = case['id']
        (inputs, attrs) = build_case(cid)
        x = inputs['x']
        (B, L, C) = x.shape
        assert x.shape == (B, L, C), (cid, x.shape)
        assert x.dtype == np.float32, (cid, x.dtype)
        if attrs['affine']:
            assert inputs['gamma'].shape == (C,), (cid, inputs['gamma'].shape)
            assert inputs['beta'].shape == (C,), (cid, inputs['beta'].shape)
        head = '[%s] %-12s B=%d L=%d C=%d affine=%s 元素=%d' % (
            cid,
            case['name'],
            B,
            L,
            C,
            attrs['affine'],
            B * L * C
        )
        if cid in PERF_CASES:
            print(head + '  （性能用例：只构造输入，不执行基准）')
            continue
        t0 = time.perf_counter()
        out = run(cid)
        dt = (time.perf_counter() - t0) * 1000.0
        assert out['y'].shape == (B, L, C), (cid, out['y'].shape)
        assert out['mean'].shape == (B, C), (cid, out['mean'].shape)
        assert out['std'].shape == (B, C), (cid, out['std'].shape)
        for key in ('y', 'mean', 'std'):
            assert out[key].dtype == np.float32, (cid, key, out[key].dtype)
        print(head + '  用时=%.2f ms' % dt)
    print('selftest OK：15 条用例构造完成，形状/dtype 与题面 3.6 一致')
    return 0


def impl(x, gamma=None, beta=None, eps=1e-05, affine=False):
    return revin_norm(x, eps=eps, affine=affine, gamma=gamma, beta=beta)
