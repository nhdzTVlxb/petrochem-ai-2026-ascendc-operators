import sys
import time
import numpy as np
CASES = [{'id': '01', 'name': '常规：N=10 win=4 stride=3', 'dtype': 'float32', 'params': {
    'N': 10,
    'C': 1,
    'win': 4,
    'stride': 3,
    'dilation': 1,
    'seq': 'arange'
}, 'seed': 0}, {'id': '02', 'name': '恰好整除：N=9 win=3 stride=3', 'dtype': 'float32', 'params': {
    'N': 9,
    'C': 1,
    'win': 3,
    'stride': 3,
    'dilation': 1
}, 'seed': 1}, {'id': '03', 'name': '尾部丢弃：N=9 win=4 stride=4', 'dtype': 'float32', 'params': {
    'N': 9,
    'C': 1,
    'win': 4,
    'stride': 4,
    'dilation': 1
}, 'seed': 2}, {'id': '04', 'name': '不重叠：win=4 stride=4 N=20', 'dtype': 'float32', 'params': {
    'N': 20,
    'C': 2,
    'win': 4,
    'stride': 4,
    'dilation': 1
}, 'seed': 3}, {'id': '05', 'name': '空洞：win=3 stride=2 dilation=4 N=10', 'dtype': 'float32', 'params': {
    'N': 10,
    'C': 1,
    'win': 3,
    'stride': 2,
    'dilation': 4,
    'seq': 'arange'
}, 'seed': 4}, {'id': '06', 'name': '最大间隔：win=3 stride=1 dilation=3 N=20', 'dtype': 'float32', 'params': {
    'N': 20,
    'C': 1,
    'win': 3,
    'stride': 1,
    'dilation': 3
}, 'seed': 5}, {'id': '07', 'name': '下标公式：win=3 stride=4 dilation=2 N=30', 'dtype': 'float32', 'params': {
    'N': 30,
    'C': 1,
    'win': 3,
    'stride': 4,
    'dilation': 2
}, 'seed': 6}, {'id': '08', 'name': 'P=0：跨度大于 N', 'dtype': 'float32', 'params': {
    'N': 512,
    'C': 1,
    'win': 1024,
    'stride': 256,
    'dilation': 1
}, 'seed': 7}, {'id': '09', 'name': '单元素窗口：win=1 stride=1 N=16', 'dtype': 'float32', 'params': {
    'N': 16,
    'C': 1,
    'win': 1,
    'stride': 1,
    'dilation': 1,
    'seq': 'arange'
}, 'seed': 8}, {'id': '10', 'name': '输入含 NaN', 'dtype': 'float32', 'params': {
    'N': 32,
    'C': 2,
    'win': 4,
    'stride': 2,
    'dilation': 1,
    'inject_nan': 2
}, 'seed': 9}, {'id': '11', 'name': '大批量（性能）：N=10⁶ win=1024 stride=256', 'dtype': 'float32', 'params': {
    'N': 1000000,
    'C': 1,
    'win': 1024,
    'stride': 256,
    'dilation': 1,
    'perf': True
}, 'seed': 10}, {'id': '12', 'name': '非对齐：C=13 win=64 stride=32 N=1000', 'dtype': 'float32', 'params': {
    'N': 1000,
    'C': 13,
    'win': 64,
    'stride': 32,
    'dilation': 1
}, 'seed': 11}, {'id': '13', 'name': '窗口上限：win=8192 stride=8192 N=10⁵', 'dtype': 'float32', 'params': {'N': 100000, 'C': 1, 'win': 8192, 'stride': 8192, 'dilation': 1}, 'seed': 12}, {'id': '14', 'name': '稀疏采样：win=8 stride=16 N=1000', 'dtype': 'float32', 'params': {'N': 1000, 'C': 1, 'win': 8, 'stride': 16, 'dilation': 1}, 'seed': 13}, {'id': '15', 'name': '多通道：C=64 win=256 stride=128 N=10⁵', 'dtype': 'float32', 'params': {'N': 100000, 'C': 64, 'win': 256, 'stride': 128, 'dilation': 1}, 'seed': 14}]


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
    N = int(p['N'])
    C = int(p['C'])
    if p.get('seq') == 'arange':
        x = np.arange(N * C, dtype=dt).reshape(N, C)
    else:
        x = rng.standard_normal((N, C), dtype=np.float32).astype(dt)
    for _ in range(int(p.get('inject_nan', 0))):
        n = int(rng.integers(0, N))
        c = int(rng.integers(0, C))
        x[n, c] = np.nan
    inputs = {'x': x}
    attrs = {
        'win': int(p['win']),
        'stride': int(p['stride']),
        'dilation': int(p['dilation'])
    }
    return (inputs, attrs)


def sliding_window(x, win=1024, stride=256, dilation=1):
    (N, C) = x.shape
    span = (win - 1) * dilation + 1
    P = (N - span) // stride + 1 if N >= span else 0
    idx = np.arange(P)[:, None] * stride + np.arange(win)[None, :] * dilation
    out = x[idx.reshape(-1), :].reshape(P, win, C)
    return (out.astype(x.dtype), idx.astype(np.int32))


def run(cid):
    (inputs, attrs) = build_case(cid)
    (
        out,
        index
    ) = sliding_window(
        inputs['x'],
        attrs['win'],
        attrs['stride'],
        attrs['dilation']
    )
    return {'out': out, 'index': index}


def selftest():
    for case in CASES:
        cid = case['id']
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        x = inputs['x']
        (N, C) = x.shape
        win = attrs['win']
        stride = attrs['stride']
        dilation = attrs['dilation']
        span = (win - 1) * dilation + 1
        P = (N - span) // stride + 1 if N >= span else 0
        if case['params'].get('perf'):
            ms = (time.perf_counter() - t0) * 1000.0
            print('用例 %s %s：性能用例，仅构造输入 x=%s，输入 %.1f MB，预期输出 out=(%d,%d,%d) 约 %.1f MB，构造用时 %.2f ms' % (
                cid,
                case['name'],
                x.shape,
                x.nbytes / 1000000.0,
                P,
                win,
                C,
                P * win * C * 4 / 1000000.0,
                ms
            ))
            continue
        (out, index) = sliding_window(x, win, stride, dilation)
        assert out.shape == (P, win, C), (cid, out.shape, (P, win, C))
        assert out.dtype == np.float32, (cid, out.dtype)
        assert index.shape == (P, win), (cid, index.shape, (P, win))
        assert index.dtype == np.int32, (cid, index.dtype)
        ms = (time.perf_counter() - t0) * 1000.0
        print('用例 %s %s：x=%s -> out=%s index=%s，用时 %.2f ms' % (
            cid,
            case['name'],
            x.shape,
            out.shape,
            index.shape,
            ms
        ))
    print('selftest 通过：%d 条用例' % len(CASES))
    return 0


def impl(x, win, stride, dilation):
    return sliding_window(x, win, stride, dilation)
