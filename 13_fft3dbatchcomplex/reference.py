import sys
import time
import numpy as np
CASES = [{'id': '01', 'name': '单轴长度4', 'dtype': 'float32', 'seed': 0, 'params': {'batch': 1, 'Nx': 4, 'Ny': 1, 'Nz': 1, 'norm': 'backward', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'given', 'real_values': [
    1.0,
    0.0,
    1.0,
    0.0
]}}, {'id': '02', 'name': '常量谱', 'dtype': 'float32', 'seed': 1, 'params': {'batch': 1, 'Nx': 2, 'Ny': 2, 'Nz': 1, 'norm': 'backward', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'ones'}}, {'id': '03', 'name': '非2的幂单轴', 'dtype': 'float32', 'seed': 2, 'params': {'batch': 1, 'Nx': 135, 'Ny': 1, 'Nz': 1, 'norm': 'ortho', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '04', 'name': '三轴非2的幂', 'dtype': 'float32', 'seed': 3, 'params': {'batch': 1, 'Nx': 96, 'Ny': 135, 'Nz': 243, 'norm': 'backward', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '05', 'name': '256立方性能', 'dtype': 'float32', 'seed': 4, 'params': {'batch': 8, 'Nx': 256, 'Ny': 256, 'Nz': 256, 'norm': 'backward', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '06', 'name': 'ortho归一化', 'dtype': 'float32', 'seed': 5, 'params': {'batch': 2, 'Nx': 8, 'Ny': 8, 'Nz': 8, 'norm': 'ortho', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '07', 'name': '双轴子集', 'dtype': 'float32', 'seed': 6, 'params': {'batch': 2, 'Nx': 4, 'Ny': 6, 'Nz': 8, 'norm': 'backward', 'inverse': False, 'axes': [
    1,
    2
], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '08', 'name': '逆变换往返', 'dtype': 'float32', 'seed': 7, 'params': {'batch': 4, 'Nx': 8, 'Ny': 8, 'Nz': 8, 'norm': 'backward', 'inverse': True, 'axes': [
    1,
    2,
    3
], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '09', 'name': '极小幅面', 'dtype': 'float32', 'seed': 8, 'params': {'batch': 1, 'Nx': 4, 'Ny': 4, 'Nz': 4, 'norm': 'backward', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '10', 'name': '单轴长度为1', 'dtype': 'float32', 'seed': 9, 'params': {'batch': 1, 'Nx': 1, 'Ny': 8, 'Nz': 8, 'norm': 'backward', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '11', 'name': '单脉冲', 'dtype': 'float32', 'seed': 10, 'params': {'batch': 1, 'Nx': 8, 'Ny': 8, 'Nz': 8, 'norm': 'ortho', 'inverse': False, 'axes': [
    1,
    2,
    3
], 'x_mode': 'impulse'}}, {'id': '12', 'name': 'ortho幅值对比', 'dtype': 'float32', 'seed': 11, 'params': {'batch': 2, 'Nx': 4, 'Ny': 4, 'Nz': 4, 'norm': 'ortho', 'inverse': False, 'axes': [1, 2, 3], 'x_mode': 'random', 'l2_norm': 10.0}}, {'id': '13', 'name': '小幅输入', 'dtype': 'float32', 'seed': 12, 'params': {'batch': 2, 'Nx': 8, 'Ny': 8, 'Nz': 8, 'norm': 'backward', 'inverse': False, 'axes': [1, 2, 3], 'x_mode': 'uniform', 'amp': 0.0001}}, {'id': '14', 'name': '大幅输入', 'dtype': 'float32', 'seed': 13, 'params': {'batch': 2, 'Nx': 135, 'Ny': 1, 'Nz': 1, 'norm': 'backward', 'inverse': False, 'axes': [1, 2, 3], 'x_mode': 'uniform', 'amp': 1000.0}}, {'id': '15', 'name': '真实长度135', 'dtype': 'float32', 'seed': 0, 'params': {'batch': 2, 'Nx': 135, 'Ny': 1, 'Nz': 1, 'norm': 'backward', 'inverse': False, 'axes': [1, 2, 3], 'x_mode': 'random', 'l2_norm': 10.0}}]
PERF_CASES = {'05'}


def _case(cid):
    for case in CASES:
        if case['id'] == cid:
            return case
    raise KeyError('unknown case id: %s' % cid)


def build_case(cid):
    case = _case(cid)
    pr = case['params']
    rng = np.random.default_rng(case['seed'])
    (batch, Nx, Ny, Nz) = (pr['batch'], pr['Nx'], pr['Ny'], pr['Nz'])
    x = np.zeros((batch, Nx, Ny, Nz, 2), np.float32)
    mode = pr['x_mode']
    if mode == 'ones':
        x[..., 0] = 1.0
    elif mode == 'given':
        x[0, :, 0, 0, 0] = np.asarray(pr['real_values'], np.float32)
    elif mode == 'impulse':
        x[0, 0, 0, 0, 0] = 1.0
    elif mode == 'random':
        for i in range(batch):
            x[i, ..., 0] = rng.standard_normal((Nx, Ny, Nz), dtype=np.float32)
            x[i, ..., 1] = rng.standard_normal((Nx, Ny, Nz), dtype=np.float32)
        x *= np.float32(pr['l2_norm'] / max(float(np.linalg.norm(x)), 1e-12))
    elif mode == 'uniform':
        amp = np.float32(pr['amp'])
        for i in range(batch):
            x[i, ..., 0] = rng.uniform(-amp, amp, size=(Nx, Ny, Nz))
            x[i, ..., 1] = rng.uniform(-amp, amp, size=(Nx, Ny, Nz))
    else:
        raise ValueError('unknown x_mode: %s' % mode)
    return ({'x': x}, {
        'inverse': pr['inverse'],
        'norm': pr['norm'],
        'axes': pr['axes']
    })


def fft3d_batch(x, inverse=False, norm='backward', axes=(1, 2, 3)):
    xc = x[..., 0] + 1j * x[..., 1]
    fn = np.fft.ifftn if inverse else np.fft.fftn
    nm = 'ortho' if norm == 'ortho' else 'backward'
    xc = fn(xc, axes=axes, norm=nm)
    return np.stack([xc.real, xc.imag], axis=-1).astype(np.float32)


def run(cid):
    (inputs, attrs) = build_case(cid)
    y = fft3d_batch(
        inputs['x'],
        inverse=attrs['inverse'],
        norm=attrs['norm'],
        axes=tuple(attrs['axes'])
    )
    return {'y': y}


def _selftest():
    for case in CASES:
        cid = case['id']
        (inputs, attrs) = build_case(cid)
        x = inputs['x']
        (batch, Nx, Ny, Nz, _) = x.shape
        assert x.shape == (batch, Nx, Ny, Nz, 2), (cid, x.shape)
        assert x.dtype == np.float32, (cid, x.dtype)
        points = batch * Nx * Ny * Nz
        head = '[%s] %-10s batch=%d N=(%d,%d,%d) axes=%s inverse=%s norm=%s 复数点=%d 输入=%.2f MB' % (
            cid,
            case['name'],
            batch,
            Nx,
            Ny,
            Nz,
            tuple(attrs['axes']),
            attrs['inverse'],
            attrs['norm'],
            points,
            x.nbytes / 2.0 ** 20
        )
        if cid in PERF_CASES:
            print(head + '  （档 B 性能用例：只构造输入，不执行基准）')
            continue
        t0 = time.perf_counter()
        y = run(cid)['y']
        dt = (time.perf_counter() - t0) * 1000.0
        assert y.shape == x.shape, (cid, y.shape)
        assert y.dtype == np.float32, (cid, y.dtype)
        print(head + '  用时=%.1f ms' % dt)
    print('selftest OK：15 条用例构造完成，形状/dtype 与题面 3.6 一致')
    return 0


def impl(x, inverse, norm, axes):
    return fft3d_batch(x, inverse, norm, axes)
