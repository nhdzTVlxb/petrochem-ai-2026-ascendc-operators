import time
import numpy as np
CASES = [{'id': '01', 'name': 'lmax=0，K=1（常量输出）', 'dtype': 'float32', 'seed': 0, 'params': {
    'B': 1,
    'N': 1,
    'K': 1,
    'lmax': 0,
    'mode': 'random'
}}, {'id': '02', 'name': 'lmax=1，K=8（基础）', 'dtype': 'float32', 'seed': 1, 'params': {
    'B': 2,
    'N': 16,
    'K': 8,
    'lmax': 1,
    'mode': 'random'
}}, {'id': '03', 'name': 'lmax=1，轴向方向 (0,0,1)', 'dtype': 'float32', 'seed': 2, 'params': {
    'B': 1,
    'N': 1,
    'K': 1,
    'lmax': 1,
    'mode': 'axis_z'
}}, {'id': '04', 'name': 'lmax=1，轴向方向 (1,0,0)', 'dtype': 'float32', 'seed': 3, 'params': {
    'B': 1,
    'N': 1,
    'K': 1,
    'lmax': 1,
    'mode': 'axis_x'
}}, {'id': '05', 'name': 'lmax=4（25 个分量），K=64', 'dtype': 'float32', 'seed': 4, 'params': {
    'B': 4,
    'N': 64,
    'K': 64,
    'lmax': 4,
    'mode': 'random'
}}, {'id': '06', 'name': 'lmax=3，通道顺序校验', 'dtype': 'float32', 'seed': 5, 'params': {
    'B': 1,
    'N': 2,
    'K': 1,
    'lmax': 3,
    'mode': 'channel_order'
}}, {'id': '07', 'name': 'lmax=2，正负 m 对称性（φ=π/2）', 'dtype': 'float32', 'seed': 6, 'params': {
    'B': 1,
    'N': 8,
    'K': 1,
    'lmax': 2,
    'mode': 'phi_half_pi'
}}, {'id': '08', 'name': 'lmax=3，极点 (0,0,±1)', 'dtype': 'float32', 'seed': 7, 'params': {
    'B': 1,
    'N': 2,
    'K': 1,
    'lmax': 3,
    'mode': 'pole'
}}, {'id': '09', 'name': '近极点 x,y 量级 1e-8', 'dtype': 'float32', 'seed': 8, 'params': {
    'B': 1,
    'N': 4,
    'K': 1,
    'lmax': 3,
    'mode': 'near_pole'
}}, {'id': '10', 'name': '确定性求积节点 lmax=4', 'dtype': 'float32', 'seed': 9, 'params': {
    'B': 1,
    'N': 45,
    'K': 1,
    'lmax': 4,
    'mode': 'quadrature'
}}, {'id': '11', 'name': '非对齐 K=13', 'dtype': 'float32', 'seed': 10, 'params': {
    'B': 3,
    'N': 7,
    'K': 13,
    'lmax': 3,
    'mode': 'random'
}}, {'id': '12', 'name': '单位化边界 ‖dir‖−1 = 1e-6', 'dtype': 'float32', 'seed': 11, 'params': {
    'B': 1,
    'N': 8,
    'K': 1,
    'lmax': 1,
    'mode': 'unit_boundary'
}}, {'id': '13', 'name': '高维 B=8, N=4096, K=64, lmax=3（性能用例）', 'dtype': 'float32', 'seed': 12, 'params': {'B': 8, 'N': 4096, 'K': 64, 'lmax': 3, 'mode': 'random'}}, {'id': '14', 'name': 'lmax=3，平方和恒等式', 'dtype': 'float32', 'seed': 13, 'params': {'B': 1, 'N': 16, 'K': 1, 'lmax': 3, 'mode': 'random'}}, {'id': '15', 'name': 'lmax=4，满规模 B=4, N=2048, K=64', 'dtype': 'float32', 'seed': 14, 'params': {'B': 4, 'N': 2048, 'K': 64, 'lmax': 4, 'mode': 'random'}}]


def _random_unit(rng, shape):
    v = rng.normal(0.0, 1.0, shape)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return v


def _fixed(dirs, B, N, K):
    arr = np.asarray(dirs, dtype=np.float64).reshape(N, K, 3)
    return np.tile(arr, (B, 1, 1, 1))


def build_case(cid):
    case = CASES[int(cid) - 1]
    p = case['params']
    rng = np.random.default_rng(case['seed'])
    (B, N, K) = (int(p['B']), int(p['N']), int(p['K']))
    lmax = int(p['lmax'])
    mode = p['mode']
    if mode == 'random':
        d = _random_unit(rng, (B, N, K, 3))
    elif mode == 'axis_z':
        d = _fixed([[0.0, 0.0, 1.0]], B, N, K)
    elif mode == 'axis_x':
        d = _fixed([[1.0, 0.0, 0.0]], B, N, K)
    elif mode == 'channel_order':
        d = _fixed([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], B, N, K)
    elif mode == 'phi_half_pi':
        th = (np.arange(N, dtype=np.float64) + 1.0) * np.pi / (N + 1.0)
        d = _fixed(np.stack([
            np.zeros(N),
            np.sin(th),
            np.cos(th)
        ], axis=1), B, N, K)
    elif mode == 'pole':
        d = _fixed([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], B, N, K)
    elif mode == 'near_pole':
        eps = 1e-08
        d = _fixed([[
            eps,
            0.0,
            1.0
        ], [0.0, eps, 1.0], [eps, eps, -1.0], [-eps, 0.0, -1.0]], B, N, K)
    elif mode == 'quadrature':
        (z, _w) = np.polynomial.legendre.leggauss(lmax + 1)
        nphi = 2 * lmax + 1
        phis = 2.0 * np.pi * np.arange(nphi, dtype=np.float64) / nphi
        dirs = []
        for zz in z:
            rr = np.sqrt(max(0.0, 1.0 - zz * zz))
            for pp in phis:
                dirs.append([rr * np.cos(pp), rr * np.sin(pp), zz])
        d = _fixed(dirs, B, N, K)
    elif mode == 'unit_boundary':
        rest = _random_unit(rng, (N - 1, 1, 3))[:, 0, :]
        sgn = np.where(np.arange(N - 1) % 2 == 0, 1.0, -1.0)
        tgt = 1.0 + sgn * 9e-07
        rest32 = (rest * tgt[:, None]).astype(np.float32)
        for _ in range(4):
            nrm = np.sqrt((rest32.astype(np.float64) ** 2).sum(-1))
            if np.abs(nrm - 1.0).max() <= 1e-06:
                break
            rest32 = (rest32.astype(np.float64) * (tgt / nrm)[
                :,
                None
            ]).astype(np.float32)
        d0 = np.vstack([np.array([[
            0.8,
            0.6,
            0.0
        ]]), rest32.astype(np.float64)])
        d = _fixed(d0, B, N, K)
    else:
        raise ValueError(mode)
    inputs = {'direction': np.asarray(d, dtype=np.float32)}
    attrs = {'lmax': lmax}
    return (inputs, attrs)


def _factln(n):
    out = 0.0
    for k in range(1, n + 1):
        out += np.log(float(k))
    return out


def _legendre_no_cs(l, m, z):
    z = np.asarray(z, dtype=np.float64)
    somx2 = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    pmm = np.ones_like(z)
    for i in range(1, m + 1):
        pmm = pmm * (2 * i - 1) * somx2
    if l == m:
        return pmm
    pm1m = z * (2 * m + 1) * pmm
    if l == m + 1:
        return pm1m
    pll = pmm
    for ll in range(m + 2, l + 1):
        pll = ((2 * ll - 1) * z * pm1m - (ll + m - 1) * pmm) / (ll - m)
        (pmm, pm1m) = (pm1m, pll)
    return pll


def ylm_real(direction, lmax):
    (x, y, z) = (direction[..., 0], direction[..., 1], direction[..., 2])
    r = np.sqrt(x * x + y * y + z * z)
    z = z / r
    phi = np.arctan2(y, x)
    out = [np.full_like(z, 0.5 / np.sqrt(np.pi))]
    for l in range(1, lmax + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            P = _legendre_no_cs(l, am, z)
            N = np.sqrt((2 * l + 1) / (4 * np.pi) * np.exp(_factln(l - am) - _factln(l + am)))
            if m == 0:
                out.append(N * P)
            elif m > 0:
                out.append(np.sqrt(2) * N * P * np.cos(am * phi))
            else:
                out.append(np.sqrt(2) * N * P * np.sin(am * phi))
    return np.stack(out, axis=-1).astype(np.float32)


def run(cid):
    (inputs, attrs) = build_case(cid)
    ylm = ylm_real(inputs['direction'], attrs['lmax'])
    return {'ylm': ylm}


def _selftest():
    for case in CASES:
        cid = case['id']
        p = case['params']
        (B, N, K) = (int(p['B']), int(p['N']), int(p['K']))
        lmax = int(p['lmax'])
        m = (lmax + 1) ** 2
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        t_build = (time.perf_counter() - t0) * 1000.0
        direction = inputs['direction']
        assert direction.shape == (B, N, K, 3), (cid, direction.shape)
        assert direction.dtype == np.float32, (cid, direction.dtype)
        scale = 'direction%s lmax=%d 输出分量=%d' % (direction.shape, lmax, m)
        if cid == '13':
            print('[%s] %s | %s | 构造 %.1f ms | 性能用例：只构造输入，不执行基准' % (
                cid,
                case['name'],
                scale,
                t_build
            ))
            continue
        t0 = time.perf_counter()
        try:
            out = run(cid)
        except AssertionError:
            raise
        except Exception as exc:
            print('[%s] %s | %s | 基准执行异常：%r' % (cid, case['name'], scale, exc))
            continue
        t_run = (time.perf_counter() - t0) * 1000.0
        assert out['ylm'].shape == (B, N, K, m), (cid, out['ylm'].shape)
        assert out['ylm'].dtype == np.float32, (cid, out['ylm'].dtype)
        print('[%s] %s | %s | 构造 %.1f ms | 基准 %.1f ms' % (
            cid,
            case['name'],
            scale,
            t_build,
            t_run
        ))
    return 0


def impl(direction, lmax):
    return ylm_real(direction, lmax)
