import time
import numpy as np
CASES = [{'id': '01', 'name': '基础：B=2,N=10,K=8 正交晶胞', 'dtype': 'float32', 'seed': 0, 'params': {
    'B': 2,
    'N': 10,
    'K': 8,
    'r_cut': 3.0,
    'mode': 'basic_orthogonal'
}}, {'id': '02', 'name': '常规：B=8,N=103,K=64 三斜晶胞', 'dtype': 'float32', 'seed': 1, 'params': {
    'B': 8,
    'N': 103,
    'K': 64,
    'r_cut': 5.0,
    'mode': 'triclinic'
}}, {'id': '03', 'name': '退化：N=1', 'dtype': 'float32', 'seed': 2, 'params': {
    'B': 1,
    'N': 1,
    'K': 8,
    'r_cut': 5.0,
    'mode': 'single_atom'
}}, {'id': '04', 'name': '退化：孤立原子', 'dtype': 'float32', 'seed': 3, 'params': {
    'B': 2,
    'N': 5,
    'K': 8,
    'r_cut': 5.0,
    'mode': 'isolated'
}}, {'id': '05', 'name': '常规：真实邻居数 3', 'dtype': 'float32', 'seed': 4, 'params': {
    'B': 1,
    'N': 8,
    'K': 64,
    'r_cut': 5.0,
    'mode': 'three_neighbors'
}}, {'id': '06', 'name': '常规：真实邻居数等于 K', 'dtype': 'float32', 'seed': 5, 'params': {
    'B': 1,
    'N': 9,
    'K': 8,
    'r_cut': 2.8,
    'mode': 'full_slots'
}}, {'id': '07', 'name': '截断：真实邻居数 100，K=64', 'dtype': 'float32', 'seed': 6, 'params': {
    'B': 1,
    'N': 101,
    'K': 64,
    'r_cut': 5.0,
    'mode': 'truncate'
}}, {'id': '08', 'name': '边界：d 恰等于 r_cut', 'dtype': 'float32', 'seed': 7, 'params': {
    'B': 1,
    'N': 4,
    'K': 8,
    'r_cut': 3.0,
    'mode': 'exact_rcut'
}}, {'id': '09', 'name': '边界：d = r_cut·(1−1e-4)', 'dtype': 'float32', 'seed': 8, 'params': {
    'B': 1,
    'N': 4,
    'K': 8,
    'r_cut': 5.0,
    'mode': 'near_rcut'
}}, {'id': '10', 'name': '临界晶胞：L=2·r_cut 与 60° 三斜胞', 'dtype': 'float32', 'seed': 9, 'params': {
    'B': 2,
    'N': 6,
    'K': 8,
    'r_cut': 3.0,
    'mode': 'critical_cell'
}}, {'id': '11', 'name': '分数位移落在 ±0.5 中点', 'dtype': 'float32', 'seed': 10, 'params': {
    'B': 1,
    'N': 8,
    'K': 8,
    'r_cut': 5.0,
    'mode': 'half_frac'
}}, {'id': '12', 'name': '平局：两个邻居等距', 'dtype': 'float32', 'seed': 11, 'params': {
    'B': 1,
    'N': 10,
    'K': 8,
    'r_cut': 5.0,
    'mode': 'tie'
}}, {'id': '13', 'name': '非对齐：N=7, K=1', 'dtype': 'float32', 'seed': 12, 'params': {'B': 1, 'N': 7, 'K': 1, 'r_cut': 3.0, 'mode': 'unaligned'}}, {'id': '14', 'name': '大数值：坐标达 1e3，r_cut=8.0', 'dtype': 'float32', 'seed': 13, 'params': {'B': 2, 'N': 64, 'K': 32, 'r_cut': 8.0, 'mode': 'large_coord'}}, {'id': '15', 'name': '高维：B=1, N=1e5, K=64', 'dtype': 'float32', 'seed': 14, 'params': {'B': 1, 'N': 100000, 'K': 64, 'r_cut': 5.0, 'mode': 'perf'}}]


def _diag(a, b, c):
    return np.diag(np.array([a, b, c], dtype=np.float64))


def _six_cell():
    a = 8.0
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([a * 0.5, a * np.sqrt(3.0) / 2.0, 0.0])
    a3 = np.array([a * 0.5, a / (2.0 * np.sqrt(3.0)), a * np.sqrt(2.0 / 3.0)])
    return np.stack([a1, a2, a3])


def build_case(cid):
    case = CASES[int(cid) - 1]
    p = case['params']
    rng = np.random.default_rng(case['seed'])
    (B, N, K) = (int(p['B']), int(p['N']), int(p['K']))
    r_cut = float(p['r_cut'])
    mode = p['mode']
    pos = np.zeros((B, N, 3), dtype=np.float64)
    box = np.zeros((B, 3, 3), dtype=np.float64)
    if mode == 'basic_orthogonal':
        box[0] = _diag(10.0, 10.0, 10.0)
        box[1] = _diag(9.0, 10.0, 11.0)
        pos[0] = np.array([[
            1.0,
            1.0,
            1.0
        ], [
            9.0,
            1.0,
            1.0
        ], [
            2.0,
            2.0,
            2.0
        ], [
            8.0,
            2.0,
            2.0
        ], [
            2.0,
            2.0,
            8.0
        ], [
            8.0,
            2.0,
            8.0
        ], [2.0, 8.0, 2.0], [8.0, 8.0, 2.0], [2.0, 8.0, 8.0], [8.0, 8.0, 8.0]])
        pos[1] = rng.random((N, 3)) * np.array([9.0, 10.0, 11.0])
    elif mode == 'triclinic':
        cell = np.stack([np.array([
            16.0,
            0.0,
            0.0
        ]), np.array([4.0, 16.0, 0.0]), np.array([2.5, 3.0, 16.0])])
        box[:] = cell
        g = (np.arange(5, dtype=np.float64) + 0.5) / 5.0
        grid = np.stack(np.meshgrid(
            g,
            g,
            g,
            indexing='ij'
        ), axis=-1).reshape(-1, 3)
        for b in range(B):
            sel = rng.permutation(grid.shape[0])[:N]
            pos[b] = grid[sel] @ cell
    elif mode == 'single_atom':
        box[:] = _diag(10.0, 10.0, 10.0)
        pos[:] = np.array([5.0, 5.0, 5.0])
    elif mode == 'isolated':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[
            3.0,
            3.0,
            3.0
        ], [9.0, 3.0, 3.0], [3.0, 9.0, 3.0], [3.0, 3.0, 9.0], [9.0, 9.0, 9.0]])
        pos[1] = np.array([[
            4.0,
            4.0,
            4.0
        ], [
            11.0,
            4.0,
            4.0
        ], [4.0, 11.0, 4.0], [4.0, 4.0, 11.0], [11.0, 11.0, 11.0]])
    elif mode == 'three_neighbors':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[
            10.0,
            10.0,
            10.0
        ], [
            12.0,
            10.0,
            10.0
        ], [
            10.0,
            12.0,
            10.0
        ], [
            10.0,
            10.0,
            12.0
        ], [
            2.0,
            2.0,
            2.0
        ], [2.0, 2.0, 18.0], [18.0, 18.0, 2.0], [18.0, 2.0, 18.0]])
    elif mode == 'full_slots':
        box[:] = _diag(10.0, 10.0, 10.0)
        rows = [[5.0, 5.0, 5.0]]
        for sx in (-1.5, 1.5):
            for sy in (-1.5, 1.5):
                for sz in (-1.5, 1.5):
                    rows.append([5.0 + sx, 5.0 + sy, 5.0 + sz])
        pos[0] = np.array(rows)
    elif mode == 'truncate':
        box[:] = _diag(40.0, 40.0, 40.0)
        center = np.array([20.0, 20.0, 20.0])
        pos[0, 0] = center
        k = np.arange(N - 1, dtype=np.float64)
        nn = float(N - 1)
        z = 1.0 - 2.0 * (k + 0.5) / nn
        rxy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        theta = np.pi * (3.0 - np.sqrt(5.0)) * k
        dirs = np.stack([rxy * np.cos(theta), rxy * np.sin(theta), z], axis=1)
        rad = 2.5 + 2.4 * k / (nn - 1.0)
        pos[0, 1:] = center + dirs * rad[:, None]
    elif mode == 'exact_rcut':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[
            5.0,
            5.0,
            5.0
        ], [8.0, 5.0, 5.0], [5.0, 7.0, 5.0], [15.0, 15.0, 15.0]])
    elif mode == 'near_rcut':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[
            5.0,
            5.0,
            5.0
        ], [9.9995, 5.0, 5.0], [5.0, 5.0, 0.5], [15.0, 15.0, 15.0]])
    elif mode == 'critical_cell':
        box[0] = _diag(6.0, 6.0, 6.0)
        pos[0] = np.array([[
            0.3,
            3.0,
            3.0
        ], [
            5.7,
            3.0,
            3.0
        ], [3.0, 0.3, 3.0], [3.0, 5.7, 3.0], [3.0, 3.0, 0.3], [3.0, 3.0, 5.7]])
        cell = _six_cell()
        box[1] = cell
        frac = np.array([[
            0.05,
            0.3,
            0.3
        ], [
            0.95,
            0.3,
            0.3
        ], [
            0.05,
            0.75,
            0.3
        ], [0.05, 0.3, 0.75], [0.5, 0.5, 0.5], [0.05, 0.05, 0.05]])
        pos[1] = frac @ cell
    elif mode == 'half_frac':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[
            0.0,
            0.0,
            0.0
        ], [
            10.0,
            0.0,
            0.0
        ], [
            3.0,
            0.0,
            0.0
        ], [
            0.0,
            10.0,
            0.0
        ], [
            0.0,
            0.0,
            10.0
        ], [10.0, 10.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.6, 0.0]])
    elif mode == 'tie':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[
            10.0,
            10.0,
            10.0
        ], [
            2.0,
            2.0,
            2.0
        ], [
            5.0,
            2.0,
            15.0
        ], [
            15.0,
            5.0,
            2.0
        ], [
            2.0,
            15.0,
            5.0
        ], [
            12.0,
            10.0,
            10.0
        ], [
            17.0,
            17.0,
            17.0
        ], [3.0, 17.0, 3.0], [17.0, 3.0, 17.0], [10.0, 12.0, 10.0]])
    elif mode == 'unaligned':
        box[:] = _diag(10.0, 10.0, 10.0)
        pos[0] = np.array([[
            5.0,
            5.0,
            5.0
        ], [
            7.1,
            5.0,
            5.0
        ], [
            5.0,
            7.4,
            5.0
        ], [2.3, 5.0, 5.0], [5.0, 5.0, 2.5], [8.6, 8.6, 5.0], [1.4, 1.4, 5.0]])
    elif mode == 'large_coord':
        box[:] = _diag(1000.0, 1000.0, 1000.0)
        g = (np.arange(4, dtype=np.float64) - 1.5) * 5.5
        grid = np.stack(np.meshgrid(
            g,
            g,
            g,
            indexing='ij'
        ), axis=-1).reshape(-1, 3)
        for b in range(B):
            pos[b] = 950.0 + grid + rng.normal(0.0, 0.15, size=(N, 3))
    elif mode == 'perf':
        box[:] = _diag(144.0, 144.0, 144.0)
        g = (np.arange(48, dtype=np.float64) + 0.5) * 3.0
        grid = np.stack(np.meshgrid(
            g,
            g,
            g,
            indexing='ij'
        ), axis=-1).reshape(-1, 3)
        for b in range(B):
            sel = rng.permutation(grid.shape[0])[:N]
            pos[b] = grid[sel] + rng.normal(0.0, 0.005, size=(N, 3))
    else:
        raise ValueError(mode)
    inputs = {'pos': pos.astype(np.float32), 'box': box.astype(np.float32)}
    attrs = {'r_cut': r_cut, 'K': K}
    return (inputs, attrs)
_ALL26 = [(
    ox,
    oy,
    oz
) for ox in (
    -1,
    0,
    1
) for oy in (-1, 0, 1) for oz in (-1, 0, 1) if (ox, oy, oz) != (0, 0, 0)]


def neighbor_list(pos, box, r_cut, K):
    pos64 = np.asarray(pos, dtype=np.float64)
    box64 = np.asarray(box, dtype=np.float64)
    (B, N, _) = pos64.shape
    inv = np.linalg.inv(box64)
    frac = pos64 @ inv
    idx = np.full((B, N, K), -1, np.int32)
    dist = np.full((B, N, K), np.inf, np.float32)
    num = np.zeros((B, N), np.int32)
    for b in range(B):
        f = frac[b]
        L = box64[b]
        h = 1.0 / np.linalg.norm(inv[b], axis=0)
        n = np.maximum(1, np.floor(h / r_cut).astype(np.int64))
        c = np.floor(f * n).astype(np.int64) % n
        cid = (c[:, 0] * n[1] + c[:, 1]) * n[2] + c[:, 2]
        order = np.argsort(cid, kind='stable')
        cid_s = cid[order]
        ar = np.arange(N)
        (Is, Js, Ds) = ([], [], [])
        for (ox, oy, oz) in [(0, 0, 0)] + _ALL26:
            (nx, ny, nz) = (c[:, 0] + ox, c[:, 1] + oy, c[:, 2] + oz)
            (tx, ty, tz) = (nx % n[0], ny % n[1], nz % n[2])
            tgt = (tx * n[1] + ty) * n[2] + tz
            lo = np.searchsorted(cid_s, tgt, side='left')
            hi = np.searchsorted(cid_s, tgt, side='right')
            cnt = hi - lo
            m = int(cnt.sum())
            if m == 0:
                continue
            starts = np.cumsum(cnt) - cnt
            ii = np.repeat(ar, cnt)
            jj = order[np.repeat(lo - starts, cnt) + np.arange(m)]
            shift = np.stack([
                (nx - tx) // n[0],
                (ny - ty) // n[1],
                (nz - tz) // n[2]
            ], axis=-1)
            df = f[ii] - f[jj] + shift[ii]
            df -= np.round(df)
            d2 = ((df @ L) ** 2).sum(-1)
            keep = (d2 < r_cut * r_cut) & (ii != jj)
            if keep.any():
                Is.append(ii[keep])
                Js.append(jj[keep])
                Ds.append(np.sqrt(d2[keep]))
        if not Is:
            continue
        I = np.concatenate(Is)
        J = np.concatenate(Js)
        D = np.concatenate(Ds)
        if n.min() <= 2:
            key = I.astype(np.int64) * N + J
            (_, uniq) = np.unique(key, return_index=True)
            (I, J, D) = (I[uniq], J[uniq], D[uniq])
        D32 = D.astype(np.float32)
        s = np.lexsort((J, D32, I))
        (I, J, D, D32) = (I[s], J[s], D[s], D32[s])
        start = np.searchsorted(I, ar, side='left')
        stop = np.searchsorted(I, ar, side='right')
        take = np.minimum(stop - start, K)
        rows = np.repeat(ar, take)
        cols = np.arange(int(take.sum())) - np.repeat(
            np.cumsum(take) - take,
            take
        )
        pick = np.repeat(start, take) + cols
        idx[b][rows, cols] = J[pick]
        dist[b][rows, cols] = D32[pick]
        num[b] = take
    return (idx, dist, num)


def run(cid):
    (inputs, attrs) = build_case(cid)
    (
        idx,
        dist,
        num
    ) = neighbor_list(inputs['pos'], inputs['box'], attrs['r_cut'], attrs['K'])
    return {'idx': idx, 'dist': dist, 'num': num}


def _selftest():
    for case in CASES:
        cid = case['id']
        p = case['params']
        (B, N, K) = (int(p['B']), int(p['N']), int(p['K']))
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        t_build = (time.perf_counter() - t0) * 1000.0
        (pos, box) = (inputs['pos'], inputs['box'])
        assert pos.shape == (B, N, 3), (cid, pos.shape)
        assert pos.dtype == np.float32, (cid, pos.dtype)
        assert box.shape == (B, 3, 3), (cid, box.shape)
        assert box.dtype == np.float32, (cid, box.dtype)
        scale = 'pos%s box%s r_cut=%g K=%d 槽位=%d' % (
            pos.shape,
            box.shape,
            attrs['r_cut'],
            K,
            B * N * K
        )
        if p['mode'] == 'perf':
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
        assert out['idx'].shape == (B, N, K), (cid, out['idx'].shape)
        assert out['idx'].dtype == np.int32, (cid, out['idx'].dtype)
        assert out['dist'].shape == (B, N, K), (cid, out['dist'].shape)
        assert out['dist'].dtype == np.float32, (cid, out['dist'].dtype)
        assert out['num'].shape == (B, N), (cid, out['num'].shape)
        assert out['num'].dtype == np.int32, (cid, out['num'].dtype)
        print('[%s] %s | %s | 构造 %.1f ms | 基准 %.1f ms' % (
            cid,
            case['name'],
            scale,
            t_build,
            t_run
        ))
    return 0


def impl(pos, box, r_cut, K):
    return neighbor_list(pos, box, r_cut, K)
