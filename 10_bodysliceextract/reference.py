import sys
import time
import numpy as np
CASES = [{'id': '01', 'name': '常规切片', 'dtype': 'float32', 'params': {'B': 1, 'D': [
    10,
    10,
    10
], 'starts': [[
    2,
    3,
    4
]], 'sizes': [[
    4,
    4,
    4
]], 'steps': [[
    1,
    1,
    1
]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'ones'}, 'seed': 0}, {'id': '02', 'name': '负索引', 'dtype': 'float32', 'params': {'B': 1, 'D': [
    10,
    10,
    10
], 'starts': [[
    -2,
    0,
    0
]], 'sizes': [[
    2,
    1,
    1
]], 'steps': [[
    1,
    1,
    1
]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'ones'}, 'seed': 1}, {'id': '03', 'name': '负步长', 'dtype': 'float32', 'params': {'B': 1, 'D': [
    10,
    10,
    10
], 'starts': [[
    9,
    0,
    0
]], 'sizes': [[
    3,
    1,
    1
]], 'steps': [[
    -1,
    1,
    1
]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'arange'}, 'seed': 2}, {'id': '04', 'name': 'crop 越界截断', 'dtype': 'float32', 'params': {'B': 1, 'D': [10, 10, 10], 'starts': [[7, 0, 0]], 'sizes': [[5, 2, 2]], 'steps': [[1, 1, 1]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 3}, {'id': '05', 'name': 'pad 越界填充', 'dtype': 'float32', 'params': {'B': 1, 'D': [10, 10, 10], 'starts': [[8, 0, 0]], 'sizes': [[4, 1, 1]], 'steps': [[1, 1, 1]], 'mode': 'pad', 'pad_value': -1.0, 'gen': 'ones'}, 'seed': 4}, {'id': '06', 'name': 'sizes 含 0', 'dtype': 'float32', 'params': {'B': 1, 'D': [10, 10, 10], 'starts': [[2, 3, 4]], 'sizes': [[0, 4, 4]], 'steps': [[1, 1, 1]], 'mode': 'pad', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 5}, {'id': '07', 'name': 'crop 起点整体越界', 'dtype': 'float32', 'params': {'B': 1, 'D': [10, 10, 10], 'starts': [[12, 0, 0]], 'sizes': [[4, 2, 2]], 'steps': [[1, 1, 1]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 6}, {'id': '08', 'name': '跨步取值', 'dtype': 'float32', 'params': {'B': 1, 'D': [100, 100, 100], 'starts': [[5, 5, 5]], 'sizes': [[4, 4, 4]], 'steps': [[2, 2, 2]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 7}, {'id': '09', 'name': '输入含 NaN', 'dtype': 'float32', 'params': {'B': 2, 'D': [64, 64, 64], 'starts': [[0, 0, 0], [10, 10, 10]], 'sizes': [[6, 6, 6], [6, 6, 6]], 'steps': [[1, 1, 1], [1, 1, 1]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'nan'}, 'seed': 8}, {'id': '10', 'name': '块尺寸 128³', 'dtype': 'float32', 'params': {'B': 1, 'D': [256, 256, 256], 'starts': [[64, 64, 64]], 'sizes': [[128, 128, 128]], 'steps': [[1, 1, 1]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 9}, {'id': '11', 'name': '多块连续抽取', 'dtype': 'float32', 'params': {'B': 8, 'D': [128, 128, 128], 'starts': [[0, 0, 0], [8, 8, 8], [16, 16, 16], [24, 24, 24], [32, 32, 32], [40, 40, 40], [48, 48, 48], [56, 56, 56]], 'sizes': [[64, 64, 64]] * 8, 'steps': [[1, 1, 1]] * 8, 'mode': 'crop', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 10}, {'id': '12', 'name': '半精度体数据', 'dtype': 'float16', 'params': {'B': 1, 'D': [256, 256, 256], 'starts': [[32, 32, 32]], 'sizes': [[64, 64, 64]], 'steps': [[1, 1, 1]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 11}, {'id': '13', 'name': 'pad 起点整体越界', 'dtype': 'float32', 'params': {'B': 1, 'D': [64, 64, 64], 'starts': [[100, 0, 0]], 'sizes': [[4, 4, 4]], 'steps': [[1, 1, 1]], 'mode': 'pad', 'pad_value': -1.0, 'gen': 'normal'}, 'seed': 12}, {'id': '14', 'name': '单轴变化', 'dtype': 'float32', 'params': {'B': 4, 'D': [128, 128, 128], 'starts': [[0, 0, 0], [8, 0, 0], [16, 0, 0], [24, 0, 0]], 'sizes': [[16, 128, 128]] * 4, 'steps': [[1, 1, 1]] * 4, 'mode': 'crop', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 13}, {'id': '15', 'name': 'sizes 等于 D', 'dtype': 'float32', 'params': {'B': 1, 'D': [64, 64, 64], 'starts': [[0, 0, 0]], 'sizes': [[64, 64, 64]], 'steps': [[1, 1, 1]], 'mode': 'crop', 'pad_value': 0.0, 'gen': 'normal'}, 'seed': 14}]
PERF_CASE_ID = '10'
_CASE_BY_ID = {case['id']: case for case in CASES}


def body_slice_extract(x, starts, sizes, steps, mode='pad', pad_value=0.0):
    B = x.shape[0]
    outs = []
    for b in range(B):
        (sl, fill) = ([], [])
        for d in range(3):
            D = x.shape[d + 1]
            (
                s,
                sz,
                t
            ) = (int(starts[b, d]), int(sizes[b, d]), int(steps[b, d]))
            if s < 0:
                s += D
            idx = s + np.arange(sz) * t
            if mode == 'crop':
                valid = (idx >= 0) & (idx < D)
                sl.append(idx[valid])
            else:
                fill.append((idx, sz, D))
                sl.append(np.clip(idx, 0, D - 1))
        blk = x[b][np.ix_(*sl)]
        if mode == 'pad':
            for (d, (idx, sz, D)) in enumerate(fill):
                mask = (idx < 0) | (idx >= D)
                if mask.any():
                    blk = np.moveaxis(blk, d, 0)
                    blk[np.where(mask)[0]] = pad_value
                    blk = np.moveaxis(blk, 0, d)
        outs.append(blk)
    return np.stack(outs).astype(x.dtype)


def build_case(cid):
    case = _CASE_BY_ID[cid]
    p = case['params']
    rng = np.random.default_rng(case['seed'])
    B = int(p['B'])
    D = [int(v) for v in p['D']]
    shape = (B, D[0], D[1], D[2])
    dt = np.dtype(case['dtype'])
    if p['gen'] == 'ones':
        x = np.ones(shape, dtype=dt)
    elif p['gen'] == 'arange':
        x = np.broadcast_to(np.arange(
            D[0],
            dtype=dt
        ).reshape(1, D[0], 1, 1), shape).copy()
    else:
        x = rng.standard_normal(shape, dtype=np.float32).astype(dt)
        if p['gen'] == 'nan':
            x[rng.random(shape) < 0.01] = np.nan
    inputs = {'x': x, 'starts': np.array(
        p['starts'],
        dtype=np.int32
    ), 'sizes': np.array(
        p['sizes'],
        dtype=np.int32
    ), 'steps': np.array(p['steps'], dtype=np.int32)}
    attrs = {'mode': p['mode'], 'pad_value': float(p['pad_value'])}
    return (inputs, attrs)


def run(cid):
    (inputs, attrs) = build_case(cid)
    y = body_slice_extract(
        inputs['x'],
        inputs['starts'],
        inputs['sizes'],
        inputs['steps'],
        mode=attrs['mode'],
        pad_value=attrs['pad_value']
    )
    return {'y': y}


def _crop_len(start, size, step, dim):
    s = start + dim if start < 0 else start
    idx = s + np.arange(size, dtype=np.int64) * step
    return int(np.count_nonzero((idx >= 0) & (idx < dim)))


def _expected_shape(p):
    B = int(p['B'])
    D = [int(v) for v in p['D']]
    if p['mode'] == 'pad':
        return (
            B,
            int(p['sizes'][0][0]),
            int(p['sizes'][0][1]),
            int(p['sizes'][0][2])
        )
    lens = []
    for d in range(3):
        vals = {_crop_len(
            int(p['starts'][b][d]),
            int(p['sizes'][b][d]),
            int(p['steps'][b][d]),
            D[d]
        ) for b in range(B)}
        assert len(vals) == 1, ('crop 模式下全批交集长度必须相同', d, vals)
        lens.append(vals.pop())
    return (B, lens[0], lens[1], lens[2])


def _selftest():
    for case in CASES:
        cid = case['id']
        p = case['params']
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        x = inputs['x']
        B = int(p['B'])
        assert x.shape == (B, p['D'][0], p['D'][1], p['D'][2]), (cid, x.shape)
        assert x.dtype == np.dtype(case['dtype']), (cid, x.dtype)
        for key in ('starts', 'sizes', 'steps'):
            assert inputs[key].shape == (B, 3), (cid, key, inputs[key].shape)
            assert inputs[key].dtype == np.int32, (cid, key, inputs[key].dtype)
        exp = _expected_shape(p)
        if cid == PERF_CASE_ID:
            print('[%s] %-14s x%s %s 元素=%d 性能用例：仅构造输入，不执行基准计算' % (
                cid,
                case['name'],
                x.shape,
                x.dtype,
                x.size
            ))
            del inputs, x
            continue
        y = run(cid)['y']
        assert y.shape == exp, (cid, y.shape, exp)
        assert y.dtype == x.dtype, (cid, y.dtype, x.dtype)
        ms = (time.perf_counter() - t0) * 1000
        print('[%s] %-14s x%s -> y%s %s 元素=%d->%d 耗时=%.1f ms' % (
            cid,
            case['name'],
            x.shape,
            y.shape,
            y.dtype,
            x.size,
            y.size,
            ms
        ))
        del inputs, y
    return 0


def impl(x, starts, sizes, steps, mode, pad_value):
    return body_slice_extract(x, starts, sizes, steps, mode, pad_value)
