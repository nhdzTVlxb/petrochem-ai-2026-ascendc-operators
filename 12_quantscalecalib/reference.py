import sys
import time
import warnings
import numpy as np
CASES = [{'id': '01', 'name': '基本对称量化', 'dtype': 'float32', 'params': {'shape': [
    4,
    2,
    8
], 'mode': 0, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'basic'}, 'seed': 0}, {'id': '02', 'name': '摊平顺序无关', 'dtype': 'float32', 'params': {'shape_a': [
    8,
    2,
    8
], 'shape_b': [
    4,
    4,
    8
], 'mode': 0, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'layout_pair'}, 'seed': 1}, {'id': '03', 'name': '非对称量化', 'dtype': 'float32', 'params': {'shape': [
    16,
    4
], 'mode': 1, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'positive'}, 'seed': 2}, {'id': '04', 'name': 'NaN 元素', 'dtype': 'float32', 'params': {'shape': [
    64,
    16
], 'mode': 0, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'nan_frac': 0.1, 'gen': 'nan'}, 'seed': 3}, {'id': '05', 'name': '全 NaN 通道', 'dtype': 'float32', 'params': {'shape': [
    32,
    4
], 'mode': 1, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'nan_channel': 2, 'gen': 'all_nan_channel'}, 'seed': 4}, {'id': '06', 'name': '零点夹取', 'dtype': 'float32', 'params': {'shape': [
    16,
    4
], 'mode': 1, 'qmin': -8, 'qmax': 7, 'percentile': 99.99, 'gen': 'negative'}, 'seed': 5}, {'id': '07', 'name': '分位数裁剪', 'dtype': 'float32', 'params': {'shape': [
    2048,
    4
], 'mode': 2, 'qmin': -128, 'qmax': 127, 'percentile': 99.5, 'outlier_frac': 0.005, 'gen': 'outlier'}, 'seed': 6}, {'id': '08', 'name': '幂次缩放', 'dtype': 'float32', 'params': {'shape': [
    128,
    16
], 'mode': 3, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'normal'}, 'seed': 7}, {'id': '09', 'name': '常数通道', 'dtype': 'float32', 'params': {'shape': [
    16,
    4
], 'mode': 1, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'const_channel': 1, 'const_value': 2.5, 'gen': 'const_channel'}, 'seed': 8}, {'id': '10', 'name': '极窄与全零', 'dtype': 'float32', 'params': {'shape': [
    64,
    2
], 'mode': 0, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'tiny_channel': 0, 'tiny_abs': 1e-06, 'zero_channel': 1, 'gen': 'tiny_zero'}, 'seed': 9}, {'id': '11', 'name': '五成双舍入', 'dtype': 'float32', 'params': {'shape': [
    4,
    1
], 'mode': 0, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'tie', 'values': [12.7, 0.05, 0.15, 0.25]}, 'seed': 10}, {'id': '12', 'name': '饱和截断', 'dtype': 'float32', 'params': {'shape': [16, 1], 'mode': 0, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'saturate', 'extreme': 1000000.0}, 'seed': 11}, {'id': '13', 'name': '大通道数', 'dtype': 'float32', 'params': {'shape': [64, 4096], 'mode': 0, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'many_channels'}, 'seed': 12}, {'id': '14', 'name': '四模式一致性', 'dtype': 'float32', 'params': {'shape': [256, 8], 'mode': 0, 'modes': [0, 1, 2, 3], 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'multi_mode'}, 'seed': 13}, {'id': '15', 'name': '极限规模', 'dtype': 'float32', 'params': {'shape': [8192, 8192], 'mode': 0, 'qmin': -128, 'qmax': 127, 'percentile': 99.99, 'gen': 'huge'}, 'seed': 14}]
PERF_CASE_ID = None
_CASE_BY_ID = {case['id']: case for case in CASES}


def quant_scale_calib(x, mode=0, qmin=-128, qmax=127, percentile=99.99):
    x = np.asarray(x)
    C = x.shape[-1]
    flat = x.reshape(-1, C)
    scale = np.ones(C, np.float32)
    zp = np.zeros(C, np.int32)
    q = np.zeros(x.shape, np.int8)
    span = float(qmax - qmin)
    for c in range(C):
        v = flat[:, c]
        v = v[~np.isnan(v)]
        if v.size == 0:
            continue
        (lo, hi) = (float(np.min(v)), float(np.max(v)))
        if mode == 1:
            if lo > 0.0:
                (s, z) = (hi / span, qmin)
            elif hi < 0.0:
                (s, z) = (abs(lo) / span, qmax)
            else:
                s = (hi - lo) / span
                z = int(np.round(qmin - lo / s)) if s > 0.0 else qmin
            if s <= 0.0:
                s = 1.0
            scale[c] = np.float32(s)
            zp[c] = np.int32(min(max(z, qmin), qmax))
        else:
            if mode == 2:
                p_lo = np.percentile(v, 100.0 - percentile)
                p_hi = np.percentile(v, percentile)
                r = max(abs(float(p_lo)), abs(float(p_hi)))
            else:
                r = max(abs(lo), abs(hi))
            s = r / qmax if r > 0.0 else 1.0
            if mode == 3:
                s = float(np.exp2(np.round(np.log2(s))))
                while s * qmax < r:
                    s *= 2.0
            scale[c] = np.float32(s)
            zp[c] = 0
        x32 = x[..., c].astype(np.float32)
        code = np.clip(np.round(x32 / scale[c]) + zp[c], qmin, qmax)
        q[..., c] = np.nan_to_num(code, nan=0.0).astype(np.int8)
    return (scale, zp, q)


def _channel_scale(x, mode, qmin, qmax, percentile):
    C = x.shape[-1]
    flat = x.reshape(-1, C)
    span = float(qmax - qmin)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo = np.nanmin(flat, axis=0).astype(np.float64)
        hi = np.nanmax(flat, axis=0).astype(np.float64)
        if mode == 1:
            s = np.where(lo > 0.0, hi / span, np.where(
                hi < 0.0,
                -lo / span,
                (hi - lo) / span
            ))
        else:
            if mode == 2:
                (
                    p_lo,
                    p_hi
                ) = np.nanpercentile(flat, [
                    100.0 - percentile,
                    percentile
                ], axis=0)
                r = np.maximum(np.abs(p_lo), np.abs(p_hi))
            else:
                r = np.maximum(np.abs(lo), np.abs(hi))
            s = np.where(r > 0.0, r / float(qmax), 1.0)
            if mode == 3:
                s = np.exp2(np.round(np.log2(s)))
                for _ in range(64):
                    need = s * qmax < r
                    if not need.any():
                        break
                    s = np.where(need, s * 2.0, s)
    s = np.where(np.isfinite(s) & (s > 0.0), s, 1.0)
    return s.astype(np.float32)


def _fix_ties(x, mode, qmin, qmax, percentile, rows=512):
    C = x.shape[-1]
    flat = x.reshape(-1, C)
    for _ in range(6):
        s = _channel_scale(x, mode, qmin, qmax, percentile)
        hits = 0
        for start in range(0, flat.shape[0], rows):
            blk = flat[start:start + rows]
            r = blk / s
            frac = r - np.floor(r)
            bad = np.abs(frac - 0.5) < 0.0001
            if bad.any():
                hits += int(np.count_nonzero(bad))
                step = np.broadcast_to(s, blk.shape)[bad]
                delta = np.where(
                    frac[bad] >= 0.5,
                    -1.0,
                    1.0
                ).astype(np.float32)
                blk[bad] = blk[bad] + delta * np.float32(0.0004) * step
        if hits == 0:
            break
    return x


def build_case(cid):
    case = _CASE_BY_ID[cid]
    p = case['params']
    rng = np.random.default_rng(case['seed'])
    gen = p['gen']
    (mode, qmin, qmax) = (int(p['mode']), int(p['qmin']), int(p['qmax']))
    pct = float(p['percentile'])
    if gen == 'layout_pair':
        base = rng.standard_normal(
            int(np.prod(p['shape_a'])),
            dtype=np.float32
        )
        x_a = base.reshape(tuple(p['shape_a'])).copy()
        x_b = base.reshape(tuple(p['shape_b'])).copy()
        inputs = {'x_a': x_a, 'x_b': x_b}
    else:
        shape = tuple(p['shape'])
        if gen == 'basic':
            x = rng.standard_normal(shape, dtype=np.float32)
        elif gen == 'positive':
            x = np.abs(rng.normal(2.0, 0.5, size=shape)).astype(np.float32)
        elif gen == 'negative':
            x = (-np.abs(rng.normal(2.0, 0.5, size=shape))).astype(np.float32)
        elif gen == 'nan':
            x = rng.standard_normal(shape, dtype=np.float32)
            x[rng.random(shape) < float(p['nan_frac'])] = np.nan
        elif gen == 'all_nan_channel':
            x = rng.standard_normal(shape, dtype=np.float32)
            x[:, int(p['nan_channel'])] = np.nan
        elif gen == 'outlier':
            x = rng.standard_normal(shape, dtype=np.float32)
            flat = x.reshape(-1)
            k = max(1, int(round(float(p['outlier_frac']) * flat.size)))
            idx = rng.choice(flat.size, size=k, replace=False)
            flat[idx] = np.where(rng.random(k) < 0.5, -8.0, 8.0)
        elif gen == 'const_channel':
            x = rng.standard_normal(shape, dtype=np.float32)
            x[:, int(p['const_channel'])] = np.float32(p['const_value'])
        elif gen == 'tiny_zero':
            x = rng.standard_normal(shape, dtype=np.float32)
            lim = float(p['tiny_abs'])
            x[
                :,
                int(p['tiny_channel'])
            ] = rng.uniform(-lim, lim, size=shape[0]).astype(np.float32)
            x[:, int(p['zero_channel'])] = 0.0
        elif gen == 'tie':
            x = np.array(p['values'], np.float32).reshape(shape)
        elif gen == 'saturate':
            x = rng.normal(0.0, 10.0, size=shape).astype(np.float32)
            x[0, 0] = np.float32(p['extreme'])
            x[1, 0] = np.float32(-p['extreme'])
        else:
            x = rng.standard_normal(shape, dtype=np.float32)
        inputs = {'x': x}
    attrs = {'mode': mode, 'qmin': qmin, 'qmax': qmax, 'percentile': pct}
    if gen != 'tie':
        for key in list(inputs):
            inputs[key] = _fix_ties(inputs[key], mode, qmin, qmax, pct)
    return (inputs, attrs)


def run(cid):
    (inputs, attrs) = build_case(cid)
    p = _CASE_BY_ID[cid]['params']
    gen = p['gen']
    common = dict(
        qmin=attrs['qmin'],
        qmax=attrs['qmax'],
        percentile=attrs['percentile']
    )
    if gen == 'layout_pair':
        out = {}
        for key in ('a', 'b'):
            (
                scale,
                zp,
                q
            ) = quant_scale_calib(
                inputs['x_' + key],
                mode=attrs['mode'],
                **common
            )
            (
                out[key + '_scale'],
                out[key + '_zp'],
                out[key + '_q']
            ) = (scale, zp, q)
        return out
    if gen == 'multi_mode':
        out = {}
        for md in p['modes']:
            (
                scale,
                zp,
                q
            ) = quant_scale_calib(inputs['x'], mode=int(md), **common)
            suf = 'm%d_' % md
            (
                out[suf + 'scale'],
                out[suf + 'zp'],
                out[suf + 'q']
            ) = (scale, zp, q)
        return out
    (
        scale,
        zp,
        q
    ) = quant_scale_calib(inputs['x'], mode=attrs['mode'], **common)
    return {'scale': scale, 'zp': zp, 'q': q}


def _check(out, prefix, xshape, cid):
    (
        scale,
        zp,
        q
    ) = (out[prefix + 'scale'], out[prefix + 'zp'], out[prefix + 'q'])
    assert scale.shape == (xshape[-1],), (cid, prefix, 'scale', scale.shape)
    assert scale.dtype == np.float32, (cid, prefix, 'scale', scale.dtype)
    assert zp.shape == (xshape[-1],), (cid, prefix, 'zp', zp.shape)
    assert zp.dtype == np.int32, (cid, prefix, 'zp', zp.dtype)
    assert q.shape == xshape, (cid, prefix, 'q', q.shape)
    assert q.dtype == np.int8, (cid, prefix, 'q', q.dtype)


def _selftest():
    for case in CASES:
        cid = case['id']
        p = case['params']
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        if p['gen'] == 'layout_pair':
            checks = [('a_', inputs['x_a'].shape), ('b_', inputs['x_b'].shape)]
            x0 = inputs['x_a']
        elif p['gen'] == 'multi_mode':
            checks = [('m%d_' % md, inputs['x'].shape) for md in p['modes']]
            x0 = inputs['x']
        else:
            checks = [('', inputs['x'].shape)]
            x0 = inputs['x']
        for x in inputs.values():
            assert x.dtype == np.float32, (cid, x.dtype)
        if cid == PERF_CASE_ID:
            print('[%s] %s x%s 元素=%d 性能用例：仅构造输入，不执行基准计算' % (
                cid,
                case['name'],
                x0.shape,
                x0.size
            ))
            continue
        out = run(cid)
        for (prefix, shp) in checks:
            _check(out, prefix, shp, cid)
        ms = (time.perf_counter() - t0) * 1000
        print('[%s] %-12s x%s C=%d mode=%d 元素=%d 输出组=%d 耗时=%.1f ms' % (
            cid,
            case['name'],
            x0.shape,
            x0.shape[-1],
            attrs['mode'],
            x0.size,
            len(checks),
            ms
        ))
        del inputs, out
    return 0


def impl(x=None, x_a=None, x_b=None, mode=0, qmin=-128, qmax=127, percentile=99.99, variant='main', modes=(
    0,
), part=0):
    common = dict(qmin=qmin, qmax=qmax, percentile=percentile)
    if variant == 'layout_pair':
        return quant_scale_calib(
            x_a if int(part) == 0 else x_b,
            mode=mode,
            **common
        )
    if variant == 'multi_mode':
        return quant_scale_calib(x, mode=int(modes[int(part)]), **common)
    return quant_scale_calib(x, mode=mode, **common)
