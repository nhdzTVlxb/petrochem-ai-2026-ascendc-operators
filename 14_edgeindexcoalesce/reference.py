import time
import numpy as np
CASES = [{'id': '01', 'name': '基本合并 K=3, d=1', 'dtype': 'int32/float32', 'seed': 0, 'params': {
    'K': 3,
    'd': 1,
    'num_nodes': 4,
    'mode': 'basic'
}}, {'id': '02', 'name': '常规 K=65536, d=16（重复率约 2）', 'dtype': 'int32/float32', 'seed': 1, 'params': {
    'K': 65536,
    'd': 16,
    'num_nodes': 1024,
    'mode': 'dup2'
}}, {'id': '03', 'name': '大规模 K=4194304, d=32（性能用例）', 'dtype': 'int32/float32', 'seed': 2, 'params': {
    'K': 4194304,
    'd': 32,
    'num_nodes': 262144,
    'mode': 'perf_mesh'
}}, {'id': '04', 'name': '全部互不相同 K=100000, d=8', 'dtype': 'int32/float32', 'seed': 3, 'params': {
    'K': 100000,
    'd': 8,
    'num_nodes': 262144,
    'mode': 'unique'
}}, {'id': '05', 'name': '输入乱序 d=4', 'dtype': 'int32/float32', 'seed': 4, 'params': {
    'K': 4096,
    'd': 4,
    'num_nodes': 256,
    'mode': 'unsorted'
}}, {'id': '06', 'name': '含自环 d=8', 'dtype': 'int32/float32', 'seed': 5, 'params': {
    'K': 4096,
    'd': 8,
    'num_nodes': 256,
    'mode': 'self_loop'
}}, {'id': '07', 'name': "全部重复 K=10000, d=8（K'=1）", 'dtype': 'int32/float32', 'seed': 6, 'params': {
    'K': 10000,
    'd': 8,
    'num_nodes': 1024,
    'mode': 'all_same'
}}, {'id': '08', 'name': 'num_nodes=1，d=8（键全相同）', 'dtype': 'int32/float32', 'seed': 7, 'params': {
    'K': 1024,
    'd': 8,
    'num_nodes': 1,
    'mode': 'all_same'
}}, {'id': '09', 'name': 'd=1 与 d=256 的维度上端 K=4096', 'dtype': 'int32/float32', 'seed': 8, 'params': {
    'K': 4096,
    'd': 256,
    'num_nodes': 512,
    'mode': 'dup2'
}}, {'id': '10', 'name': '省略 attr，K=1024（只输出索引）', 'dtype': 'int32', 'seed': 9, 'params': {
    'K': 1024,
    'num_nodes': 256,
    'mode': 'no_attr'
}}, {'id': '11', 'name': 'K=0（空输入空表输出）', 'dtype': 'int32/float32', 'seed': 10, 'params': {
    'K': 0,
    'd': 1,
    'num_nodes': 4,
    'mode': 'empty'
}}, {'id': '12', 'name': '单键出现 65535 次，d=4', 'dtype': 'int32/float32', 'seed': 11, 'params': {
    'K': 65535,
    'd': 4,
    'num_nodes': 1024,
    'mode': 'all_same'
}}, {'id': '13', 'name': 'num_nodes=1048576，d=8（32 位溢出）', 'dtype': 'int32/float32', 'seed': 12, 'params': {'K': 8192, 'd': 8, 'num_nodes': 1048576, 'mode': 'spread'}}, {'id': '14', 'name': '跨桶稀疏键 num_nodes=2^20, K=1e6, d=8', 'dtype': 'int32/float32', 'seed': 13, 'params': {'K': 1000000, 'd': 8, 'num_nodes': 1048576, 'mode': 'spread'}}, {'id': '15', 'name': '宽属性 d=256, K=65536（少量重复键）', 'dtype': 'int32/float32', 'seed': 14, 'params': {'K': 65536, 'd': 256, 'num_nodes': 1024, 'mode': 'few_dup'}}]


def _positive_attr(rng, K, d):
    return rng.uniform(0.5, 1.0, size=(K, d)).astype(np.float32)


def _unique_pairs(rng, K, num_nodes):
    src = rng.integers(0, num_nodes, K, dtype=np.int64)
    dst = rng.integers(0, num_nodes, K, dtype=np.int64)
    while True:
        key = src * num_nodes + dst
        order = np.argsort(key, kind='stable')
        dup = np.zeros(K, dtype=bool)
        dup[1:] = key[order][1:] == key[order][:-1]
        if not dup.any():
            return (src, dst)
        bad = order[dup]
        src[bad] = rng.integers(0, num_nodes, bad.size, dtype=np.int64)
        dst[bad] = rng.integers(0, num_nodes, bad.size, dtype=np.int64)


def build_case(cid):
    case = CASES[int(cid) - 1]
    p = case['params']
    rng = np.random.default_rng(case['seed'])
    K = int(p['K'])
    num_nodes = int(p['num_nodes'])
    mode = p['mode']
    d = int(p.get('d', 0))
    if mode == 'basic':
        src = np.array([0, 0, 3], dtype=np.int32)
        dst = np.array([1, 1, 2], dtype=np.int32)
        attr = np.array([[1.0], [2.0], [5.0]], dtype=np.float32)
    elif mode == 'empty':
        src = np.zeros(0, dtype=np.int32)
        dst = np.zeros(0, dtype=np.int32)
        attr = np.zeros((0, d), dtype=np.float32)
    elif mode == 'all_same':
        src = np.full(K, 7 % num_nodes, dtype=np.int32)
        dst = np.full(K, 9 % num_nodes, dtype=np.int32)
        attr = _positive_attr(rng, K, d)
    elif mode == 'no_attr':
        src = rng.integers(0, num_nodes, K, dtype=np.int32)
        dst = rng.integers(0, num_nodes, K, dtype=np.int32)
        attr = None
    elif mode in ('dup2', 'perf_mesh'):
        m = K // 2
        s = rng.integers(0, num_nodes, m, dtype=np.int32)
        t = rng.integers(0, num_nodes, m, dtype=np.int32)
        s = np.concatenate([s, s])
        t = np.concatenate([t, t])
        perm = rng.permutation(K)
        (src, dst) = (s[perm], t[perm])
        attr = _positive_attr(rng, K, d)
    elif mode == 'unique':
        (s, t) = _unique_pairs(rng, K, num_nodes)
        (src, dst) = (s.astype(np.int32), t.astype(np.int32))
        attr = _positive_attr(rng, K, d)
    elif mode == 'unsorted':
        (s, t) = _unique_pairs(rng, K, num_nodes)
        key = s * num_nodes + t
        order = np.argsort(key, kind='stable')
        (s, t) = (s[order], t[order])
        perm = rng.permutation(K)
        (src, dst) = (s[perm].astype(np.int32), t[perm].astype(np.int32))
        attr = _positive_attr(rng, K, d)
    elif mode == 'self_loop':
        src = rng.integers(0, num_nodes, K, dtype=np.int32)
        dst = rng.integers(0, num_nodes, K, dtype=np.int32)
        idx = rng.choice(K, size=max(1, K // 8), replace=False)
        dst[idx] = src[idx]
        attr = _positive_attr(rng, K, d)
    elif mode == 'spread':
        src = rng.integers(0, num_nodes, K, dtype=np.int32)
        dst = rng.integers(0, num_nodes, K, dtype=np.int32)
        src[:4] = np.array([
            num_nodes - 1,
            num_nodes - 1,
            0,
            num_nodes - 1
        ], dtype=np.int32)
        dst[:4] = np.array([
            0,
            num_nodes - 1,
            num_nodes - 1,
            1
        ], dtype=np.int32)
        attr = _positive_attr(rng, K, d)
    elif mode == 'few_dup':
        m = int(K / 1.1)
        (s, t) = _unique_pairs(rng, m, num_nodes)
        e = rng.integers(0, m, K - m, dtype=np.int64)
        s = np.concatenate([s, s[e]])
        t = np.concatenate([t, t[e]])
        perm = rng.permutation(K)
        (src, dst) = (s[perm].astype(np.int32), t[perm].astype(np.int32))
        attr = _positive_attr(rng, K, d)
    else:
        raise ValueError(mode)
    inputs = {'src': src, 'dst': dst, 'attr': attr}
    attrs = {'num_nodes': num_nodes}
    return (inputs, attrs)


def edge_index_coalesce(src, dst, attr, num_nodes):
    key = src.astype(np.int64) * num_nodes + dst.astype(np.int64)
    order = np.argsort(key, kind='stable')
    sorted_key = key[order]
    uniq_mask = np.ones_like(sorted_key, dtype=bool)
    uniq_mask[1:] = sorted_key[1:] != sorted_key[:-1]
    uniq = sorted_key[uniq_mask]
    out_src = (uniq // num_nodes).astype(np.int32)
    out_dst = (uniq % num_nodes).astype(np.int32)
    if attr is None:
        attr_sum = None
    else:
        attr_sum = np.zeros((
            uniq.shape[0],
        ) + attr.shape[1:], dtype=np.float32)
    inverse = np.searchsorted(uniq, key).astype(np.int32)
    if attr_sum is not None:
        np.add.at(attr_sum, inverse, attr)
    return (out_src, out_dst, attr_sum, inverse)


def run(cid):
    (inputs, attrs) = build_case(cid)
    (
        out_src,
        out_dst,
        out_attr,
        inverse
    ) = edge_index_coalesce(
        inputs['src'],
        inputs['dst'],
        inputs['attr'],
        attrs['num_nodes']
    )
    return {
        'out_src': out_src,
        'out_dst': out_dst,
        'out_attr': out_attr,
        'inverse': inverse
    }


def _selftest():
    for case in CASES:
        cid = case['id']
        p = case['params']
        K = int(p['K'])
        d = int(p.get('d', 0))
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        t_build = (time.perf_counter() - t0) * 1000.0
        (src, dst, attr) = (inputs['src'], inputs['dst'], inputs['attr'])
        assert src.shape == (K,), (cid, src.shape)
        assert src.dtype == np.int32, (cid, src.dtype)
        assert dst.shape == (K,), (cid, dst.shape)
        assert dst.dtype == np.int32, (cid, dst.dtype)
        if attr is not None:
            assert attr.shape == (K, d), (cid, attr.shape)
            assert attr.dtype == np.float32, (cid, attr.dtype)
        scale = 'K=%d d=%d num_nodes=%d attr=%s' % (
            K,
            d,
            attrs['num_nodes'],
            None if attr is None else attr.shape
        )
        if p['mode'] == 'perf_mesh':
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
        kp = out['out_src'].shape[0]
        assert out['out_src'].shape == (kp,), (cid, out['out_src'].shape)
        assert out['out_src'].dtype == np.int32, (cid, out['out_src'].dtype)
        assert out['out_dst'].shape == (kp,), (cid, out['out_dst'].shape)
        assert out['out_dst'].dtype == np.int32, (cid, out['out_dst'].dtype)
        assert out['inverse'].shape == (K,), (cid, out['inverse'].shape)
        assert out['inverse'].dtype == np.int32, (cid, out['inverse'].dtype)
        if attr is None:
            assert out['out_attr'] is None, cid
        else:
            assert out['out_attr'].shape == (
                kp,
                d
            ), (cid, out['out_attr'].shape)
            assert out['out_attr'].dtype == np.float32, (
                cid,
                out['out_attr'].dtype
            )
        print("[%s] %s | %s K'=%d | 构造 %.1f ms | 基准 %.1f ms" % (
            cid,
            case['name'],
            scale,
            kp,
            t_build,
            t_run
        ))
    return 0


def impl(src, dst, attr, num_nodes):
    return edge_index_coalesce(src, dst, attr, num_nodes)
