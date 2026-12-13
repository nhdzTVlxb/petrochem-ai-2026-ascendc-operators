import time
import numpy as np
CASES = [{'id': '01', 'name': '最小规模 N=8, E=8', 'dtype': 'float32', 'seed': 0, 'params': {
    'N': 8,
    'E': 8,
    'dn': 16,
    'de': 16,
    'act': 0,
    'residual': True,
    'mode': 'random'
}}, {'id': '02', 'name': '单边 N=2, E=1（手算可核对）', 'dtype': 'float32', 'seed': 1, 'params': {
    'N': 2,
    'E': 1,
    'dn': 2,
    'de': 1,
    'act': 0,
    'residual': True,
    'mode': 'example1'
}}, {'id': '03', 'name': '常规 N=1024, E=4096', 'dtype': 'float32', 'seed': 2, 'params': {
    'N': 1024,
    'E': 4096,
    'dn': 64,
    'de': 64,
    'act': 0,
    'residual': True,
    'mode': 'random'
}}, {'id': '04', 'name': '大规模 N=131072, E=1048576（性能用例）', 'dtype': 'float32', 'seed': 3, 'params': {
    'N': 131072,
    'E': 1048576,
    'dn': 64,
    'de': 64,
    'act': 0,
    'residual': True,
    'mode': 'random'
}}, {'id': '05', 'name': '含 3 个孤立节点', 'dtype': 'float32', 'seed': 4, 'params': {
    'N': 64,
    'E': 128,
    'dn': 32,
    'de': 32,
    'act': 0,
    'residual': True,
    'mode': 'isolated3'
}}, {'id': '06', 'name': '含自环 i→i', 'dtype': 'float32', 'seed': 5, 'params': {
    'N': 32,
    'E': 64,
    'dn': 16,
    'de': 16,
    'act': 0,
    'residual': True,
    'mode': 'self_loop'
}}, {'id': '07', 'name': '同一对节点重复边', 'dtype': 'float32', 'seed': 6, 'params': {
    'N': 16,
    'E': 32,
    'dn': 16,
    'de': 16,
    'act': 0,
    'residual': True,
    'mode': 'dup_edge'
}}, {'id': '08', 'name': '单节点高入度 N=2, E=10000', 'dtype': 'float32', 'seed': 7, 'params': {
    'N': 2,
    'E': 10000,
    'dn': 32,
    'de': 32,
    'act': 0,
    'residual': True,
    'mode': 'high_indegree'
}}, {'id': '09', 'name': '特征维度不等且非 8 整倍数 dn=36, de=20', 'dtype': 'float32', 'seed': 8, 'params': {
    'N': 64,
    'E': 256,
    'dn': 36,
    'de': 20,
    'act': 0,
    'residual': True,
    'mode': 'random'
}}, {'id': '10', 'name': 'act=1（tanh）', 'dtype': 'float32', 'seed': 9, 'params': {
    'N': 64,
    'E': 256,
    'dn': 32,
    'de': 32,
    'act': 1,
    'residual': True,
    'mode': 'random'
}}, {'id': '11', 'name': 'residual=false（仅输出增量）', 'dtype': 'float32', 'seed': 10, 'params': {
    'N': 64,
    'E': 256,
    'dn': 32,
    'de': 32,
    'act': 0,
    'residual': False,
    'mode': 'random'
}}, {'id': '12', 'name': '高入度且边序打乱', 'dtype': 'float32', 'seed': 11, 'params': {
    'N': 32,
    'E': 2048,
    'dn': 16,
    'de': 16,
    'act': 0,
    'residual': True,
    'mode': 'high_indegree'
}}, {'id': '13', 'name': '特征含负值与零', 'dtype': 'float32', 'seed': 12, 'params': {'N': 64, 'E': 256, 'dn': 32, 'de': 32, 'act': 0, 'residual': True, 'mode': 'signed'}}, {'id': '14', 'name': '边索引取 N−1 与 0', 'dtype': 'int32', 'seed': 13, 'params': {'N': 32, 'E': 64, 'dn': 16, 'de': 16, 'act': 0, 'residual': True, 'mode': 'boundary_index'}}, {'id': '15', 'name': '权重较大（1e2 量级）', 'dtype': 'float32', 'seed': 14, 'params': {'N': 256, 'E': 1024, 'dn': 64, 'de': 64, 'act': 0, 'residual': True, 'mode': 'big_weight'}}]


def build_case(cid):
    case = CASES[int(cid) - 1]
    p = case['params']
    rng = np.random.default_rng(case['seed'])
    (N, E) = (int(p['N']), int(p['E']))
    (dn, de) = (int(p['dn']), int(p['de']))
    mode = p['mode']
    act = int(p['act'])
    residual = bool(p['residual'])
    if mode == 'example1':
        node = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        edge_index = np.array([[0], [1]], dtype=np.int32)
        edge_attr = np.array([[0.5]], dtype=np.float32)
        We = np.ones((2 * dn + de, de), dtype=np.float32)
        be = np.zeros(de, dtype=np.float32)
        Wn = np.ones((dn + de, dn), dtype=np.float32)
        bn = np.zeros(dn, dtype=np.float32)
        return ({
            'node': node,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'We': We,
            'be': be,
            'Wn': Wn,
            'bn': bn
        }, {'act': act, 'residual': residual})
    node = rng.uniform(-1.0, 1.0, (N, dn)).astype(np.float32)
    edge_attr = rng.uniform(-1.0, 1.0, (E, de)).astype(np.float32)
    src = rng.integers(0, N, E).astype(np.int32)
    dst = rng.integers(0, N, E).astype(np.int32)
    se = 0.5 / np.sqrt(2 * dn + de)
    sn = 0.5 / np.sqrt(dn + de)
    We = rng.uniform(-se, se, (2 * dn + de, de)).astype(np.float32)
    be = np.zeros(de, dtype=np.float32)
    Wn = rng.uniform(-sn, sn, (dn + de, dn)).astype(np.float32)
    bn = np.zeros(dn, dtype=np.float32)
    if mode == 'isolated3':
        dst = rng.integers(0, N - 3, E).astype(np.int32)
        dst[:N - 3] = np.arange(N - 3, dtype=np.int32)
    elif mode == 'self_loop':
        idx = rng.choice(E, size=max(1, E // 8), replace=False)
        dst[idx] = src[idx]
    elif mode == 'dup_edge':
        node[:] = 0.0
        node[0, 0] = 1.0
        node[1, 1] = 2.0
        edge_attr[:] = rng.uniform(0.1, 1.0, (E, de)).astype(np.float32)
        edge_attr[0, :] = 0.5
        edge_attr[1, :] = 1.5
        (src[0], dst[0]) = (0, 1)
        (src[1], dst[1]) = (0, 1)
        We = np.ones((2 * dn + de, de), dtype=np.float32)
        Wn = np.ones((dn + de, dn), dtype=np.float32)
    elif mode == 'high_indegree':
        dst = np.full(E, N - 1, dtype=np.int32)
        perm = rng.permutation(E)
        (src, dst) = (src[perm], dst[perm])
    elif mode == 'boundary_index':
        src[:4] = np.array([0, 0, N - 1, N - 1], dtype=np.int32)
        dst[:4] = np.array([0, N - 1, 0, N - 1], dtype=np.int32)
    elif mode == 'signed':
        node[rng.random((N, dn)) < 0.3] = 0.0
        edge_attr[rng.random((E, de)) < 0.3] = 0.0
    elif mode == 'big_weight':
        We = (rng.uniform(-1.0, 1.0, (
            2 * dn + de,
            de
        )) * 100.0).astype(np.float32)
        Wn = (rng.uniform(-1.0, 1.0, (dn + de, dn)) * 100.0).astype(np.float32)
    inputs = {'node': node, 'edge_index': np.stack([
        src,
        dst
    ]), 'edge_attr': edge_attr, 'We': We, 'be': be, 'Wn': Wn, 'bn': bn}
    attrs = {'act': act, 'residual': residual}
    return (inputs, attrs)


def edge_message_passing(
    node,
    edge_index,
    edge_attr,
    We,
    be,
    Wn,
    bn,
    act=0,
    residual=True
):
    (src, dst) = (edge_index[0], edge_index[1])
    ein = np.concatenate([node[src], node[dst], edge_attr], axis=1)
    e = ein @ We + be
    e = np.maximum(e, 0.0) if act == 0 else np.tanh(e)
    agg = np.zeros((node.shape[0], e.shape[1]), dtype=np.float32)
    np.add.at(agg, dst, e)
    hin = np.concatenate([node, agg], axis=1)
    inc = hin @ Wn + bn
    inc = np.maximum(inc, 0.0) if act == 0 else np.tanh(inc)
    out = node + inc if residual else inc
    return (out.astype(np.float32), e.astype(np.float32))


def run(cid):
    (inputs, attrs) = build_case(cid)
    (
        node_out,
        edge_out
    ) = edge_message_passing(
        inputs['node'],
        inputs['edge_index'],
        inputs['edge_attr'],
        inputs['We'],
        inputs['be'],
        inputs['Wn'],
        inputs['bn'],
        act=attrs['act'],
        residual=attrs['residual']
    )
    return {'node_out': node_out, 'edge_out': edge_out}


def _selftest():
    for case in CASES:
        cid = case['id']
        p = case['params']
        (N, E) = (int(p['N']), int(p['E']))
        (dn, de) = (int(p['dn']), int(p['de']))
        t0 = time.perf_counter()
        (inputs, attrs) = build_case(cid)
        t_build = (time.perf_counter() - t0) * 1000.0
        (
            node,
            edge_index,
            edge_attr
        ) = (inputs['node'], inputs['edge_index'], inputs['edge_attr'])
        assert node.shape == (N, dn), (cid, node.shape)
        assert node.dtype == np.float32, (cid, node.dtype)
        assert edge_index.shape == (2, E), (cid, edge_index.shape)
        assert edge_index.dtype == np.int32, (cid, edge_index.dtype)
        assert edge_attr.shape == (E, de), (cid, edge_attr.shape)
        assert edge_attr.dtype == np.float32, (cid, edge_attr.dtype)
        assert inputs['We'].shape == (
            2 * dn + de,
            de
        ), (cid, inputs['We'].shape)
        assert inputs['be'].shape == (de,), (cid, inputs['be'].shape)
        assert inputs['Wn'].shape == (dn + de, dn), (cid, inputs['Wn'].shape)
        assert inputs['bn'].shape == (dn,), (cid, inputs['bn'].shape)
        assert edge_index.min() >= 0 and edge_index.max() < N, cid
        scale = 'node%s edge_index%s edge_attr%s dn=%d de=%d act=%d residual=%s' % (
            node.shape,
            edge_index.shape,
            edge_attr.shape,
            dn,
            de,
            attrs['act'],
            attrs['residual']
        )
        if cid == '04':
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
        assert out['node_out'].shape == (N, dn), (cid, out['node_out'].shape)
        assert out['node_out'].dtype == np.float32, (
            cid,
            out['node_out'].dtype
        )
        assert out['edge_out'].shape == (E, de), (cid, out['edge_out'].shape)
        assert out['edge_out'].dtype == np.float32, (
            cid,
            out['edge_out'].dtype
        )
        print('[%s] %s | %s | 构造 %.1f ms | 基准 %.1f ms' % (
            cid,
            case['name'],
            scale,
            t_build,
            t_run
        ))
    return 0


def impl(node, edge_index, edge_attr, We, be, Wn, bn, act, residual):
    return edge_message_passing(
        node,
        edge_index,
        edge_attr,
        We,
        be,
        Wn,
        bn,
        act,
        residual
    )
