#!/usr/bin/env python3
"""CPU checks for handout 24. Standard library only; --bonus is optional."""
import argparse
import math
import random


def dot(x, y):
    if len(x) != len(y):
        raise ValueError('dot-product widths must match')
    return sum(a*b for a, b in zip(x, y))


def softmax(xs):
    peak = max(xs)
    weights = [math.exp(x-peak) for x in xs]
    total = sum(weights)
    return [w/total for w in weights]


def grouped_attention(q, k, v):
    """q=[h,a], k/v=[n,g,a]; contiguous query groups; output=[h,a]."""
    h, a = len(q), len(q[0])
    g = len(k[0])
    if h % g:
        raise ValueError('K/V head count must divide query head count')
    result = []
    for i, query in enumerate(q):
        group = i // (h // g)
        scores = [dot(query, token[group])/math.sqrt(a) for token in k]
        weights = softmax(scores)
        result.append([sum(w*token[group][j] for w, token in zip(weights, v))
                       for j in range(a)])
    return result


def matvec(matrix, vector):
    return [dot(row, vector) for row in matrix]


def transpose(matrix):
    return [list(row) for row in zip(*matrix)]


def payload(batch, layers, n, kv_heads, head_dim, element_bytes):
    return 2*batch*layers*n*kv_heads*head_dim*element_bytes


def retained(n, window, sinks=0):
    return sorted(set(range(min(sinks, n))) |
                  set(range(max(0, n-window), n)))


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10), (x, y)


def nested_close(x, y):
    if isinstance(x, (int, float)):
        close(x, y)
    else:
        assert len(x) == len(y)
        for a, b in zip(x, y):
            nested_close(a, b)


def cached_checks():
    rng = random.Random(24)
    matrix = lambda rows, cols: [[rng.uniform(-1, 1) for _ in range(cols)]
                                 for _ in range(rows)]
    # Single attention layer; distinct groups expose wrong head mappings.
    tokens = matrix(6, 4)
    wq, wk, wv = matrix(8, 4), matrix(4, 4), matrix(4, 4)
    split = lambda vector: [vector[i:i+2] for i in range(0, len(vector), 2)]
    queries = [split(matvec(wq, x)) for x in tokens]
    keys = [split(matvec(wk, x)) for x in tokens]
    values = [split(matvec(wv, x)) for x in tokens]
    full = [grouped_attention(q, keys[:t+1], values[:t+1])
            for t, q in enumerate(queries)]
    cache_k, cache_v, incremental = [], [], []
    for x in tokens:
        cache_k.append(split(matvec(wk, x)))
        cache_v.append(split(matvec(wv, x)))
        incremental.append(grouped_attention(split(matvec(wq, x)), cache_k, cache_v))
    nested_close(full, incremental)
    # Independent MHA reference expands K/V only for testing, not production.
    expanded_k = [[head for group in token for head in [group, group]] for token in keys]
    expanded_v = [[head for group in token for head in [group, group]] for token in values]
    q = queries[-1]
    reference = []
    for i in range(4):
        weights = softmax([dot(q[i], token[i])/math.sqrt(2) for token in expanded_k])
        reference.append([sum(weights[t]*expanded_v[t][i][j] for t in range(len(tokens)))
                          for j in range(2)])
    nested_close(full[-1], reference)
    wrong = []
    for i in range(4):
        group = i % 2  # A shape-valid but semantically wrong mutation.
        weights = softmax([dot(q[i], token[group])/math.sqrt(2) for token in keys])
        wrong.append([sum(w*token[group][j] for w, token in zip(weights, values))
                      for j in range(2)])
    assert any(abs(x-y) > 1e-5 for xr, yr in zip(wrong, reference) for x, y in zip(xr, yr))
    print('PASS core: full-causal/cached parity; GQA/expanded-reference parity; head-map mutation')


def latent_checks():
    # Content-only factorized attention: no claim to simulate decoupled RoPE.
    latents = [[1., -2., .5], [.3, 1., -1.], [-.5, .2, 2.]]
    uk = [[1., .2, -.3], [-.5, 2., .7]]
    uv = [[.5, -1., 2.], [1., .4, -.8]]
    query = [.7, -1.2]
    scores_direct = [dot(query, matvec(uk, z))/math.sqrt(2) for z in latents]
    absorbed_query = matvec(transpose(uk), query)
    scores_latent = [dot(absorbed_query, z)/math.sqrt(2) for z in latents]
    nested_close(scores_direct, scores_latent)
    weights = softmax(scores_direct)
    direct = [sum(w*matvec(uv, z)[j] for w, z in zip(weights, latents)) for j in range(2)]
    pooled = [sum(w*z[j] for w, z in zip(weights, latents)) for j in range(3)]
    nested_close(direct, matvec(uv, pooled))
    print('PASS core: absorbed-key scores and latent-value aggregation (content branch only)')


def accounting_checks():
    close(2*16*1024**2, 33554432)
    for t, expected in [(1, .9980506822612085), (16, 15.515151515151516)]:
        f = 2*t*1024**2
        data = 2*(1024**2+2*t*1024)
        close(f/data, expected)
    close(max(2e9/1e14, 2e9/1e12), .002)
    close(max(33554432/1e14, 2162688/1e12), .000002162688)
    assert payload(1, 32, 8192, 32, 128, 2) == 4*2**30
    assert payload(1, 32, 8192, 8, 128, 2) == 2**30
    assert payload(1, 32, 8192, 1, 128, 2) == 128*2**20
    assert 32*8192*(512+64)*2 == 288*2**20
    close((512+64)/(2*128), 2.25)
    assert payload(2, 16, 4096, 16, 64, 2) == 512*2**20
    assert payload(2, 16, 4096, 4, 64, 2) == 128*2**20
    assert payload(1, 12, 1024, 12, 64, 2) == 36*2**20
    assert retained(10, 4, 2) == [0, 1, 6, 7, 8, 9]
    for n in [1, 2, 4, 6, 10, 512, 2048, 8192]:
        for w in [1, 4, 512, 1024]:
            for s in [0, 2, 4]:
                assert len(retained(n, w, s)) == min(n, w+s)
    assert payload(1, 32, len(retained(8192, 1024, 4)), 8, 128, 2) == 128.5*2**20
    for p in [0, 10, 100]:
        for t in [0, 1, 3, 8]:
            assert sum(p+j for j in range(1, t+1)) == t*p+t*(t+1)//2
    close(.3/(1-.6), .75)
    close(.1/(1-.6), .25)
    # Explicit graph reachability, not merely restating L*(W-1).
    reachable = {20}
    for _ in range(3):
        reachable = {j for q in reachable for j in range(max(0, q-3), q+1)}
    assert min(reachable) == 11 and max(reachable) == 20
    print('PASS core: FLOPs/bytes/roofline; cache axes and units; overlap; decode sums; renormalization; local graph')


def bonus_checks():
    q = [[1., 0.], [-1., 0.]]
    k = [[[1., 0.]], [[-1., 0.]]]
    v = [[[2., 0.]], [[0., 3.]]]
    out = grouped_attention(q, k, v)
    assert abs(out[0][0]-out[1][0]) > .5
    nested_close(grouped_attention(q, k[:1], v[:1]), [[2., 0.], [2., 0.]])
    print('PASS optional bonus: MQA distinct-query behavior and one-key counterexample')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bonus', action='store_true', help='run optional MQA code checks')
    args = parser.parse_args()
    cached_checks()
    latent_checks()
    accounting_checks()
    if args.bonus:
        bonus_checks()
