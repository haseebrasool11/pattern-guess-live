# pattern scorer - apna mobile, apna pattern, seekhne ke liye
# input: ungli ke points grid coordinates mein (0,0 upar-left dot,
# 2,2 neeche-right dot). output: sab se qareeb 5 legal patterns,
# pehla sab se acha. aik hi guess zabardasti nahi deta.
# sirf python ki apni library use hoti hai, kamzor laptop par bhi chalega.
# ye hissa synthetic (nakli) raston par test hai, asal camera ka
# result roshni aur angle par hai.
import math
import random
import time

NODES = [(x, y) for y in range(3) for x in range(3)]  # index = y*3+x


def _midpoint(a, b):
    ax, ay = NODES[a]
    bx, by = NODES[b]
    if (ax + bx) % 2 == 0 and (ay + by) % 2 == 0:
        mx, my = (ax + bx) // 2, (ay + by) // 2
        if (mx, my) not in (NODES[a], NODES[b]):
            return my * 3 + mx
    return None


def legal_patterns(min_len=4, max_len=9):
    # saare legal Android patterns: kam az kam 4 dots, koi dot do dafa
    # nahi, aur beech wala dot skip karke seedha jump allowed nahi
    out = []

    def dfs(path, used):
        if len(path) >= min_len:
            out.append(tuple(path))
        if len(path) == max_len:
            return
        for nxt in range(9):
            if nxt in used:
                continue
            mid = _midpoint(path[-1], nxt)
            if mid is not None and mid not in used:
                continue
            used.add(nxt)
            path.append(nxt)
            dfs(path, used)
            path.pop()
            used.remove(nxt)

    for start in range(9):
        dfs([start], {start})
    return out


def resample(points, n=28):
    # rastay ko n points mein badlo, har point ke darmiyan barabar faasla
    if len(points) < 2:
        return [points[0]] * n
    seg = []
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        d = math.hypot(x2 - x1, y2 - y1)
        seg.append(d)
        total += d
    if total == 0:
        return [points[0]] * n
    step = total / (n - 1)
    out = [points[0]]
    acc, i, prev = 0.0, 0, points[0]
    target = step
    while len(out) < n - 1 and i < len(seg):
        if acc + seg[i] >= target and seg[i] > 0:
            t = (target - acc) / seg[i]
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            out.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
            target += step
        else:
            acc += seg[i]
            i += 1
    out.append(points[-1])
    while len(out) < n:
        out.append(points[-1])
    return out[:n]


_PATTERNS = None
_PATTERN_PTS = {}


def _load():
    global _PATTERNS
    if _PATTERNS is None:
        _PATTERNS = legal_patterns()
    return _PATTERNS, _PATTERN_PTS


def _pattern_pts(pat):
    pts = _PATTERN_PTS.get(pat)
    if pts is None:
        pts = resample([NODES[i] for i in pat])
        _PATTERN_PTS[pat] = pts
    return pts


def smooth(points, window=7):
    # camera ke points hilte rehte hain, in ko smooth karo.
    # asal ungli ka rasta smooth hota hai.
    if len(points) < window:
        return points
    half = window // 2
    out = []
    for i in range(len(points)):
        chunk = points[max(0, i - half):i + half + 1]
        out.append((sum(p[0] for p in chunk) / len(chunk),
                    sum(p[1] for p in chunk) / len(chunk)))
    return out


def rank_patterns(trajectory, top_k=5):
    # trajectory grid coordinates mein do, wapas 5 best patterns
    # milenge, pehla sab se qareeb wala
    patterns, _ = _load()
    traj = resample(smooth(trajectory))
    # pehle chhant lo: shuru aur aakhir wala dot rastay ke shuru/aakhir
    # ke 3 sab se qareeb dots mein se hona chahiye
    def nearest3(pt):
        return {i for i, _ in sorted(
            enumerate(NODES),
            key=lambda kv: math.hypot(kv[1][0] - pt[0], kv[1][1] - pt[1]))[:3]}
    starts, ends = nearest3(traj[0]), nearest3(traj[-1])
    scored = []
    for pat in patterns:
        if pat[0] not in starts or pat[-1] not in ends:
            continue
        pts = _pattern_pts(pat)
        d = sum(math.hypot(a[0] - b[0], a[1] - b[1])
                for a, b in zip(traj, pts)) / len(traj)
        # har extra dot par chhoti si saza, warna lambay patterns
        # shor ki wajah se jeet jate hain
        scored.append((d + 0.012 * len(pat), pat))
    scored.sort()
    return [(pat, round(score, 4)) for score, pat in scored[:top_k]]


def synthetic_trajectory(pattern, noise=0.09, seed=0, points_per_seg=14):
    # test ke liye nakli rasta: pattern ke sath sath points, thora shor mila kar
    rng = random.Random(seed)
    pts = []
    for a, b in zip(pattern, pattern[1:]):
        ax, ay = NODES[a]
        bx, by = NODES[b]
        for i in range(points_per_seg):
            t = i / points_per_seg
            # dots ke paas ungli slow hoti hai, waisa hi rakha hai
            te = t * t * (3 - 2 * t)
            pts.append((ax + te * (bx - ax) + rng.gauss(0, noise),
                        ay + te * (by - ay) + rng.gauss(0, noise)))
    pts.append((NODES[pattern[-1]][0] + rng.gauss(0, noise),
                NODES[pattern[-1]][1] + rng.gauss(0, noise)))
    return pts


def self_test(trials=60, noise=0.09):
    patterns, _ = _load()
    rng = random.Random(42)
    top1 = top5 = 0
    t0 = time.time()
    for trial in range(trials):
        true = rng.choice(patterns)
        traj = synthetic_trajectory(true, noise=noise, seed=1000 + trial)
        ranked = [p for p, _ in rank_patterns(traj)]
        top1 += ranked[0] == true
        top5 += true in ranked
    dt = time.time() - t0
    print(f"Legal patterns enumerated : {len(patterns):,}")
    print(f"Synthetic trials          : {trials} (noise sigma={noise} grid units)")
    print(f"Top-1 correct             : {top1}/{trials} = {top1/trials:.0%}")
    print(f"Top-5 contains true       : {top5}/{trials} = {top5/trials:.0%}")
    print(f"Time                      : {dt:.1f}s total, {dt/trials:.2f}s per guess")
    print()
    demo = (0, 1, 2, 5, 8)
    print("Demo — true pattern 0-1-2-5-8, noisy trajectory, ranked guesses:")
    for pat, score in rank_patterns(synthetic_trajectory(demo, seed=7)):
        print(f"  {'-'.join(map(str, pat))}   score {score}")


if __name__ == "__main__":
    self_test()
