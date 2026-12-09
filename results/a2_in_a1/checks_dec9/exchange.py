"""What happens in a recorded 30 s bout: who approaches the target, who is hit, do the swords meet. numpy only, from the public observation in the trace."""
import sys, json, glob, numpy as np
def segdist(p1, q1, p2, q2):
    d1, d2, r = q1-p1, q2-p2, p1-p2
    a, e, f = d1@d1, d2@d2, d2@r
    c, b = d1@r, d1@d2
    den = a*e-b*b
    s = np.clip((b*f-c*e)/den, 0, 1) if den > 1e-12 else 0.
    t = (b*s+f)/e
    if t < 0: t, s = 0., np.clip(-c/a, 0, 1)
    elif t > 1: t, s = 1., np.clip((b-c)/a, 0, 1)
    return np.linalg.norm(p1+d1*s-(p2+d2*t)), s, t
def runs(mask):
    m = np.r_[False, mask, False]; d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
for f in sys.argv[1:]:
    z = np.load(f, allow_pickle=True); P = z['public']; n = len(P); t = (np.arange(n)+1)*.02
    sc = np.maximum(np.maximum.accumulate(z['score'], 0), 0)
    print('\n====', f.split('/')[-1][-40:], '| decisions', n, '| final score', sc[-1])
    o = P[:, 0]                                         # left robot's view holds both swords in one frame
    sd = np.array([segdist(o[k, 49:52], o[k, 55:58], o[k, 61:64], o[k, 67:70]) for k in range(n)])
    gap = sd[:, 0]
    print(f'sword centre lines: closer than 4 cm (touching or nearly) {(.02*(gap < .04).sum()):.1f} s in {len(runs(gap < .04))} spells; closer than 10 cm {(.02*(gap < .10).sum()):.1f} s; median gap {100*np.median(gap):.0f} cm')
    for i, side in enumerate(('left', 'right')):
        own = P[:, i]; clear = own[:, 77:80].min(1); reg = own[:, 77:80].argmin(1)
        tipv = np.linalg.norm(own[:, 58:61], axis=1)*5
        grip = own[:, 49:52]; tip = own[:, 55:58]
        print(f'-- {side}: points {sc[-1][i]} | own blade within 2 cm of an opponent ball {(.02*(clear < .02).sum()):.1f} s, within 10 cm {(.02*(clear < .10).sum()):.1f} s, farther than 30 cm {(.02*(clear > .30).sum()):.1f} s | '
              f'tip speed median {np.median(tipv):.2f} m/s, above 0.5 m/s {100*(tipv > .5).mean():.0f}% of the time, max {tipv.max():.1f} | tip forward of own base: median {np.median(tip[:,0]):.2f} m (range {tip[:,0].min():.2f} to {tip[:,0].max():.2f})')
        # approaches: blade comes inside 5 cm of a ball after having been more than 15 cm away
        far = clear > .15; app = []
        k = 0
        while k < n:
            if clear[k] < .05 and k > 0:
                j = k
                while j > 0 and clear[j] < .15: j -= 1
                e = k
                while e < n and clear[e] < .15: e += 1
                app.append((j, k, e)); k = e
            else: k += 1
        dsc = np.diff(sc[:, i], prepend=0)
        for (j, k, e) in app:
            pts = int(dsc[j:e+1].sum()); inside = (clear[j:e] <= 0).sum()*.02
            print(f'     approach {t[j]:5.2f}-{t[min(e, n-1)]:5.2f} s: closest {1000*clear[j:e].min():5.0f} mm to ball {("left","right","upper")[reg[k]]}, inside a ball {inside:.2f} s, points for it {pts}, swords closest {100*gap[j:e].min():.0f} cm, opponent tip speed (median) {np.median(np.linalg.norm(P[j:e, 1-i, 58:61], axis=1)*5):.2f} m/s')
        hit_k = np.where(dsc > 0)[0]
        print('     score changes at', [f'{t[k]:.2f}' for k in hit_k])
