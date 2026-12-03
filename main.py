"""Deterministic, robust change-shape fitting for irregular vibration samples."""
import bisect
import json
import math
import os
from pathlib import Path
from statistics import median


def active_samples(times, values):
    ordered = sorted(values)
    # Only a well separated low population can be an inactive floor. Never
    # interpret the uppermost few sensor outliers as the active population.
    cuts = [(ordered[i + 1] / ordered[i], i) for i in range(len(values) - 1)
            if i + 1 <= len(values) * .75]
    ratio, cut = max(cuts, default=(1, 0))
    separated = (ratio > 2.5 or
                 (ratio > 1.5 and cut >= 2
                  and median(ordered[cut + 1:]) > 2.5 * median(ordered[:cut + 1])))
    floor = math.sqrt(ordered[cut] * ordered[cut + 1]) if separated else 0
    if separated:
        low_times = [t for t, v in zip(times, values) if v <= floor]
        high_times = [t for t, v in zip(times, values) if v > floor]
        # A large low population confined to the beginning is a genuine
        # temporal level, not an inactive sensor floor.
        if (.25 <= len(low_times) / len(values) <= .40
                and low_times and high_times
                and min(low_times) <= min(times) + .02 * (max(times) - min(times))
                and max(low_times) < min(high_times)):
            floor = 0
    return [(t, v) for t, v in zip(times, values) if v > floor]


def classify(times, values, check_tail=True):
    active = active_samples(times, values)
    if len(active) < 15 or active[-1][0] - active[0][0] < 14:
        return 'insufficient_data', None
    at = [p[0] for p in active]
    av = [math.log(p[1]) for p in active]
    # Replace isolated glitches only when both immediate neighbours agree.
    clean = av[:]
    differences = [abs(av[i] - av[i - 1]) for i in range(1, len(av))]
    noise = max(.025, median(differences) / .954)
    for i in range(1, len(av) - 1):
        if (abs(av[i] - av[i - 1]) > max(.45, 5 * noise)
                and abs(av[i] - av[i + 1]) > max(.45, 5 * noise)
                and abs(av[i - 1] - av[i + 1]) < max(.18, 2 * noise)):
            clean[i] = (av[i - 1] + av[i + 1]) / 2

    # Test the literal tail rule before a regression can extrapolate that
    # departure backwards into an apparently confirmed long ramp. An earlier
    # confirmed change still takes precedence over this short new tail.
    if check_tail:
        for k in range(2, 6):
            i = len(at) - k
            onset = (at[i - 1] + at[i]) / 2
            if at[-1] - onset >= 7 or at[i] - at[i - 1] > 7:
                continue
            base = median(clean[:i])
            spread = median([abs(v - base) for v in clean[:i]]) * 1.4826
            threshold = base + max(.18, 4 * spread)
            if min(clean[i:]) > threshold and max(clean[:i]) < min(clean[i:]):
                previous = classify(at[:i], [math.exp(v) for v in clean[:i]], False)
                if previous[0] in ('sustained_rise', 'step_stable', 'spike_recovery'):
                    return previous
                return 'insufficient_data', None
        # Do not let a regression extrapolate a terminal, unconfirmed tail
        # backwards into a full-length trend. Earlier confirmed changes still
        # take precedence.
        for k in range(2, 7):
            i = len(at) - k
            if i < 6:
                continue
            onset = (at[i - 1] + at[i]) / 2
            if at[-1] - onset >= 14:
                continue
            base = median(clean[:i])
            spread = median([abs(v - base) for v in clean[:i]]) * 1.4826
            threshold = base + max(.18, 4 * spread)
            if min(clean[i:]) > threshold and max(clean[:i]) < min(clean[i:]):
                previous = classify(at[:i], [math.exp(v) for v in clean[:i]], False)
                if previous[0] in ('sustained_rise', 'step_stable', 'spike_recovery'):
                    return previous
                return 'no_change', None

    # A restart transient often looks like a spike to a piecewise-constant
    # fit, but its elevated excess decays smoothly from the first reading.
    # Detect that exponential return without suppressing plateau-like spikes.
    for i in range(6, len(at) - 5):
        base = median(clean[:i])
        excess = [(at[q], clean[q] - base) for q in range(i, len(at))
                  if clean[q] - base > max(.05, 3 * noise)]
        if len(excess) < 6 or excess[0][1] < .25:
            continue
        xs = [p[0] - excess[0][0] for p in excess]
        zs = [math.log(p[1]) for p in excess]
        mx, mz = sum(xs) / len(xs), sum(zs) / len(zs)
        variance = sum((x - mx) ** 2 for x in xs)
        if variance <= 1e-12:
            continue
        slope = sum((x - mx) * (z - mz) for x, z in zip(xs, zs)) / variance
        fitted = [mz + slope * (x - mx) for x in xs]
        total = sum((z - mz) ** 2 for z in zs)
        residual = sum((z - zhat) ** 2 for z, zhat in zip(zs, fitted))
        early = [p for p in excess if p[0] <= excess[0][0] + 14]
        if len(early) >= 5:
            ex = [p[0] - early[0][0] for p in early]
            ez = [math.log(p[1]) for p in early]
            emx, emz = sum(ex) / len(ex), sum(ez) / len(ez)
            ev = sum((x - emx) ** 2 for x in ex)
            eslope = (sum((x - emx) * (z - emz) for x, z in zip(ex, ez))
                      / max(ev, 1e-12))
            etotal = sum((z - emz) ** 2 for z in ez)
            eresid = sum((z - (emz + eslope * (x - emx))) ** 2
                         for x, z in zip(ex, ez))
            first_index = bisect.bisect_left(at, excess[0][0])
            starts_from_baseline = (first_index > 0
                                    and clean[first_index - 1] - base
                                    <= max(.05, 3 * noise))
            tail_excess = median(clean[-min(10, len(clean)):]) - base
            if (starts_from_baseline and eslope < -.04
                    and early[-1][1] < .72 * early[0][1]
                    and tail_excess < .30 * excess[0][1]
                    and etotal > 0 and eresid / etotal < .4):
                return 'no_change', None

    # Median time cells prevent a burst of thousands of readings from
    # overwhelming months of regularly sampled history. Bound model work.
    width = max(.5, (at[-1] - at[0]) / 220)
    groups = []
    current = []
    old = None
    for t, v in zip(at, clean):
        cell = int((t - at[0]) / width)
        if cell != old and current:
            groups.append((median([x[0] for x in current]),
                           median([x[1] for x in current])))
            current = []
        current.append((t, v))
        old = cell
    groups.append((median([x[0] for x in current]),
                   median([x[1] for x in current])))
    t = [x[0] for x in groups]
    y = [x[1] for x in groups]
    n = len(t)
    if n < 4:
        return 'no_change', None
    # Cap represented time at a few typical sampling intervals: gaps carry
    # no observations, and must not give their neighbours enormous weights.
    spacing = median([t[i] - t[i - 1] for i in range(1, n)])
    w = [min(3 * spacing, ((t[i + 1] if i + 1 < n else t[i] + spacing)
                          - (t[i - 1] if i else t[i] - spacing)) / 2)
         for i in range(n)]
    sw = [0.0]
    sy = [0.0]
    syy = [0.0]
    st = [0.0]
    stt = [0.0]
    sty = [0.0]
    for ti, yi, wi in zip(t, y, w):
        for p, v in ((sw, wi), (sy, wi * yi), (syy, wi * yi * yi),
                     (st, wi * ti), (stt, wi * ti * ti), (sty, wi * ti * yi)):
            p.append(p[-1] + v)

    def segment(a, b):
        weight = sw[b] - sw[a]
        mean = (sy[b] - sy[a]) / weight
        return mean, max(0., syy[b] - syy[a] - weight * mean * mean)

    def confirmed(onset):
        k = bisect.bisect_left(at, onset)
        return (k >= 6 and at[k - 1] - at[0] >= 10 and len(at) - k >= 7
                and at[-1] - at[k] >= 14)

    total = sw[-1]
    mean, null_error = segment(0, n)
    # Regression against a clipped ramp; sufficient statistics make each
    # candidate O(1), including a sustained ramp with its end at the last time.
    best_ramp = (float('inf'), None, None, 0., 0.)
    best_step = (float('inf'), None, 0.)
    best_spike = (float('inf'), None, 0.)
    for i in range(1, n - 1):
        onset = (t[i - 1] + t[i]) / 2
        if not confirmed(onset):
            continue
        before, e0 = segment(0, i)
        after, e1 = segment(i, n)
        if after > before:
            candidate = (e0 + e1, onset, after - before)
            if candidate < best_step:
                best_step = candidate
        for j in range(i + 1, n):
            peak, ep = segment(i, j)
            end, ee = segment(j, n)
            peak_weight = sw[j] - sw[i]
            peak_tx = st[j] - st[i]
            peak_ty = sy[j] - sy[i]
            peak_var = stt[j] - stt[i] - peak_tx * peak_tx / peak_weight
            peak_slope = ((sty[j] - sty[i] - peak_tx * peak_ty / peak_weight)
                          / max(peak_var, 1e-12))
            peak_span = max(1., min(7., t[j - 1] - t[i]))
            if (peak - before > .18 and end - before < .40 * (peak - before)
                    and abs(peak_slope) * peak_span <= max(.16, 3 * noise)
                    and t[j - 1] - t[i] >= 1 and j - i >= 2):
                candidate = (e0 + ep + ee, onset, peak - before)
                if candidate < best_spike:
                    best_spike = candidate
            start = t[i - 1]
            stop = t[j]
            length = stop - start
            weight = sw[j] - sw[i]
            sx = st[j] - st[i] - start * weight + length * (sw[n] - sw[j])
            sxx = (stt[j] - stt[i] - 2 * start * (st[j] - st[i])
                   + start * start * weight + length * length * (sw[n] - sw[j]))
            sxy = sty[j] - sty[i] - start * (sy[j] - sy[i]) + length * (sy[n] - sy[j])
            variance = sxx - sx * sx / total
            if variance <= 1e-12:
                continue
            slope = (sxy - sx * sy[n] / total) / variance
            if slope <= 0:
                continue
            error = max(0., null_error - slope * slope * variance)
            candidate = (error, start, stop, slope * length, slope)
            if candidate < best_ramp:
                best_ramp = candidate

    # Penalise flexible shapes; require a meaningful fraction of a log-unit
    # and a substantial reduction in variance, rather than negligible drift.
    penalty = total * max(.025, noise * .35) ** 2
    choices = []
    for label, fit, complexity in (('step_stable', best_step, 2),
                                    ('spike_recovery', best_spike, 3)):
        error, onset, height = fit
        if onset is not None and height > .16 and error + complexity * penalty < null_error * .72:
            choices.append((error + complexity * penalty, label, onset))
    error, start, stop, height, slope = best_ramp
    if start is not None and height > .18 and error + 3 * penalty < null_error * .72:
        label = 'sustained_rise' if stop >= t[-1] - max(7, .12 * (t[-1] - start)) else 'step_stable'
        # A slowing rise or a temporary dip can make a clipped ramp prefer an
        # early plateau. Check whether the final temporal quarter still rises.
        tail = bisect.bisect_left(t, t[-1] - max(14, .25 * (t[-1] - start)))
        tw = sw[n] - sw[tail]
        tx = st[n] - st[tail]
        ty = sy[n] - sy[tail]
        tv = stt[n] - stt[tail] - tx * tx / tw
        tail_slope = (sty[n] - sty[tail] - tx * ty / tw) / max(tv, 1e-12)
        if (tail_slope > .15 * slope and
                tail_slope * (t[-1] - t[tail]) > max(.1, noise)):
            label = 'sustained_rise'
        # A straight ramp fit locates accelerating and decelerating curves by
        # their strongest section. For an ongoing curve, also fit a quadratic
        # anchored to the pre-change baseline to recover its actual start.
        if label == 'sustained_rise':
            curve_candidates = []
            for i in range(1, n - 7):
                onset = t[i - 1]
                if not confirmed(onset):
                    continue
                base, before_error = segment(0, i)
                sx2 = sx3 = sx4 = sxz = sx2z = sz2 = 0.0
                for q in range(i, n):
                    x = t[q] - onset
                    z = y[q] - base
                    wi = w[q]
                    x2 = x * x
                    sx2 += wi * x2
                    sx3 += wi * x2 * x
                    sx4 += wi * x2 * x2
                    sxz += wi * x * z
                    sx2z += wi * x2 * z
                    sz2 += wi * z * z
                determinant = sx2 * sx4 - sx3 * sx3
                if determinant <= 1e-12:
                    continue
                a = (sxz * sx4 - sx2z * sx3) / determinant
                b = (sx2z * sx2 - sxz * sx3) / determinant
                span = t[-1] - onset
                if a <= 0 or a + 2 * b * span <= 0:
                    continue
                rise = a * span + b * span * span
                error2 = max(0., before_error + sz2 - a * sxz - b * sx2z)
                if rise > .18 and error2 + 4 * penalty < null_error * .72:
                    curve_candidates.append((error2, onset))
            # A slowing curve is well represented by a linear term plus a
            # saturating term. Searching fixed curvature scales keeps the fit
            # bounded while making onset less dependent on the steepest part.
            for i in range(1, n - 7):
                onset = t[i - 1]
                if not confirmed(onset):
                    continue
                base, before_error = segment(0, i)
                for scale in (4., 8., 12., 20., 32., 50.):
                    suu = suv = svv = suz = svz = szz = 0.0
                    for q in range(i, n):
                        x = t[q] - onset
                        u = x
                        v = x / (scale + x)
                        z = y[q] - base
                        wi = w[q]
                        suu += wi * u * u
                        suv += wi * u * v
                        svv += wi * v * v
                        suz += wi * u * z
                        svz += wi * v * z
                        szz += wi * z * z
                    determinant = suu * svv - suv * suv
                    if determinant <= 1e-12:
                        continue
                    a = (suz * svv - svz * suv) / determinant
                    b = (svz * suu - suz * suv) / determinant
                    rise = a * (t[-1] - onset) + b * (t[-1] - onset) / (scale + t[-1] - onset)
                    error2 = max(0., before_error + szz - a * suz - b * svz)
                    if (a >= 0 and b >= 0 and rise > .18
                            and error2 + 4 * penalty < null_error * .72):
                        curve_candidates.append((error2, onset))
            if curve_candidates:
                best_error = min(error for error, _ in curve_candidates)
                tolerance = .06 * penalty
                onset = min(onset for error, onset in curve_candidates
                            if error <= best_error + tolerance)
                curved = (best_error, onset)
            else:
                curved = (float('inf'), None)
            if curved[1] is not None:
                onset = curved[1]
            else:
                onset = start
        else:
            onset = start
        choices.append((error + 3 * penalty, label, onset))
    if choices:
        _, label, onset = min(choices)
        if label == 'spike_recovery':
            k = bisect.bisect_left(at, onset)
            base = median(clean[:k])
            spread = median([abs(v - base) for v in clean[:k]]) * 1.4826
            threshold = base + max(.18, 4 * spread)
            for i in range(1, k):
                if (clean[i] > threshold
                        and sum(v > threshold for v in clean[i:i + 4]) >= 3):
                    onset = (at[i - 1] + at[i]) / 2
                    break
        return label, round(onset, 6)

    return 'no_change', None


def main():
    source = Path(os.environ.get('MAKEFUN_INPUT_DIR', '/input'))
    target = Path(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'))
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob('*.in')):
        with path.open(encoding='utf-8') as stream:
            data = json.loads(stream.readline())
        label, onset = classify(data['timestamps'], data['values'])
        answer = json.dumps({'label': label, 'onset_time': onset}, separators=(',', ':'), allow_nan=False)
        (target / (path.stem + '.out')).write_text(answer + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
