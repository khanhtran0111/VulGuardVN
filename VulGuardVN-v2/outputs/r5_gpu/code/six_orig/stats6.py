"""Fixed R4/R5 audit. Only per-ID correctness indicators are needed here."""

import csv
import io
from hashlib import sha256
from pathlib import Path

import numpy as np


SEEDS = (123456, 43, 44)
SELECTIONS = ("official", "epoch5")
ARMS = ("six_orig", "clean", "matched")
PAIRS = (("six_orig", "clean"), ("matched", "clean"), ("six_orig", "matched"))
SUBSETS = dict(all=2732, shared_full=1777, unshared_full=955, shared_six=1589, unshared_six=1143)
EXTRA = dict(shared_matched=1554, unshared_matched=1178, no_cue=2526)
GROUPINGS = ("full", "six", "matched")
R5_TABLE = "0d3195567cb093bd1302516e8a312a9e741205ab6fecbe1309213034c269a805"
SIX_MASK = "761645eadeebef4d2dd58bd5d4d5a4fc14604633653d82723f7593b6c6069b8b"
R5_INTERACTION = {
    "official": (12.986476653709252, 8.998883348589246, 16.842679882975588),
    "epoch5": (15.352825539582756, 11.09429193017461, 19.36123713486384),
}
R5_NO_CUE = {
    "official": (4.117181314330958, 1.7212333684361887, 6.513578375647341),
    "epoch5": (6.01741884402217, 3.4988853658519465, 8.616405170190868),
}
MEMBERS = "4fa01f47d7d21f03a8e89156f2c30fea42ee0a0dd9f3f43684cc0ff62f6ffd74"
R4_EXPECTED = {
    "official": (4.24597364568082, 1.7888212767776583, 6.664462133893583),
    "epoch5": (5.563689604685212, 2.89620067081175, 8.320079485293151),
}


def _binary(seq, name):
    a = np.asarray(seq)
    if a.shape != (2732,) or a.dtype.kind not in "biuf" or not np.isin(a, [0, 1]).all():
        raise ValueError(f"{name}: expected 2732 correctness or membership indicators (0/1)")
    return a.astype(bool)


def _check(ids, clusters, masks, correct):
    if len(ids) != 2732 or len(clusters) != 2732 or len(set(ids)) != 2732:
        raise ValueError("Expected 2732 distinct test IDs and their R3.1 group IDs")
    m = {k: _binary(masks[k], k) for k in SUBSETS}
    for k, n in SUBSETS.items():
        if m[k].sum() != n:
            raise ValueError(f"{k}: expected {n} test IDs")
    for k in ("full", "six"):
        if not np.array_equal(m["unshared_" + k], ~m["shared_" + k]):
            raise ValueError("Overlapping or incomplete subsets: " + k)
    if np.any(m["shared_six"] & ~m["shared_full"]):
        raise ValueError("six_orig cannot introduce new commits outside full")
    # Canonical R5/paired/membership.csv test rows, in original order.
    lines = "".join(f"{i},{g},{int(b)}\n" for i, g, b in zip(ids, clusters, m["shared_full"]))
    if sha256(lines.encode("utf8")).hexdigest() != MEMBERS:
        raise ValueError("ID order, cluster IDs or full split differ from archived R4/R5")
    if sha256(m["shared_six"].astype(np.uint8).tobytes()).hexdigest() != SIX_MASK:
        raise ValueError("Different six_orig membership on the same test set")
    buf = (Path(__file__).resolve().parents[1] / "paired" / "membership.csv").read_bytes()
    if sha256(buf).hexdigest() != R5_TABLE:
        raise ValueError("Unexpected R5/paired/membership.csv")
    ref = [r for r in csv.DictReader(io.StringIO(buf.decode("utf8"))) if r["role"] == "test"]
    if [int(r["idx"]) for r in ref] != list(ids):
        raise ValueError("Mismatch in R5 membership IDs")
    m["shared_matched"] = _binary([int(x["matched"]) for x in ref], "shared_matched")
    m["unshared_matched"] = ~m["shared_matched"]
    m["no_cue"] = ~_binary([int(x["cue"]) for x in ref], "cue")
    for key, n in EXTRA.items():
        if m[key].sum() != n or (key in masks and not np.array_equal(m[key], _binary(masks[key], key))):
            raise ValueError("Different R5 reference subset: " + key)
    a = {}
    for selection in SELECTIONS:
        for arm in ARMS:
            keys = [(selection, arm, seed) for seed in SEEDS]
            if any(k not in correct for k in keys):
                raise ValueError(f"Require all 3 seeds for {selection}, {arm}")
            a[selection, arm] = np.column_stack(
                [_binary(correct[k], k) for k in keys]).astype(np.int32)
    return m, a


def _weights(groups):
    """R4 cluster bootstrap on the subset. One draw is shared across arms and seeds."""
    # R4 sorts the cluster labels as strings, not as numbers.
    names, inverse = np.unique(groups.astype(str), return_inverse=True)
    g = inverse.reshape(-1)
    n = len(names)
    rng = np.random.default_rng(42)
    w = np.empty((2000, n), dtype=np.int32)
    for row in w:
        row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
    return w, g


def _draws(w, g, delta):
    # Sum each ID's 3 seed differences first. One R3.1 group may cross both strata.
    n = w.shape[1]
    total = np.zeros((n, delta.shape[1]), dtype=np.int32)
    np.add.at(total, g, delta)
    denom = w @ np.bincount(g, minlength=n).astype(np.int32)
    if np.any(denom == 0):
        raise ValueError("Empty group in paired bootstrap")
    return 100.0 * (w @ total) / (len(SEEDS) * denom[:, None])


def _resample(groups, delta):
    """Historical R4 intervals for a single subset resample *within* the subset."""
    w, g = _weights(groups)
    lo, hi = np.quantile(_draws(w, g, delta), (0.025, 0.975), axis=0)
    return w.shape[1], lo, hi


def _interactions(clusters, masks, hits, keys):
    """Paired interaction intervals require ONE joint draw on all 1,899 clusters."""
    w, g = _weights(np.asarray(clusters))
    if w.shape[1] != 1899:
        raise ValueError("Expected 1899 R3.1 test clusters")
    diffs = [hits[s, left] - hits[s, right] for s, left, right in keys]
    delta = np.column_stack([x.sum(axis=1) for x in diffs])
    rows = []
    for group in GROUPINGS:
        yes, no = masks["shared_" + group], masks["unshared_" + group]
        # Renormalize the two accuracy differences separately *within the same draw*.
        interaction = _draws(w, g[yes], delta[yes]) - _draws(w, g[no], delta[no])
        lo, hi = np.quantile(interaction, (0.025, 0.975), axis=0)
        for i, (sel, left, right) in enumerate(keys):
            exposed = 100.0 * diffs[i][yes].mean(axis=0)
            other = 100.0 * diffs[i][no].mean(axis=0)
            by_seed = exposed - other
            estimate = by_seed.mean()
            if group == "matched" and (left, right) == ("matched", "clean"):
                if not np.allclose([estimate, lo[i], hi[i]], R5_INTERACTION[sel], rtol=0, atol=1e-8):
                    raise ValueError(f"Archived paired interaction mismatch for {sel}")
            rows.append(dict(grouping=group, n_shared=int(yes.sum()), n_unshared=int(no.sum()),
                             clusters=w.shape[1], selection=sel, left=left, right=right,
                             shared_delta_pp=float(exposed.mean()), unshared_delta_pp=float(other.mean()),
                             delta_pp=float(estimate), lo95_pp=float(lo[i]), hi95_pp=float(hi[i]),
                             **{f"delta_{s}_pp": float(v) for s, v in zip(SEEDS, by_seed)}))
    return rows


def _csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows, interactions):
    labels = {"official": "Chọn theo validation", "epoch5": "Cố định epoch 5"}
    body = [
        "# Kiểm tra độ nhạy khi cân thêm cỡ commit",
        "",
        "Chênh lệch accuracy trên 2.732 hàm test, tính bằng điểm phần trăm. "
        "Cột cuối là trung bình ba seed và khoảng tin cậy 95%.",
        "",
        "| Chọn epoch | Phép trừ | 123456 | 43 | 44 | Trung bình [KTC 95%] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["subset"] != "all":
            continue
        values = " | ".join(f"{row[f'delta_{s}_pp']:+.2f}" for s in SEEDS)
        body.append(
            f"| {labels[row['selection']]} | {row['left']} − {row['right']} | {values} | "
            f"{row['delta_pp']:+.2f} [{row['lo95_pp']:+.2f}, {row['hi95_pp']:+.2f}] |")
    body.extend([
        "",
        "Phép so bổ sung chính là six_orig − clean với epoch chọn trên validation. "
        "Kết quả R4 vẫn là matched − clean. Hiệu giữa hai phép so là six_orig − matched. "
        "Khoảng tin cậy của hiệu này được tính trực tiếp trên cùng các lượt lấy mẫu.",
        "",
        "## Phân tích bổ sung với epoch chọn theo validation",
        "",
        "Hai nhóm được xác định theo tập train ghi ở cột đầu. Mỗi Δ là accuracy bên trái "
        "trừ bên phải trên cùng các ID test. Hiệu giữa hai nhóm là Δ chung commit trừ Δ còn lại.",
        "",
        "| Tập train dùng chia nhóm | Phép trừ | Δ chung | Δ còn lại | Hiệu giữa nhóm [KTC 95%] |",
        "|---|---|---:|---:|---:|",
    ])
    for r in interactions:
        if r["selection"] != "official" or r["right"] != "clean":
            continue
        group = r["grouping"]
        if group != "full" and (group == "six") != (r["left"] == "six_orig"):
            continue
        label = "six_orig" if group == "six" else group
        body.append(
            f"| {label} ({r['n_shared']}/{r['n_unshared']}) | {r['left']} − clean | "
            f"{r['shared_delta_pp']:+.2f} | {r['unshared_delta_pp']:+.2f} | "
            f"{r['delta_pp']:+.2f} [{r['lo95_pp']:+.2f}, {r['hi95_pp']:+.2f}] |")
    body.extend([
        "",
        "Dùng hai hàng full để so trên nhóm cố định. Hai hàng còn lại dùng các nhóm riêng "
        "của từng nhánh, có thành phần khác nhau. Hiệu +12,99 của R5 thuộc cách chia matched.",
        "",
        "Lọc 206 hàm có ít nhất một dấu vết (thiếu LF cuối hoặc ký tự cuối sau khi bỏ "
        "khoảng trắng khác dấu ngoặc nhọn đóng) còn 2.526 hàm test. Không huấn luyện lại khi lọc.",
        "",
    ])
    for r in rows:
        if r["selection"] == "official" and r["subset"] == "no_cue":
            body.append(f"- {r['left']} − {r['right']} đạt {r['delta_pp']:+.2f} "
                        f"[{r['lo95_pp']:+.2f}, {r['hi95_pp']:+.2f}] điểm phần trăm.")
    body.extend([
        "",
        "## Cách đọc",
        "",
        "Các phân tích theo nhóm là bổ sung, KTC riêng từng phép so chưa điều chỉnh đa so sánh. "
        "Để tính hiệu giữa nhóm trong interactions.csv, mỗi lượt bootstrap rút một lần từ "
        "1.899 cụm của toàn test, dùng cùng trọng số cụm và chia theo mẫu số của từng nhóm "
        "trong lượt đó. Không trừ hai đầu KTC riêng.",
        "",
        "Với từng dòng contrasts.csv, bootstrap ghép cặp 2.000 lần, seed 42, lấy lại các cụm R3.1 có hoàn lại trong "
        "từng nhóm. Trên toàn test có 1.899 cụm. Mỗi lượt dùng cùng các cụm cho mọi "
        "nhánh và seed. KTC phân vị 2,5% và 97,5% mô tả bất định do lấy mẫu test "
        "với ba lượt huấn luyện đã có. KTC không bao quát biến thiên khi huấn luyện lại.",
        "",
        "Trong accuracy.csv và contrasts.csv, shared_full và unshared_full dùng tập train "
        "chính thức, còn shared_six và unshared_six dùng thành phần thực tế của six_orig. "
        "Mỗi phép trừ luôn giữ cùng nhóm test ở hai vế. Cân thêm cỡ commit có thể làm đổi "
        "số hàm cùng commit trong train và thành phần mẫu. Không quy toàn bộ thay đổi cho "
        "riêng cỡ commit. KTC chứa 0 chưa đủ để kết luận tương đương.",
    ])
    return "\n".join(body) + "\n"


def write_stats(out, ids, clusters, masks, correct):
    """Write paired aggregate reports. correct[(selection, arm, seed)] is in test order."""
    out = Path(out)
    if not out.is_dir() or any((out / name).exists() for name in
                               ("accuracy.csv", "contrasts.csv", "interactions.csv", "SUMMARY.md")):
        raise ValueError("Expected an existing output folder without prior statistics")
    m, a = _check(ids, clusters, masks, correct)
    performance, contrasts = [], []
    keys = [(sel, left, right) for sel in SELECTIONS for left, right in PAIRS]
    for subset, keep in m.items():
        n = int(keep.sum())
        diff = [a[sel, left][keep] - a[sel, right][keep] for sel, left, right in keys]
        delta = np.column_stack([x.sum(axis=1) for x in diff])
        count, lo, hi = _resample(np.asarray(clusters)[keep], delta)
        meta = dict(subset=subset, n=n, clusters=count)
        for (sel, arm), hits in a.items():
            totals = hits[keep].sum(axis=0)
            for seed, v in zip(SEEDS, totals):
                performance.append(dict(**meta, selection=sel, arm=arm, seed=seed,
                                        correct=int(v), accuracy=float(v / n)))
            performance.append(dict(**meta, selection=sel, arm=arm, seed="mean",
                                    correct=float(totals.mean()), accuracy=float(totals.mean() / n)))
        for i, (sel, left, right) in enumerate(keys):
            by_seed = 100.0 * diff[i].mean(axis=0)
            estimate = float(by_seed.mean())
            if subset == "all" and (left, right) == ("matched", "clean"):
                if not np.allclose([estimate, lo[i], hi[i]], R4_EXPECTED[sel], rtol=0, atol=1e-8):
                    raise ValueError(f"R4 difference or interval mismatch for {sel}")
            if subset == "no_cue" and (left, right) == ("matched", "clean"):
                if not np.allclose([estimate, lo[i], hi[i]], R5_NO_CUE[sel], rtol=0, atol=1e-8):
                    raise ValueError(f"Archived no-cue interval mismatch for {sel}")
            contrasts.append(dict(**meta, selection=sel, left=left, right=right,
                                  delta_pp=estimate, lo95_pp=float(lo[i]), hi95_pp=float(hi[i]),
                                  **{f"delta_{s}_pp": float(v) for s, v in zip(SEEDS, by_seed)}))
    interactions = _interactions(clusters, m, a, keys)
    _csv(out / "accuracy.csv", performance)
    _csv(out / "contrasts.csv", contrasts)
    _csv(out / "interactions.csv", interactions)
    with (out / "SUMMARY.md").open("x", encoding="utf8", newline="\n") as stream:
        stream.write(_summary(contrasts, interactions))
    return contrasts
