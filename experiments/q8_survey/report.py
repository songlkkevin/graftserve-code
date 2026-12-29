"""Check the independent scans, join their matrix keys, and bill each method in bytes."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

N = 6_945_767_424
IDS = [f"s{i:02d}" for i in range(1, 11)]
GROUPS = ("qkv", "o", "gate_up", "down")

# Each column is a byte count. Entropy estimates are intentionally separate.
SOURCES = {
    "layout": dict(
        t2_rans="t2_rans",
        bitx_rans="bitx_rans",
        t2_c4_flat="t2_c4",
        t2_c4="c4plane_old",
        plane="c4plane_bytes",
        grades="grades_bytes",
        split="split_bytes",
    ),
    "pair_matrix": dict(
        raw_rans="raw_rans_bytes", raw_c4_flat="raw_c4_bytes", fixed="fixed_bytes", u8s="u8s_bytes"
    ),
    "xor_matrix": dict(xor_c4="xor_bytes", xor_rank_c4="rank_bytes", xor_ctx_c4="ctx_bytes"),
    "ulp_matrices": dict(t2_prefix="packed_bytes"),
    "prefix_matrices": dict(raw_prefix="raw_bytes", xor_prefix="xor_bytes"),
}


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def save(file, rows):
    with file.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(x, 9) if isinstance(x, float) else x for k, x in r.items()})


def collect(root, dest, names):
    """Combine verified outputs. Do not re-read the multi-GB checkpoints."""
    for key in ("layout", "exponents", "audit", "reference"):
        save(
            dest / (key + ".csv"),
            [r for name in names for r in read(root / "layout" / f"{key}_{name}.csv")],
        )
    meta = json.loads((root / "models.json").read_text())
    audit = read(dest / "audit.csv")
    seen = set()
    checks = []
    for name in names:
        ready = json.loads((root / "ready" / f"{name}.json").read_text())
        assert all(meta[name][k] == value for k, value in ready.items())
        a = [r for r in audit if r["model"] == name]
        assert len({r["tensor"] for r in a}) == len(a) == 399
        assert sum(int(r["elements"]) for r in a) == 8190735360
        assert sum(int(r["nonfinite"]) for r in a) == 0
        lin = [r for r in a if r["tensor"].endswith("_proj.weight")]
        assert len(lin) == 252 and sum(int(r["elements"]) for r in lin) == N
        fingerprint = sha256(
            b"".join(bytes.fromhex(r["sha256"]) for r in sorted(lin, key=lambda r: r["tensor"]))
        ).hexdigest()
        assert fingerprint not in seen
        seen.add(fingerprint)
        checks.append(
            dict(
                model=name,
                repo=meta[name]["repo"],
                revision=meta[name]["revision"],
                trainer_steps=meta[name]["trainer_state"]["global_step"],
                reported_lr=meta[name]["reported_learning_rate"],
                changed_tensors=sum(int(r["changed"]) > 0 for r in a),
                changed_weights=sum(int(r["changed"]) for r in a),
                changed_linear_tensors=sum(int(r["changed"]) > 0 for r in lin),
                changed_linear_weights=sum(int(r["changed"]) for r in lin),
                linear_fingerprint=fingerprint,
            )
        )
    save(dest / "checks.csv", checks)


def unique_index(rows, keys):
    table = {tuple(r[k] for k in keys): r for r in rows}
    assert len(table) == len(rows)
    return table


def join(path, names):
    ids = [(m, str(i), g) for m in names for i in range(36) for g in GROUPS]
    data = {}
    for src in SOURCES:
        data[src] = unique_index(read(path / f"{src}.csv"), ["model", "layer", "group"])
        assert set(ids) == data[src].keys(), src
    methods = [method for src in SOURCES.values() for method in src]
    merged = []
    for key in ids:
        a, b, x, u, p = (data[s][key] for s in SOURCES)
        n = int(a["elements"])
        assert all(int(d[key]["elements"]) == n for d in data.values())
        assert u["zero"] == x["zero"] == b["zero"]
        assert u["sign_flip"] == x["sign"]
        for ka, ku in [
            ("old", "bytes"),
            ("mode", "mode"),
            ("raw", "raw"),
            ("extra", "extra"),
            ("slow", "slow"),
        ]:
            assert a["c4plane_" + ka] == u["c4_" + ku], (key, ka)
        assert a["c4plane_bytes"] == u["plane_bytes"]
        r = dict(model=key[0], layer=int(key[1]), group=key[2], elements=n)
        for src, fields in SOURCES.items():
            for method, col in fields.items():
                r[method] = int(data[src][key][col])
                assert r[method] > 0
        r.update(
            zero=int(u["zero"]),
            sign=int(x["sign"]),
            exp=int(x["exp"]),
            gt31=int(u["gt31"]),
            gt127=int(u["gt127"]),
            gt1023=int(u["gt1023"]),
            xor_ge256=int(x["hi8"]),
            c4_raw=int(u["c4_raw"]),
            c4_slow=int(u["c4_slow"]),
            prefix_escape=int(u["escapes"]),
            prefix_over512=int(u["side_over512"]),
            fallback=n if b["chosen"] == "u8s" else 0,
            wide_failed=int(b["wide9_failed"]),
            weighted_entropy=n * float(u["entropy"]),
            weighted_h16=n * float(u["entropy_exp16"]),
        )
        merged.append(r)
    return methods, merged


def bill(rows, methods, **info):
    def total(k):
        return sum(r[k] for r in rows)

    n = total("elements")
    o = dict(**info, elements=n)
    o.update({k + "_bpw": 8 * total(k) / n for k in methods})
    fields = (
        "zero",
        "sign",
        "exp",
        "gt31",
        "gt127",
        "gt1023",
        "xor_ge256",
        "c4_raw",
        "prefix_escape",
        "fallback",
    )
    o.update({k + "_pct": 100 * total(k) / n for k in fields})
    o.update(
        c4_over32_pct=25600 * total("c4_slow") / n,
        prefix_over512_pct=51200 * total("prefix_over512") / n,
        wide_failed_pct=51200 * total("wide_failed") / n,
        entropy=total("weighted_entropy") / n,
        entropy_exp16=total("weighted_h16") / n,
    )
    return o


def diagnostic(path, names):
    # Partition by the BF16 exponent of the *reference*, without looking at the target.
    exp = read(path / "exponents.csv")
    ref = read(path / "reference.csv")
    joint = unique_index(read(path / "joint.csv"), ["model"])
    tiles = unique_index(
        [
            r
            for r in read(path / "ulp_tiles.csv")
            if r["group"] == "all" and r["layer"] == "-1" and r["tile"] == "256"
        ],
        ["model", "metric"],
    )
    output = []
    for name in names + (["all"] if len(names) > 1 else []):
        r = [t for t in ref if t["model"] == name or name == "all"]
        e = [t for t in exp if t["model"] == name or name == "all"]
        d = {k: int(v) for k, v in joint[name,].items() if k != "model"}
        n = d["elements"]

        def total(key, *choices):
            return sum(float(t[key]) for t in r if not choices or t["bucket"] in choices)

        def small(key):
            # |reference| < 2^-10
            return sum(int(t[key]) for t in e if int(t["base_exponent"]) < 117)

        assert total("elements") == n
        assert total("elements", "flip") == d["sign"]
        assert total("elements", "zero") == d["zero"]
        assert total("elements", "same_128_1023", "same_gt1023") == d["ulp_gt127_same_sign"]
        assert total("elements", "same_gt1023") + d["sign"] == d["ulp_gt1023"]
        out = dict(
            model=name,
            elements=n,
            rms_qwen=(total("sum_sq_delta") / n) ** 0.5,
            rms_pretrained=(total("sum_sq_to_pretrained") / n) ** 0.5,
            nearer_qwen_pct=100 * total("closer_qwen") / n,
            nearer_pretrained_pct=100 * total("closer_pretrained") / n,
            small_pct=100 * small("elements") / n,
            small_among_gt127_pct=100 * small("ulp_gt127") / d["ulp_gt127"],
            small_among_flips_pct=100 * small("sign") / d["sign"],
            gt127_given_small_pct=100 * small("ulp_gt127") / small("elements"),
            gt127_given_rest_pct=100
            * (d["ulp_gt127"] - small("ulp_gt127"))
            / (n - small("elements")),
            flip_among_gt127_pct=100 * d["ulp_gt127_sign"] / d["ulp_gt127"],
            flip_among_gt1023_pct=100 * d["sign"] / d["ulp_gt1023"],
            flip_sq_change_pct=100 * total("sum_sq_delta", "flip") / total("sum_sq_delta"),
            xor_ge16_given_ulp1_pct=100 * d["ulp_one_xor_ge16"] / d["ulp_one"],
            xor_ge128_given_ulp1_pct=100 * d["ulp_one_xor_ge128"] / d["ulp_one"],
            ulp_le127_among_xor_ge256_pct=100 * d["ulp_le127_xor_ge256"] / d["xor_ge256"],
        )
        for label in ("gt127", "sign_flip", "c4_raw"):
            t = tiles[name, label]
            out.update(
                {label + "_" + k: t[k] for k in ("p50", "p99", "p999", "max", "gt32", "dispersion")}
            )
        output.append(out)
    save(path / "diagnostics.csv", output)


def report(path, names):
    methods, matrices = join(path, names)
    checks = unique_index(read(path / "checks.csv"), ["model"])
    um = unique_index(read(path / "ulp_models.csv"), ["model"])
    xm = unique_index(read(path / "xor_summary.csv"), ["model", "group"])
    pm = unique_index(read(path / "pair_summary.csv"), ["model"])
    exps = read(path / "exponents.csv")
    atoms = [
        "elements",
        "zero",
        "ulp_gt31",
        "ulp_gt127",
        "ulp_gt1023",
        "sign",
        "exp_change",
        "xor_ge256",
        "ulp_one",
        "ulp_one_xor_ge16",
        "ulp_one_xor_ge128",
        "ulp_gt127_xor_lt256",
        "ulp_le127_xor_ge256",
        "ulp_gt127_sign",
        "ulp_gt127_same_sign",
    ]
    layers, groups, models, joint = [], [], [], []
    for name in names + ["all"]:
        part = matrices if name == "all" else [r for r in matrices if r["model"] == name]
        e = [r for r in exps if name == "all" or r["model"] == name]
        d = {k: sum(int(r[k]) for r in e) for k in atoms}
        n = d["elements"]
        assert n == len(part) // 144 * N == sum(r["elements"] for r in part)
        for k, j in zip(
            atoms[1:8], ("zero", "gt31", "gt127", "gt1023", "sign", "exp", "xor_ge256")
        ):
            assert d[k] == sum(r[j] for r in part), (k, name)
        joint.append(dict(model=name, **d))
        for group in GROUPS:
            groups.append(
                bill([r for r in part if r["group"] == group], methods, model=name, group=group)
            )
        if name == "all":
            continue
        assert int(checks[name,]["changed_linear_weights"]) == n - d["zero"]
        spec = bill(part, methods, model=name)
        for i in range(36):
            layers.append(bill([r for r in part if r["layer"] == i], methods, model=name, layer=i))
        u, x, p = um[name,], xm[name, "all"], pm[name,]
        assert int(u["zero"]) == int(x["zero"]) == int(p["zero"]) == d["zero"]
        for k in (
            "abs_p50",
            "abs_p90",
            "abs_p99",
            "abs_p999",
            "abs_max",
            "side_bytes_p50",
            "side_bytes_p99",
            "side_bytes_p999",
            "side_bytes_max",
        ):
            spec[k] = int(u[k])
        for k in ("pop_mean", "pop_p99", "xor_p99", "xor_p999"):
            spec[k] = float(x[k])
        for k in ("fixed8_hit_fraction", "wide9_hit_fraction", "u8s_escape_fraction"):
            spec[k] = float(p[k])
        models.append(spec)
        print(
            name,
            " ".join(
                f"{k}={spec[k + '_bpw']:.3f}"
                for k in [
                    "fixed",
                    "t2_c4",
                    "xor_c4",
                    "grades",
                    "t2_prefix",
                    "raw_prefix",
                    "xor_prefix",
                ]
            ),
        )
    rows = []
    for method in methods:
        k = method + "_bpw"
        rates = [m[k] for m in models]
        rates_l = [m[k] for m in layers]
        scope = [m[k] for m in models if m["model"] != "s01"]
        denom = sum(r["elements"] for r in matrices)
        avg = sum(r[method] for r in matrices) * 8 / denom
        assert abs(sum(rates) / len(rates) - avg) < 1e-9
        rows.append(
            dict(
                method=method,
                bpw=avg,
                median_bpw=median(rates),
                min_bpw=min(rates),
                max_bpw=max(rates),
                without_s01=sum(scope) / len(scope) if scope else "",
                models_lt6=sum(v < 6 for v in rates),
                models_lt6_5=sum(v < 6.5 for v in rates),
                layers_lt6_5=sum(v < 6.5 for v in rates_l),
                max_layer_bpw=max(rates_l),
                matrices_lt6_5=sum(r[method] * 8 < 6.5 * r["elements"] for r in matrices),
            )
        )
    save(path / "methods.csv", sorted(rows, key=lambda r: r["bpw"]))
    for key, values in [
        ("layers", layers),
        ("groups", groups),
        ("summary", models),
        ("joint", joint),
    ]:
        save(path / f"{key}.csv", values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("out"))
    parser.add_argument(
        "--collect", type=Path, help="Survey work directory. Omit when rechecking published tables."
    )
    parser.add_argument("names", nargs="*", default=IDS)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.path, args.names)
    report(args.path, args.names)
    diagnostic(args.path, args.names)
