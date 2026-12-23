"""DLTNet's test results against those reported for the latest forecasting models, look-back 96.

    python scripts/compare_latest.py                  the test MSE of the configuration (results/v6/main.tsv, label v6)
    python scripts/compare_latest.py --metric mae
    python scripts/compare_latest.py --all            every model of REPORTED
    python scripts/compare_latest.py --preprints      PhaseOT in the ranks too
    python scripts/compare_latest.py --file results_gpu_v4.tsv --des v4      another file and label (the version with the lags)

Reads the result rows as scripts/results_table.py does (seed 2021, the label --des, the last row of every setting; one
device and one configuration) and averages the test MSE or MAE of every dataset over its four benchmark horizons (96 to
720 steps; PEMS 12 to 96). Prints a markdown table: DLTNet, the averages reported for the models of REPORTED over the
same horizons with a look-back of 96 steps, the lowest of them, DLTNet's change against it and DLTNet's rank; then how
many datasets fall into each range of the change. Writes nothing.

The reported numbers are copied from the tables named in REPORTED; none was rerun here. The papers search the
learning rate, the width or the batch size per dataset or per group of datasets, and some train with other losses
(OLinear with CARD's weighted L1 loss); DLTNet uses one configuration everywhere and one seed. Two GPU runs of the same
DLTNet defaults differ by 2.0% per setting on the test split on average (results_gpu_v3.tsv against the v3 rows of
results_gpu_v3b.tsv). Preprints are shown but left out of the lowest value and the rank unless --preprints is given.
"""
import argparse
import sys

from results_table import DATASETS, LABEL, MAIN, describe, label_of, load

GTR = "GTR (arXiv 2602.10847), Tables 1 and 2"
OLINEAR = "OLinear (arXiv 2505.08550v2), Table 15"
NAMES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange", "ECL", "Traffic", "Solar", "PEMS03", "PEMS04", "PEMS07", "PEMS08")


def number(value):
    """a reported value with the decimals of its table: three, or four (PhaseOT's)"""
    return "{:.3f}".format(value) if abs(value - round(value, 3)) < 1e-9 else "{:.4f}".format(value)


def rows(*pairs):
    """{dataset: (mse, mae)} from (mse, mae) pairs in the order of NAMES; None: not reported"""
    return {name: pair for name, pair in zip(NAMES, pairs) if pair is not None}


# model: (venue, reviewed, source of the numbers, {dataset: (MSE, MAE)}), the averages over the four horizons as printed
REPORTED = {
    "GTR": ("ICLR 2026", True, GTR, rows(
        (0.439, 0.434), (0.372, 0.400), (0.367, 0.389), (0.268, 0.315), (0.239, 0.268), None, (0.166, 0.260), (0.470, 0.280),
        (0.194, 0.245), (0.087, 0.189), (0.087, 0.189), (0.076, 0.169), (0.142, 0.222))),
    "OLinear": ("NeurIPS 2025", True, OLINEAR, rows(
        (0.424, 0.424), (0.367, 0.388), (0.374, 0.377), (0.270, 0.313), (0.237, 0.260), (0.355, 0.399), (0.159, 0.248), (0.451, 0.247),
        (0.215, 0.217), (0.095, 0.199), (0.091, 0.190), (0.077, 0.164), (0.113, 0.194))),
    "TimeFilter": ("ICML 2025", True, "TimeFilter (arXiv 2501.13041v2), Tables 1 and 8 (PEMS only at 12 to 48 steps)", rows(
        (0.420, 0.428), (0.364, 0.397), (0.377, 0.393), (0.272, 0.321), (0.239, 0.269), None, (0.158, 0.256), (0.407, 0.268),
        (0.223, 0.250))),
    "TQNet": ("ICML 2025", True, "TQNet (arXiv 2505.12917), Table 2; " + GTR, rows(
        (0.441, 0.434), (0.378, 0.402), (0.377, 0.393), (0.277, 0.323), (0.242, 0.269), None, (0.164, 0.259), (0.445, 0.276),
        (0.198, 0.256), (0.097, 0.203), (0.091, 0.197), (0.075, 0.171), (0.142, 0.230))),
    "TimeMixer++": ("ICLR 2025", True, OLINEAR, rows(
        (0.419, 0.432), (0.339, 0.380), (0.369, 0.378), (0.269, 0.320), (0.226, 0.262), (0.357, 0.409), (0.165, 0.253), (0.416, 0.264),
        (0.203, 0.258), (0.165, 0.263), (0.136, 0.251), (0.152, 0.258), (0.200, 0.279))),
    "RAFT": ("ICML 2025", True, GTR, rows(
        (0.428, 0.433), (0.382, 0.410), (0.381, 0.400), (0.281, 0.330), (0.270, 0.309), None, (0.175, 0.272), (0.414, 0.284),
        (0.301, 0.303))),
    "DTAF": ("AAAI 2026", True, "PhaseOT (arXiv 2612.26795v1), Table 1, rerun there", rows(
        (0.4404, 0.4235), (0.3676, 0.3885), (0.3853, 0.3824), (0.2824, 0.3212), (0.2572, 0.2724), None, (0.2075, 0.2848),
        (0.5270, 0.3087), (0.2993, 0.2860))),
    "S-Mamba": ("Neurocomputing 2025", True, GTR, rows(
        (0.455, 0.450), (0.381, 0.405), (0.398, 0.405), (0.288, 0.332), (0.251, 0.276), None, (0.170, 0.265), (0.414, 0.276),
        (0.240, 0.273), (0.122, 0.228), (0.103, 0.211), (0.089, 0.188), (0.148, 0.224))),
    "CycleNet": ("NeurIPS 2024", True, GTR, rows(
        (0.457, 0.441), (0.388, 0.409), (0.379, 0.396), (0.266, 0.314), (0.243, 0.271), None, (0.168, 0.259), (0.472, 0.301),
        (0.210, 0.261), (0.118, 0.226), (0.119, 0.232), (0.113, 0.214), (0.150, 0.246))),
    "SOFTS": ("NeurIPS 2024", True, GTR, rows(
        (0.449, 0.443), (0.373, 0.400), (0.393, 0.402), (0.287, 0.330), (0.255, 0.278), None, (0.174, 0.264), (0.409, 0.267),
        (0.229, 0.256), (0.104, 0.210), (0.102, 0.208), (0.086, 0.184), (0.138, 0.220))),
    "TimeXer": ("NeurIPS 2024", True, GTR, rows(
        (0.437, 0.437), (0.368, 0.396), (0.382, 0.397), (0.274, 0.322), (0.241, 0.271), None, (0.171, 0.270), (0.466, 0.287),
        (0.237, 0.302))),
    "FilterNet": ("NeurIPS 2024", True, OLINEAR, rows(
        (0.441, 0.439), (0.383, 0.407), (0.392, 0.401), (0.285, 0.328), (0.245, 0.272), (0.388, 0.419), (0.173, 0.268), (0.463, 0.310),
        (0.235, 0.266), (0.145, 0.251), (0.146, 0.258), (0.123, 0.229), (0.172, 0.260))),
    "Fredformer": ("KDD 2024", True, OLINEAR, rows(
        (0.435, 0.426), (0.365, 0.393), (0.384, 0.395), (0.279, 0.324), (0.246, 0.272), (0.333, 0.391), (0.176, 0.269), (0.433, 0.291),
        (0.226, 0.262), (0.135, 0.243), (0.162, 0.261), (0.121, 0.222), (0.161, 0.250))),
    "Leddam": ("ICML 2024", True, OLINEAR, rows(
        (0.431, 0.429), (0.373, 0.399), (0.386, 0.397), (0.281, 0.325), (0.242, 0.272), (0.354, 0.402), (0.169, 0.263), (0.467, 0.294),
        (0.230, 0.264), (0.107, 0.210), (0.103, 0.210), (0.084, 0.180), (0.122, 0.211))),
    "CARD": ("ICLR 2024", True, OLINEAR, rows(
        (0.442, 0.429), (0.368, 0.390), (0.383, 0.384), (0.272, 0.317), (0.239, 0.265), (0.362, 0.402), (0.168, 0.258), (0.453, 0.282),
        (0.237, 0.237), (0.174, 0.275), (0.206, 0.299), (0.149, 0.247), (0.201, 0.280))),
    "TimeMixer": ("ICLR 2024", True, GTR + "; Exchange and PEMS: " + OLINEAR, rows(
        (0.447, 0.440), (0.365, 0.395), (0.381, 0.396), (0.275, 0.323), (0.240, 0.272), (0.387, 0.416), (0.182, 0.273), (0.485, 0.298),
        (0.216, 0.280), (0.167, 0.267), (0.185, 0.287), (0.181, 0.271), (0.226, 0.299))),
    "iTransformer": ("ICLR 2024", True, GTR + "; Exchange: " + OLINEAR, rows(
        (0.454, 0.448), (0.383, 0.407), (0.407, 0.410), (0.288, 0.332), (0.258, 0.278), (0.360, 0.403), (0.178, 0.270), (0.428, 0.282),
        (0.233, 0.262), (0.113, 0.222), (0.111, 0.221), (0.101, 0.204), (0.150, 0.226))),
    "PatchTST": ("ICLR 2023", True, GTR + "; Exchange and PEMS: " + OLINEAR, rows(
        (0.469, 0.455), (0.387, 0.407), (0.387, 0.400), (0.281, 0.326), (0.259, 0.273), (0.367, 0.404), (0.205, 0.290), (0.481, 0.300),
        (0.270, 0.307), (0.180, 0.291), (0.195, 0.307), (0.211, 0.303), (0.280, 0.321))),
    "DLinear": ("AAAI 2023", True, GTR + "; Exchange and PEMS: " + OLINEAR, rows(
        (0.456, 0.452), (0.559, 0.515), (0.403, 0.407), (0.350, 0.401), (0.265, 0.317), (0.354, 0.414), (0.212, 0.300), (0.625, 0.383),
        (0.330, 0.401), (0.278, 0.375), (0.295, 0.388), (0.329, 0.395), (0.379, 0.416))),
    "PhaseOT": ("arXiv preprint, Dec 2026", False, "PhaseOT (arXiv 2612.26795v1), Table 1, mean of three runs", rows(
        (0.4054, 0.4270), (0.3401, 0.3833), (0.3574, 0.3716), (0.2690, 0.3126), (0.2433, 0.2642), None, (0.1658, 0.2563),
        (0.4572, 0.2781), (0.2271, 0.2402))),
}
SHOWN = ("TQNet", "TimeFilter", "TimeMixer++", "OLinear", "GTR", "PhaseOT")      # the columns without --all


def main():
    parser = argparse.ArgumentParser(description="DLTNet against the latest models")
    parser.add_argument("--file", default=MAIN)
    parser.add_argument("--des", default=None, help="label of the runs (default: {} in the default file, none in another)".format(LABEL))
    parser.add_argument("--device", default="", help="only the runs on this device (cpu, cuda); needed when the file holds both")
    parser.add_argument("--metric", default="mse", choices=("mse", "mae"))
    parser.add_argument("--all", action="store_true", help="a column for every model of REPORTED")
    parser.add_argument("--preprints", action="store_true", help="count preprints in the lowest value and the rank")
    args = parser.parse_args()
    args.des = label_of(args.file, args.des)
    results, devices, configs = load(args.file, 2021, args.des, args.device)
    if not results:
        sys.exit("{} has no rows of seed 2021 with --des '{}'".format(args.file, args.des))
    if len(devices) > 1 or len(configs) > 1:
        sys.exit("{} holds more than one device or configuration under --des '{}': {}".format(
            args.file, args.des, "; ".join(sorted(devices) + [describe(c) for c in sorted(configs)])))
    i = 0 if args.metric == "mse" else 1
    shown = list(REPORTED) if args.all else list(SHOWN)
    print("Test {} averaged over the four horizons ({}; {}).\n".format(
        args.metric.upper(), ", ".join(sorted(devices)), ", ".join(describe(c) for c in sorted(configs))))
    print("| Dataset | DLTNet | " + " | ".join(m + ("" if REPORTED[m][1] else " *") for m in shown) + " | Lowest | Change | Rank |")
    print("| --- |" + " ---: |" * (len(shown) + 1) + " --- | ---: | ---: |")
    changes = []
    for name in NAMES:
        cells = [results.get((name, h)) for h in DATASETS[name][3]]
        if not all(cells):
            continue
        ours = sum(c[i] for c in cells) / len(cells)
        others = {m: spec[3][name][i] for m, spec in REPORTED.items() if name in spec[3] and (spec[1] or args.preprints)}
        best = min(others, key=others.get)
        change = 100 * (ours / others[best] - 1)
        rank = 1 + sum(v < ours for v in others.values())
        changes.append(change)
        row = [number(REPORTED[m][3][name][i]) if name in REPORTED[m][3] else "" for m in shown]
        print("| {} | {:.4f} | {} | {} ({}) | {:+.1f}% | {} of {} |".format(
            name, ours, " | ".join(row), number(others[best]), best, change, rank, len(others) + 1))
    if changes:
        bins = (("lowest", lambda c: c <= 0), ("within 1%", lambda c: 0 < c <= 1), ("1% to 5% above", lambda c: 1 < c <= 5),
                ("more than 5% above", lambda c: c > 5))
        print("\n" + ", ".join("{}: {}".format(label, sum(map(test, changes))) for label, test in bins)
              + " (of {} datasets)".format(len(changes)))
    print("* preprint" + ("" if args.preprints else ", not in the lowest value and the rank"))
    for m in shown:
        print("{}: {}, {}".format(m, REPORTED[m][0], REPORTED[m][2]))


if __name__ == "__main__":
    main()
