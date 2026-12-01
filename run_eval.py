import argparse, json, time, platform
from evalharness.model import GGUFModel
from evalharness.tasks import load_arc, run_arc_robustness, run_ifeval_lite

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n-arc", type=int, default=200)
ap.add_argument("--ifeval-topics", type=int, default=5)
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
m = GGUFModel(a.model)
rows = load_arc("data/arc_challenge_test_300.json", a.n_arc)
arc = run_arc_robustness(m, rows); t1 = time.time()
ife = run_ifeval_lite(m, limit_topics=a.ifeval_topics); t2 = time.time()
json.dump({"model": m.name, "arc": arc, "ifeval_lite": ife,
           "seconds": {"arc": t1 - t0, "ifeval": t2 - t1}, "platform": platform.platform()},
          open(a.out, "w"), indent=1)
print(m.name, "ARC acc(orig)", arc["acc_original_order"], "cons", arc["consistency_all_4_rotations"],
      "IF", ife["pass_rate"], "sec", t2 - t0)
