import json, glob
rows = []
for f in sorted(glob.glob("results/*.json")):
    d = json.load(open(f)); a = d["arc"]; i = d["ifeval_lite"]
    fmt = lambda t: f"{t[0]*100:.1f}% [{t[1]*100:.1f}, {t[2]*100:.1f}]"
    rows.append(f"| {d['model']} | {fmt(a['acc_original_order'])} | {fmt(a['consistency_all_4_rotations'])} | "
                f"{' / '.join(f'{x*100:.0f}' for x in a['letter_share'])} | {fmt(i['pass_rate'])} |")
hdr = ("| Model (Q4_K_M GGUF) | ARC-C acc, original order (n=150) | Same answer under all 4 option rotations | "
       "Answer letter share A/B/C/D (%) | IFEval-lite pass (n=40) |\n|---|---|---|---|---|\n")
open("results/results_table.md", "w").write(hdr + "\n".join(rows) + "\n")
print(hdr + "\n".join(rows))
