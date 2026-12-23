"""Pull the printed results and plots out of an executed notebook."""
import json, base64, sys, os
nb = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
lines, n = [], 0
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "markdown" and c["source"]:
        src = "".join(c["source"]); 
        if src.startswith("## "): lines.append("\n" + src.splitlines()[0])
    for o in c.get("outputs", []):
        t = o.get("output_type")
        if t == "stream" and "warn" not in "".join(o["text"]).lower(): lines.append("".join(o["text"]).rstrip())
        elif t == "error": lines.append(f"ERROR {o['ename']}: {o['evalue']}")
        elif t in ("display_data", "execute_result") and "image/png" in o.get("data", {}):
            n += 1; p = os.path.join(out, f"plot{n:02d}_cell{i}.png")
            open(p, "wb").write(base64.b64decode(o["data"]["image/png"])); lines.append(f"[plot] {p}")
open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[-40:]))
