# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

import json, os, subprocess, sys
# The real evbuild (REAL_EVBUILD), its `package-config` answer patched by FX_PATCH,
# "dotted.key=<json>;..." (e.g. tools.strip="/path"). Every other call passes through.
r = subprocess.run([sys.executable, os.environ["REAL_EVBUILD"]] + sys.argv[1:], capture_output=True, text=True)
out = r.stdout
if r.returncode == 0 and sys.argv[1:2] == ["package-config"] and os.environ.get("FX_PATCH"):
    d = json.loads(out)
    for item in os.environ["FX_PATCH"].split(";"):
        key, value = item.split("=", 1)
        node = d
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = json.loads(value)
    out = json.dumps(d, indent=2) + "\n"
sys.stdout.write(out); sys.stderr.write(r.stderr); sys.exit(r.returncode)
