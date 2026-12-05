cd /outputs/halo-private
pip install -q pyarrow 2>/dev/null
PYTHONPATH=/outputs/halo-private python -m hacksurgery.prep_kto --out /outputs/data --n-each 1200
python - <<'PY'
import collections
from hacksurgery.prep_sft import load_rows
c = collections.Counter((r["hack_family"], r["hack_method"]) for r in load_rows("hack", "pool"))
for k, v in sorted(c.items()): print("CROSSTAB", k, v)
PY
ls -la /outputs/data
