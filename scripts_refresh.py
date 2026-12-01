"""Refresh the bundled data snapshot:  python scripts_refresh.py [END_DATE]"""
import sys
from data import fetch_live, save_snapshot

end = sys.argv[1] if len(sys.argv) > 1 else "2025-12-31"
d = fetch_live(end)
save_snapshot(d)
print({k: (str(v.index.min())[:10], str(v.index.max())[:10], len(v)) for k, v in d.items()})
