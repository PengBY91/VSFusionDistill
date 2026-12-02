"""Read the saved legacy catalog separately from current actual-raw val results."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_catalog(root=HERE):
    path = Path(root)/'cache/legacy-results.json'
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError): return dict(curated={}, artifacts=[], error='旧工具结果尚未导入')


def associated_results(view, catalog):
    def normalized(value): return (value or '').replace('\\', '/').rstrip('/')
    paths = {normalized(p) for p in [view.get('run_path'), *view.get('mirrors', [])] if p}
    return [a for a in catalog.get('artifacts', []) if normalized(a.get('run_path')) in paths]
