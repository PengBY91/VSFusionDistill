"""Read-only status probe executed inside the 5090 WSL distribution."""
import json
import os
import sys
from pathlib import Path

os.environ['PATH'] = '/usr/lib/wsl/lib:' + os.environ.get('PATH', '')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor import collect_files, gpu_probe  # noqa: E402

raw = collect_files(Path(sys.argv[1]))
raw['gpu'] = gpu_probe()
print(json.dumps(raw))
