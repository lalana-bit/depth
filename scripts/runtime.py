"""Allow the user's CUDA venv to reuse existing scientific packages read-only."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps'))
base_site=Path(sys.base_prefix)/'Lib/site-packages'
if str(base_site) not in sys.path:
    sys.path.append(str(base_site))
