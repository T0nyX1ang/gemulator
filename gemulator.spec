# -*- mode: python ; coding: utf-8 -*-


import sys
from importlib.util import find_spec
from pathlib import Path

from PyInstaller.config import CONF

ROOT = Path(SPECPATH).resolve()
sys.path.insert(0, str(ROOT))
from gemulator.ai.mcts.checkpoint import DEFAULT_MODEL, MODEL_FILENAME, deployment_bytes  # noqa: E402

# Select the checkpoint embedded in the EXE.
AI_MODEL = DEFAULT_MODEL
if find_spec('numpy') is None:
    raise RuntimeError('Install the speedup extra before packaging the EXE.')
# A checkout named gemulator can itself look like the gemulator package.
# Stage the script outside that package so analysis searches ROOT first.
ENTRY = Path(CONF['workpath']) / 'entrypoint' / 'main.py'
ENTRY.parent.mkdir(parents=True, exist_ok=True)
ENTRY.write_bytes((ROOT / 'main.py').read_bytes())
BUNDLED_MODEL = ENTRY.parent / 'config' / MODEL_FILENAME
BUNDLED_MODEL.parent.mkdir(parents=True, exist_ok=True)
BUNDLED_MODEL.write_bytes(deployment_bytes(AI_MODEL))
OFFLINE_MODULES = ('gemulator.ai.training', 'gemulator.ai.backend._numpy.training')

a = Analysis(
    [str(ENTRY)],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / 'static/index.html'), 'static'),
        (str(ROOT / 'static/app.js'), 'static'),
        (str(ROOT / 'static/styles.css'), 'static'),
        (str(ROOT / 'static/theme.js'), 'static'),
        (str(BUNDLED_MODEL), 'config'),
    ],
    hiddenimports=['numpy'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[*OFFLINE_MODULES, 'scripts', 'tests'],
    noarchive=False,
    optimize=0,
)
modules = {name for name, _, _ in a.pure}
required = {'gemulator.api', 'gemulator.rules', 'gemulator.ai.checkmate.solver', 'gemulator.ai.checkmate.analysis',
            'gemulator.ai.checkmate.parallel',
            'gemulator.ai.mcts.search', 'gemulator.ai.mcts.entity', 'gemulator.ai.mcts.board',
            'gemulator.ai.backend._numpy.inference', 'numpy'}
missing = required - modules
if missing:
    raise RuntimeError(f'Missing game modules in EXE analysis: {sorted(missing)}')
included = {name for name in modules if any(name == root or name.startswith(root + '.') for root in OFFLINE_MODULES)}
if included:
    raise RuntimeError(f'Offline training modules included in EXE analysis: {sorted(included)}')
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Gemulator',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
