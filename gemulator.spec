# -*- mode: python ; coding: utf-8 -*-


from importlib.util import find_spec
from pathlib import Path
from PyInstaller.config import CONF

ROOT = Path(SPECPATH).resolve()
# Select the checkpoint embedded in the EXE.
AI_MODEL = ROOT / 'config/expert-30u.json.gz'
if find_spec('numpy') is None:
    raise RuntimeError('Install the speedup extra before packaging the EXE.')
# A checkout named gemulator can itself look like the gemulator package.
# Stage the script outside that package so analysis searches ROOT first.
ENTRY = Path(CONF['workpath']) / 'entrypoint' / 'main.py'
ENTRY.parent.mkdir(parents=True, exist_ok=True)
ENTRY.write_bytes((ROOT / 'main.py').read_bytes())
BUNDLED_MODEL = ENTRY.parent / 'config' / 'expert-30u.json.gz'
BUNDLED_MODEL.parent.mkdir(parents=True, exist_ok=True)
BUNDLED_MODEL.write_bytes(AI_MODEL.read_bytes())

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
    excludes=[
        'training',
        'scripts',
        'tests',
        'gemulator.ai.mcts._numpy_training',
    ],
    noarchive=False,
    optimize=0,
)
missing = {'gemulator.api', 'gemulator.ai.mcts.search', 'gemulator.ai.mcts.hierarchical_policy', 'numpy'} - {name for name, _, _ in a.pure}
if missing:
    raise RuntimeError(f'Missing game modules in EXE analysis: {sorted(missing)}')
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
