# -*- mode: python ; coding: utf-8 -*-


from pathlib import Path
from PyInstaller.config import CONF

ROOT = Path(SPECPATH).resolve()
# Select the shared policy or [first, second] JSON embedded in the EXE.
AI_CONFIG = ROOT / 'config/ai_params_best.json'
# A checkout named gemulator can itself look like the gemulator package.
# Stage the script outside that package so analysis searches ROOT first.
ENTRY = Path(CONF['workpath']) / 'entrypoint' / 'main.py'
ENTRY.parent.mkdir(parents=True, exist_ok=True)
ENTRY.write_bytes((ROOT / 'main.py').read_bytes())
PARAMS = ENTRY.parent / 'config' / 'ai_params_bundle.json'
PARAMS.parent.mkdir(parents=True, exist_ok=True)
PARAMS.write_bytes(AI_CONFIG.read_bytes())

a = Analysis(
    [str(ENTRY)],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / 'static/index.html'), 'static'),
        (str(ROOT / 'static/app.js'), 'static'),
        (str(ROOT / 'static/styles.css'), 'static'),
        (str(ROOT / 'static/theme.js'), 'static'),
        (str(PARAMS), 'config'),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'training',
        'scripts',
        'tests',
    ],
    noarchive=False,
    optimize=0,
)
missing = {'gemulator.api', 'gemulator.ai.core', 'gemulator.ai.native', 'gemulator.ai.leaf'} - {name for name, _, _ in a.pure}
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
