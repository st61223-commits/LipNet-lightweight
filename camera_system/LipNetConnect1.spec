import glob

_mingw_dlls = [(p, '.') for p in glob.glob(
    r'C:\Users\Tno\miniconda3\envs\py39\Library\mingw-w64\bin\*.dll')]

_opencv_dlls = [(p, '.') for p in glob.glob(
    r'C:\Users\Tno\miniconda3\envs\py39\Library\bin\opencv_*.dll')]

a = Analysis(
    ['LipNetConnect1.py'],
    pathex=[],
    binaries=_mingw_dlls + _opencv_dlls,
    datas=[],
    hiddenimports=['ultralytics'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['rthook_dll_dirs.py'],
    excludes=['PyQt6', 'PySide2', 'PySide6'],
    noarchive=False,
    optimize=0,
)
_dup_runtime_dll_names = {
    'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
    'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll',
    'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll',
    'concrt140.dll',
}
a.binaries = TOC([
    entry for entry in a.binaries
    if not (
        entry[0].lower().startswith('pyqt5\\qt5\\bin\\')
        and entry[0].lower().rsplit('\\', 1)[-1] in _dup_runtime_dll_names
    )
])

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='LipNetConnect1',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='LipNetConnect1',
)
