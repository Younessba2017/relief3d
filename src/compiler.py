"""Compilation locale du rasteriseur CPU pour Windows ou Linux."""
from pathlib import Path
import os, subprocess, sys


def build():
    root=Path(__file__).resolve().parents[1]
    out=root/'outputs'/'native'
    out.mkdir(exist_ok=True,parents=True)
    src=root/'src'/'raster.cpp'
    if sys.platform=='win32':
        base=[Path(os.environ[k])/'Microsoft Visual Studio' for k in ['ProgramFiles(x86)','ProgramFiles']]
        found=[p for d in base for p in d.glob('*/*/VC/Auxiliary/Build/vcvars64.bat')]
        if not found:raise RuntimeError('Installer les outils de build Visual C++ x64.')
        script=out/'compiler.cmd'
        script.write_text(f'@echo off\ncall "{sorted(found)[-1]}"\nif errorlevel 1 exit /b 1\ncl /nologo /EHsc /O2 /fp:fast /openmp /std:c++17 /LD "..\\..\\src\\raster.cpp" /Fe:raster.dll\n',encoding='ascii')
        subprocess.run(['cmd.exe','/d','/c','compiler.cmd'],cwd=out,check=True)
    else:
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fopenmp','-fPIC',str(src),'-o','raster.so'],cwd=out,check=True)


if __name__=='__main__':
    build()
