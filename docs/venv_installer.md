# Private Python installer

`packaging/windows/DarijaVenvSetup.iss` installs a private Python runtime with the application, creates a virtual environment under the application folder, and installs the required GGUF application libraries from a bundled wheelhouse. The user needs no Python, pip or internet connection for installation. The installer requests administrator access for Program Files. Model downloads remain a separate first-run choice.

Python and the virtual environment are private to this application. The launcher changes PATH only for its child process. It does not change the system PATH or register a global Python installation.

## Prepare and compile

On a Windows x64 build machine, prepare a clean, full Python 3.12 x64 runtime with `python.exe`, `pythonw.exe`, `venv` and `ensurepip`. The official Python NuGet package's `tools` directory can be used if it passes the runtime checks. Also prepare a compatible llama.cpp `bin` directory and FFmpeg/FFprobe binaries. Install Inno Setup 6.

```powershell
python scripts/prepare_venv_installer.py --python-runtime C:\PythonRuntime --llama-bin C:\llama\bin --ffmpeg-bin C:\ffmpeg\bin
& 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe' packaging/windows/DarijaVenvSetup.iss
```

The preparation script downloads matching wheels on the build machine and writes `build/venv-payload`. It refuses to overwrite an existing payload. The resulting installer is written under `build/installer`.

Before distributing, include the applicable third-party license notices and verify redistribution rights for the exact runtime binaries. Test installation, launch, model download and uninstall on a clean Windows machine.
