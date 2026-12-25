"""Compile kernels.py with Codon: python native/build.py

Reads Codon from $CODON_DIR, or else from native/codon. Needs ld on Linux and the MSVC Build Tools
on Windows.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
CODON = Path(os.environ.get("CODON_DIR", HERE / "codon")).resolve()


def link_command(object_file):
    libraries = CODON / "lib" / "codon"
    if sys.platform != "win32":
        # Without --eh-frame-hdr a wrong argument aborts Python instead of raising TypeError.
        return ["ld", "-shared", "--eh-frame-hdr", "-o", HERE / "_kernels.so", object_file,
                f"-L{libraries}", "-rpath", libraries, "--no-as-needed", "-lcodonrt", "-lcodonc"]
    tools = max(Path(os.environ["ProgramFiles(x86)"]).glob(
        "Microsoft Visual Studio/*/*/VC/Tools/MSVC/*"))
    # No entry point or default libraries, so the Windows SDK is not needed.
    return [tools / "bin/Hostx64/x64/link.exe", "/nologo", "/DLL", "/NOENTRY", "/NODEFAULTLIB",
            f"/OUT:{HERE / '_kernels.pyd'}", "/EXPORT:PyInit__kernels", object_file,
            f"/LIBPATH:{libraries}", f"/LIBPATH:{Path(sys.base_prefix) / 'libs'}",
            f"/LIBPATH:{tools / 'lib/x64'}", "codonrt.lib", "codonc.lib",
            f"python3{sys.version_info.minor}.lib", "vcruntime.lib", "msvcrt.lib"]


def main():
    object_file = HERE / "_kernels.o"
    position = [] if sys.platform == "win32" else ["--relocation-model=pic"]
    subprocess.run([CODON / "bin" / "codon", "build", "-release", "-pyext", *position,
                    "-module", "_kernels", "-o", object_file, HERE / "kernels.py"], check=True)
    subprocess.run(link_command(object_file), check=True)


if __name__ == "__main__":
    main()
