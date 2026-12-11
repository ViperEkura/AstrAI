import os
import re
import shutil
import subprocess
import sys
import sysconfig
import warnings
from pathlib import Path

from setuptools import setup
from setuptools.command.build import build as _build
from setuptools.command.build_ext import build_ext as _build_ext
from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
from setuptools.dist import Distribution as _Distribution

sys.path.insert(0, str(Path(__file__).parent))

#: Spellings accepted for the on/off environment switches (BUILD_FULL_SPEED).
_TRUE_WORDS = frozenset({"1", "on", "true", "yes"})


def _should_build():
    force = os.environ.get("CSRC_KERNELS", "").strip().lower()
    if force == "true":
        return True
    if force == "false":
        return False
    try:
        import torch

        return shutil.which("nvcc") is not None and torch.cuda.is_available()
    except Exception:
        return False


def _cached_jobs(build_dir: Path) -> str | None:
    """Read the resolved ``ASTRAI_JOBS`` value written by CMake configure."""
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    for line in cache.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ASTRAI_JOBS:"):
            value = line.partition("=")[2].strip()
            if value.isdigit() and int(value) > 0:
                return value
    return None


def _build_parallel() -> str:
    """The one parallel level this build uses.

    Deliberately conservative. A CUDA translation unit is a heavy process — nvcc
    plus its own ptxas workers, around 1.5 GB peak — so filling every core with
    them does not buy much wall clock and does make the machine unusable while it
    builds. Two cores stay free and the count is capped, matching the default in
    ``csrc/cmake/options.cmake``, which additionally tightens the CUDA job pool to
    this same number when memory is short.

    CI sets ``BUILD_PARALLEL`` because a multi-architecture wheel costs far more
    per unit than a developer's single-target build.
    """
    for name in ("BUILD_PARALLEL", "CMAKE_BUILD_PARALLEL_LEVEL"):
        raw = os.environ.get(name, "").strip()
        if raw.isdigit() and int(raw) > 0:
            return raw
        if raw:
            warnings.warn(
                f"Ignoring {name}={raw!r}: expected a positive integer",
                stacklevel=3,
            )
    if os.environ.get("BUILD_FULL_SPEED", "").strip().lower() in _TRUE_WORDS:
        return str(os.cpu_count() or 4)
    return str(max(1, min(((os.cpu_count() or 4) - 2) // 2, 8)))


def _torch_prefix():
    """Return the torch install dir (site-packages/torch) used for headers/libs."""
    try:
        import torch

        return str(Path(torch.__file__).parent.resolve())
    except Exception:
        return os.environ.get("TORCH_HOME", "")


def _python_include():
    return sysconfig.get_path("include")


def _python_soabi():
    ext = sysconfig.get_config_var("EXT_SUFFIX") or ""
    for suffix in (".so", ".pyd"):
        if ext.endswith(suffix):
            return ext[1 : -len(suffix)]
    return ext.lstrip(".")


class _CMakeBuildExt(_build_ext):
    def run(self):
        src = Path(__file__).parent
        build_dir = src / "build" / "cmake"
        torch_home = _torch_prefix()
        if not torch_home:
            raise RuntimeError(
                "torch not found; cannot build kernels. "
                "Activate the environment or set TORCH_HOME."
            )

        nvcc_ver = _cuda_toolkit_version()
        torch_cuda = _torch_cuda_version()
        if (
            nvcc_ver is not None
            and torch_cuda is not None
            and nvcc_ver[0] != int(torch_cuda.split(".")[0])
        ):
            warnings.warn(
                f"CUDA version mismatch: nvcc is {nvcc_ver[0]}.{nvcc_ver[1]} "
                f"but torch was built with CUDA {torch_cuda}. "
                f"Install a matching torch wheel.",
                stacklevel=2,
            )

        venv_cmake = Path(sys.executable).parent / (
            "cmake.exe" if sys.platform == "win32" else "cmake"
        )
        cmake = str(venv_cmake) if venv_cmake.is_file() else shutil.which("cmake")
        if cmake is None:
            raise RuntimeError("cmake not found on PATH; install it to build kernels")

        cfg = [
            cmake,
            "-S",
            str(src / "csrc"),
            "-B",
            str(build_dir),
            f"-DTORCH_HOME={torch_home}",
            f"-DPYTHON_INCLUDE_DIR={_python_include()}",
            f"-DPY_SOABI={_python_soabi()}",
            f"-DCMAKE_BUILD_TYPE={os.environ.get('CMAKE_BUILD_TYPE', 'Release')}",
        ]
        arch = os.environ.get("ASTRAI_CUDA_ARCH")
        max_arch = None
        try:
            if arch:
                # Accept a semicolon list ("80;89;120a"); the FP8 gate keys
                # on the maximum, matching the CMake-side validation. The
                # arch-specific 'a' suffix selects a compile pass, never a
                # CC number, so the comparison strips it.
                max_arch = max(
                    int(re.sub(r"[^0-9]", "", a))
                    for a in arch.split(";")
                    if re.sub(r"[^0-9]", "", a)
                )
            else:
                # No env: follow the local GPU (dev iteration — one arch,
                # arch-specific where it matters). The mixed fleet is the
                # explicit release opt-in (ASTRAI_CUDA_ARCH="80;89;120a").
                # With no GPU either, CMake builds no kernel targets at all
                # (there is no arch fallback), so this path may pass None.
                arch = _detect_cuda_arch()
                max_arch = int(re.sub(r"[^0-9]", "", arch)) if arch else None
        except ValueError:
            warnings.warn(
                f"Could not parse ASTRAI_CUDA_ARCH={arch!r}; "
                "FP8 capability will be decided by CMake.",
                stacklevel=2,
            )
        if arch:
            if max_arch is not None and max_arch < 89:
                warnings.warn(
                    f"Native FP8 GEMM disabled: CUDA compute capability {arch} "
                    "requires 89 or newer.",
                    stacklevel=2,
                )
            cfg.append(f"-DASTRAI_CUDA_ARCH={arch}")
        # CUDACXX: a cold-cache configure cannot find nvcc when it is off
        # PATH — and caches the failure.
        # Leave CMAKE_BUILD_PARALLEL_LEVEL unset during configure so
        # options.cmake applies its memory-bounded formula, then reuse the
        # resolved ASTRAI_JOBS for `cmake --build`.
        env = dict(os.environ)
        nvcc = env.get("CUDACXX") or _find_nvcc()
        if nvcc:
            env.setdefault("CUDACXX", nvcc)
            resolved_nvcc = shutil.which(nvcc) or nvcc
            toolkit_root = Path(resolved_nvcc).resolve().parent.parent
            if (
                not env.get("CUDAToolkit_ROOT")
                and (toolkit_root / "include" / "cuda_runtime.h").is_file()
            ):
                cfg.append(f"-DCUDAToolkit_ROOT={toolkit_root}")
        subprocess.run(cfg, check=True, env=env)
        build_env = dict(env)
        build_env["CMAKE_BUILD_PARALLEL_LEVEL"] = (
            _cached_jobs(build_dir) or _build_parallel()
        )
        subprocess.run([cmake, "--build", str(build_dir)], check=True, env=build_env)

        # After compilation finishes, verify mandatory CUDA kernels to confirm build succeeded.
        # CMake may report partial‑target success even if some architecture‑specific kernels are skipped.
        # Prevent editable install from reporting success when critical kernel shared objects are missing.
        lib_dir = src / "astrai" / "extension"
        required = (
            (
                "attention",
                "rotary_emb",
                "swiglu",
                "cross_entropy",
                "gated_deltanet",
                "mla",
            )
            if arch
            else ()
        )
        if max_arch is not None and max_arch >= 80:
            required += ("quantize", "gemm")
        module_suffix = ".pyd" if os.name == "nt" else ".so"
        missing = [
            name
            for name in required
            if not any(lib_dir.glob(f"_C_{name}.*{module_suffix}"))
        ]
        if missing:
            raise RuntimeError(
                "CUDA build completed without some required kernel modules!"
            )


def _find_nvcc():
    """nvcc path: PATH first, then active Python env, bundled cu*, and standard locations."""
    nvcc_name = "nvcc.exe" if os.name == "nt" else "nvcc"
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    venv_nvcc = Path(sys.executable).parent / nvcc_name
    if venv_nvcc.is_file():
        return str(venv_nvcc)
    roots = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    torch_cuda = _torch_cuda_version()
    torch_home = _torch_prefix()
    if torch_home and torch_cuda:
        major = torch_cuda.split(".", 1)[0]
        roots.append(str(Path(torch_home).parent / "nvidia" / f"cu{major}"))
    roots.append("/usr/local/cuda")
    for root in roots:
        if root and (Path(root) / "bin" / nvcc_name).is_file():
            return str(Path(root) / "bin" / nvcc_name)
    return None


def _cuda_toolkit_version():
    nvcc = _find_nvcc()
    if nvcc is None:
        return None
    try:
        out = subprocess.check_output(
            [nvcc, "--version"], stderr=subprocess.STDOUT, text=True
        )
        for line in out.splitlines():
            if "release" in line:
                ver = line.split("release")[1].split(",")[0].strip()
                return tuple(int(x) for x in ver.split("."))
    except Exception:
        pass
    return None


def _detect_cuda_arch():
    """Detect real GPU compute capability via torch (nvidia-smi may be spoofed).

    Returns a token like ``"89"``, ``"103"`` or ``"120a"`` (``None`` if
    unavailable). CC 12.0 gains the arch-specific suffix: the gemm's fp8
    block_scale cell lives only in that pass, and an sm_120 device selects
    the arch-specific image anyway.
    """
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}"
            if arch == "120":
                arch += "a"
            return arch
    except Exception:
        pass
    return None


def _torch_cuda_version():
    try:
        import torch

        return torch.version.cuda
    except Exception:
        return None


class _BinaryDistribution(_Distribution):
    def has_ext_modules(self):
        module_suffix = ".pyd" if os.name == "nt" else ".so"
        return _should_build() or any(
            Path(__file__).parent.glob(f"astrai/extension/_C_*{module_suffix}")
        )


class _NullBuildExt(_build_ext):
    def build_extensions(self):
        pass


class _Build(_build):
    """Run the CMake kernel build as part of setuptools' build lifecycle."""

    def run(self):
        if _should_build():
            self.run_command("build_ext")
        super().run()


class _EditableWheel(_editable_wheel):
    """Run the CMake kernel build for PEP 660 editable installations."""

    def run(self):
        if _should_build():
            self.run_command("build_ext")
        super().run()


cmdclass = {}

if _should_build():
    cmdclass["build_ext"] = _CMakeBuildExt
else:
    cmdclass["build_ext"] = _NullBuildExt

cmdclass["build"] = _Build
cmdclass["editable_wheel"] = _EditableWheel

setup(
    distclass=_BinaryDistribution,
    ext_modules=[],
    cmdclass=cmdclass,
)
