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


def _should_build():
    force = os.environ.get("CSRC_KERNELS", "").strip().lower()
    if force == "true":
        return True
    if force == "false":
        return False
    try:
        import torch

        return _find_nvcc() is not None and torch.cuda.is_available()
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
    cpus = os.cpu_count() or 4
    reserve = max(2, cpus // 8)
    return str(max(1, min((cpus - reserve) // 2, 32)))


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
        torch_home = _torch_prefix()
        if not torch_home:
            raise RuntimeError(
                "torch not found; cannot build CUDA kernels. "
                "Install `torch`, `setuptools`, and `wheel` into the active "
                "environment first, then run with `--no-build-isolation`, "
                "or set TORCH_HOME."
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
        cmake_ver = _cmake_version(cmake)
        if cmake_ver is not None and cmake_ver < (3, 25, 2):
            ver_str = ".".join(str(x) for x in cmake_ver)
            raise RuntimeError(
                f"CMake >= 3.25.2 is required for CUDA C++20 (found {ver_str} at {cmake}). "
                "Install a newer CMake into your environment (e.g. `uv pip install cmake`)."
            )

        arch = os.environ.get("ASTRAI_CUDA_ARCH", "").strip()
        if not arch:
            # Default: detect all visible GPUs (handles heterogeneous multi-GPU boxes).
            arch = _detect_cuda_arch() or ""
        max_arch = None
        try:
            if arch:
                # Accept a semicolon/comma/space list ("80;89;120a" or "80;89+PTX").
                tokens = [
                    t.split("+", 1)[0] for t in re.split(r"[;,\s]+", arch) if t.strip()
                ]
                nums = [
                    int(re.sub(r"[^0-9]", "", t)) for t in tokens if re.search(r"\d", t)
                ]
                max_arch = max(nums) if nums else None
        except ValueError:
            warnings.warn(
                f"Could not parse ASTRAI_CUDA_ARCH={arch!r}; "
                "FP8 capability will be decided by CMake.",
                stacklevel=2,
            )

        # Isolate CMake cache per (CUDA version, target arch) so switching GPUs or
        # toolkits on a shared tree never contaminates CMakeCache.txt / cuBLAS links.
        if explicit_build := os.environ.get("ASTRAI_BUILD_DIR", "").strip():
            build_dir = Path(explicit_build)
        else:
            cuda_tag = f"cu{nvcc_ver[0]}.{nvcc_ver[1]}" if nvcc_ver else "cu"
            arch_slug = re.sub(r"[^0-9A-Za-z]+", "_", arch).strip("_") or "none"
            build_dir = src / "build" / f"cmake-{cuda_tag}-{arch_slug}"

        cfg = [cmake]
        env = dict(os.environ)
        # On WSL, Windows /mnt/<drive> entries in PATH cause CMake's FindCUDAToolkit
        # to issue tens of thousands of slow 9P stat() calls across NTFS (~150s stall).
        if sys.platform == "linux" and "PATH" in env:
            env["PATH"] = os.pathsep.join(
                p
                for p in env["PATH"].split(os.pathsep)
                if not re.match(r"^/mnt/[a-zA-Z](?:/|$)", p)
            )
        if not env.get("CMAKE_GENERATOR") and _find_ninja():
            cfg.extend(["-G", "Ninja"])
        cfg.extend(
            [
                "-S",
                str(src / "csrc"),
                "-B",
                str(build_dir),
                f"-DTORCH_HOME={torch_home}",
                f"-DPY_SOABI={_python_soabi()}",
                f"-DCMAKE_BUILD_TYPE={os.environ.get('CMAKE_BUILD_TYPE', 'Release')}",
            ]
        )
        if sys.platform == "win32":
            cfg.append(f"-DPYTHON_INCLUDE_DIR={_python_include()}")
        if arch:
            if max_arch is not None and max_arch < 89:
                warnings.warn(
                    f"Native FP8 GEMM disabled: CUDA compute capability {arch} "
                    "requires 89 or newer.",
                    stacklevel=2,
                )
            cfg.append(f"-DASTRAI_CUDA_ARCH={arch}")
        kernels_filter = os.environ.get("ASTRAI_KERNELS", "").strip()
        cfg.append(f"-DASTRAI_KERNELS={kernels_filter or 'all'}")
        # CUDACXX: a cold-cache configure cannot find nvcc when it is off
        # PATH — and caches the failure.
        # Leave CMAKE_BUILD_PARALLEL_LEVEL unset during configure so
        # options.cmake applies its memory-bounded formula, then reuse the
        # resolved ASTRAI_JOBS for `cmake --build`.
        nvcc = _find_nvcc()
        if not nvcc:
            raise RuntimeError(
                "nvcc not found; install a CUDA Toolkit (or set CUDA_HOME / CUDACXX), "
                "or skip CUDA kernels with `CSRC_KERNELS=false`."
            )
        resolved_nvcc = str(Path(shutil.which(nvcc) or nvcc).resolve())
        env["CUDACXX"] = resolved_nvcc
        toolkit_root = Path(resolved_nvcc).parent.parent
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
            )
            if arch
            else ()
        )
        if max_arch is not None and max_arch >= 80:
            required += ("quantize", "gemm")
        if kernels_filter and kernels_filter.lower() != "all":
            selected = {
                tok.strip()
                for tok in re.split(r"[;,\s]+", kernels_filter)
                if tok.strip()
            }
            required = tuple(name for name in required if name in selected)
        module_suffix = ".pyd" if os.name == "nt" else ".so"
        missing = [
            name
            for name in required
            if not any(lib_dir.glob(f"_C_{name}.*{module_suffix}"))
        ]
        if missing:
            raise RuntimeError(
                f"CUDA build completed without required kernel modules: {', '.join(missing)}"
            )


def _find_nvcc():
    """nvcc path: CUDACXX, PATH, active Python env, CUDA_HOME, bundled cu*, and /usr/local/cuda."""
    nvcc_name = "nvcc.exe" if os.name == "nt" else "nvcc"
    cudacxx = os.environ.get("CUDACXX", "").strip()
    if cudacxx:
        resolved = shutil.which(cudacxx)
        if resolved:
            return resolved
        if Path(cudacxx).is_file():
            return cudacxx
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


def _cmake_version(cmake: str):
    try:
        out = subprocess.check_output(
            [cmake, "--version"], stderr=subprocess.STDOUT, text=True
        )
        match = re.search(r"cmake version (\d+)\.(\d+)(?:\.(\d+))?", out, re.IGNORECASE)
        if match:
            return tuple(int(g or 0) for g in match.groups())
    except Exception:
        pass
    return None


def _find_ninja():
    ninja_name = "ninja.exe" if os.name == "nt" else "ninja"
    venv_ninja = Path(sys.executable).parent / ninja_name
    if venv_ninja.is_file():
        return str(venv_ninja)
    return shutil.which("ninja")


def _detect_cuda_arch():
    """Detect compute capabilities across all visible GPUs via torch.

    Returns a semicolon-separated string like ``"89"`` or ``"89;120a"``
    (``None`` if no CUDA device is available). CC 12.0 gains the arch-specific
    ``a`` suffix so sm_120a block-scaled GEMM passes are enabled.
    """
    try:
        import torch

        if torch.cuda.is_available():
            seen = {}
            for idx in range(torch.cuda.device_count()):
                major, minor = torch.cuda.get_device_capability(idx)
                cc = major * 10 + minor
                token = (
                    f"{major}{minor}a"
                    if (major, minor) == (12, 0)
                    else f"{major}{minor}"
                )
                seen[cc] = token
            if seen:
                return ";".join(seen[cc] for cc in sorted(seen))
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
