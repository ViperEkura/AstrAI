"""Test package for AstrAI.

``__init__.py`` is load-bearing: spawn-based tests (``mp.spawn`` /
``multiprocessing``) re-import their target module by name in the child,
and a plain namespace directory loses that lookup to any other top-level
``tests`` package installed in ``site-packages``. As a regular package,
the repository's own ``tests`` wins because the working directory comes
first on ``sys.path``.
"""
