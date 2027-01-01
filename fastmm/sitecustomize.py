# With FASTMM_LIB set, patch ost.bindings.WrappedMMAlign as soon as OpenStructure loads it (fastmm_patch.py).
import os, sys
if os.environ.get("FASTMM_LIB"):
    import importlib.abc, importlib.util

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "ost.bindings":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            run = spec.loader.exec_module

            def exec_module(m):
                run(m)
                import fastmm_patch
                fastmm_patch.install(m)
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
