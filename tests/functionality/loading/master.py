import yaml
import os
import sys
import inspect
import importlib.util as imp

def run_tests():
    cfg_dict = dict()
    cwd = os.getcwd()
    script_path = inspect.getfile(inspect.currentframe()) # pyright: ignore[reportArgumentType]
    dir_path = os.path.dirname(script_path)
    cfg_path = os.path.join(dir_path, "cfg.yaml")
    
    with open(cfg_path) as cfg:
        cfg_dict = yaml.load(cfg, yaml.CLoader)
    
    for loader_name, loader_cfg in cfg_dict["Loaders"].items():
        script_path = os.path.join(cwd, loader_cfg["script_path"])
        data_path = os.path.join(cwd, loader_cfg["data_path"])
        spec = imp.spec_from_file_location(loader_name, script_path)
        mod = imp.module_from_spec(spec) # pyright: ignore[reportArgumentType]
        sys.modules[loader_name] = mod
        spec.loader.exec_module(mod)  # type: ignore

if __name__ == "__main__":
    run_tests()