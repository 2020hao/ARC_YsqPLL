"""Self-contained algorithm package; imports do not start training."""
from importlib import import_module

def component(name):
    if not name.isidentifier() or name.startswith("_"):
        raise ValueError("Select a named public component")
    return import_module(__name__ + "." + name)

def __getattr__(name):
    if name == "Model": return component("network").Model
    if name == "DataLoader": return component("data_loader").DataLoader
    raise AttributeError(name)

ROLE = 'core'

def create_model(**kwargs):
    return component("network").Model(**kwargs)
