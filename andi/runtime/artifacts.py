import json


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def write_maps(path, **arrays):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.partial')
    with pending.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def ensure_json(path, record):
    if path.exists():
        if read_json(path) != record:
            raise ValueError(f'Existing record differs: {path}')
        return
    write_json(path, record)
