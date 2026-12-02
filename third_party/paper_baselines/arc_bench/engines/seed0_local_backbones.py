"""Seven unchanged architectures with explicit arbitrary fit/held-out indices.

Only the new correction runner calls this adapter. No historical runner globals
or checkpoint paths are modified. Raw logits are extracted before softmax.
"""
from functools import lru_cache
from pathlib import Path
import os
import hashlib
import time
import numpy as np
from arc_bench.io import read, write, rows, sha
from .seed0_correction_protocol import BUDGETS


@lru_cache(maxsize=1)
def tensorflow():
    from arc_bench.runtime import tf_gpu
    return tf_gpu(deterministic=True)


@lru_cache(maxsize=32)
def array(data, name):
    spec = read(Path(data)/'arrays.json')[name]
    folder = os.environ.get('ARC_PORTABLE_ARRAYS')
    path = Path(folder) / (spec['sha256'] + '.npy') if folder else Path(spec['path'])
    return np.load(path, mmap_mode='r', allow_pickle=False)


@lru_cache(maxsize=32)
def local_array(data, name):
    return np.load(Path(data)/name, mmap_mode='r', allow_pickle=False)


def source_ids(data, ids):
    return local_array(data, 'source_indices.npy')[ids]


def prepare(data, model):
    from arc_bench.runtime import server_only, torch_gpu
    from arc_bench.data.corrected_seven import validate
    server_only();validate(data)
    data = Path(data);out = data/'features';out.mkdir(exist_ok=False)
    n = len(np.load(data/'labels.npy'));pick = source_ids(data, np.arange(n))
    if model == 'rwham':
        from arc_bench.models.baselines.rwham.preprocessing import rpm
        x = array(data, 'raw_100khz')
        result = np.lib.format.open_memmap(out/'x.npy', mode='w+', dtype=np.uint8, shape=(n, 100, 100))
        for i, source in enumerate(pick):result[i] = rpm(x[source])
    elif model == 'wavelet':
        from arc_bench.models.baselines.wavelet_resnet50.preprocessing import variants, from_decomposition
        specs = read(data/'arrays.json')
        result = np.lib.format.open_memmap(out/'x.npy', mode='w+', dtype=np.uint8, shape=(n, 20, 100, 100, 3))
        if 'images' in specs:
            raise ValueError('Seed0 requires raw wavelet windows; historical random-color images cannot be reused')
        else:
            x = array(data, 'waves');windows = rows(data/'windows.jsonl')
            for i, source in enumerate(pick):
                w = windows[i];a, b, _ = from_decomposition(x[source])
                start = w.get('original_start_sample', w['start_sample'])
                seed = int.from_bytes(hashlib.sha256(f"{w['record_id']}:{start}:0".encode()).digest()[:8], 'big')
                result[i] = np.concatenate((variants(a, seed), variants(b, seed)))
    elif model == 'fenet':
        torch = torch_gpu()
        from matplotlib import colormaps
        from arc_bench.models.baselines.arcfenet.vmd_graph import VMDGraph
        x = array(data, 'fenet_250k');graph = VMDGraph(batch=32, max_iter=500, steps=25)
        result = np.lib.format.open_memmap(out/'x.npy', mode='w+', dtype=np.float32, shape=(n, 3, 100, 100))
        nonconverged = 0
        for start in range(0, n, 32):
            maps, _, _, done = graph.transform(np.asarray(x[pick[start:start+32]]))
            lo, hi = maps.min((1, 2), keepdims=True), maps.max((1, 2), keepdims=True)
            result[start:start+len(maps)] = colormaps['jet']((maps-lo)/np.maximum(hi-lo, 1e-20))[..., :3].transpose(0, 3, 1, 2)
            nonconverged += int((~done).sum())
        write(out/'vmd.json', dict(nonconverged=nonconverged, max_iter=500))
        del graph;torch.cuda.empty_cache()
    elif model == 'hydra':
        torch_gpu()
        from arc_bench.models.baselines.hydra.features import paper_transform
        x = array(data, 'hydra_50k')
        result = np.lib.format.open_memmap(out/'x.npy', mode='w+', dtype=np.float32, shape=(n, 1024))
        for start in range(0, n, 2048):
            result[start:start+2048] = paper_transform(np.asarray(x[pick[start:start+2048]]), device='cuda', seed=0)
    else:
        result = None  # ArcNet is already normalized per window; learned transforms fit below.
    if result is not None:result.flush();del result
    write(out/'READY.json', dict(status='ready', model=model, seed=0,
          data_sha256=sha(data/'READY.json'), files={p.name: sha(p) for p in out.iterdir() if p.is_file()}))


def fitted_preprocessing(data, model, fit, out):
    from arc_bench.runtime import server_only
    server_only()
    y = np.load(data/'labels.npy');groups = np.load(data/'groups.npy')
    if model == 'arc1':
        from scipy.signal import butter, sosfiltfilt
        x = array(data, 'raw_100khz');mapping = source_ids(data, np.arange(len(y)))
        sos = butter(5, 1000, btype='highpass', fs=100000, output='sos')
        keys = np.unique(groups[fit]);bank = [];counts = []
        for key in keys:
            ids = fit[(groups[fit] == key) & (y[fit] == 0)]
            if not len(ids):raise ValueError('No training-normal noise support in group')
            power = np.zeros(1001)
            for start in range(0, len(ids), 256):
                high = sosfiltfilt(sos, np.asarray(x[mapping[ids[start:start+256]]], dtype=float), axis=-1)
                power += np.abs(np.fft.rfft(high, axis=-1)).__pow__(2).sum(axis=0)
            bank.append(power/len(ids));counts.append(len(ids))
        bank = np.asarray(bank)
        state = dict(keys=keys, bank=np.r_[bank, np.average(bank, axis=0, weights=counts)[None]], fit_indices=fit)
    elif model == 'fusion':
        from types import SimpleNamespace
        from arc_bench.models.baselines.arcfusionnet.preprocessing import fit_state
        ids = source_ids(data, np.arange(len(y)))
        loader = SimpleNamespace(temporal=array(data, 'fusion_temporal')[ids],
                                 spectrum=array(data, 'fusion_spectrum')[ids], labels=y)
        state = fit_state(loader, fit, 0)
    else:
        state = dict(fit_indices=fit)
    np.savez(out/'preprocessing.npz', **state)
    return state


def batch_inputs(data, model, ids, state, variant=None):
    data = Path(data)
    if model in ('fenet', 'rwham', 'hydra', 'wavelet'):
        x = local_array(data, 'features/x.npy')
        return np.asarray(x[ids, 0 if variant is None else variant] if model == 'wavelet' else x[ids]), None
    selected = source_ids(data, ids)
    if model == 'arcnet':return np.asarray(array(data, 'inputs')[selected, :, None]), None
    if model == 'arc1':
        from arc_bench.models.baselines.arc1dcnn.preprocessing import wiener
        groups = local_array(data, 'groups.npy')[ids];x = array(data, 'raw_100khz')[selected]
        mapping = {key: i for i, key in enumerate(state['keys'])}
        result = np.empty_like(x, dtype=np.float32)
        for group in np.unique(groups):
            mask = groups == group;result[mask] = wiener(x[mask], state['bank'][mapping.get(group, len(mapping))])
        return result[:, None], None
    x = array(data, 'fusion_temporal')[selected]
    sp = array(data, 'fusion_spectrum')[selected][:, state['harmonic_indices']]
    return (x-state['temporal_mean'])/state['temporal_std'], ((sp-state['spectral_mean'])/state['spectral_std'])[:, None]


def torch_model(model):
    if model == 'arc1':
        from arc_bench.models.baselines.arc1dcnn.network import AuditedArc1DCNN
        return AuditedArc1DCNN()
    if model == 'rwham':
        from arc_bench.models.baselines.rwham.network import RWHAM
        return RWHAM()
    if model == 'fenet':
        from arc_bench.models.baselines.arcfenet.network import Model
    else:
        from arc_bench.models.baselines.arcfusionnet.network import Model
    return Model(extra=0)


def torch_forward(torch, net, model, x, sp):
    a = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.array(x, copy=True), device='cuda')
    if model == 'rwham':
        from matplotlib import colormaps
        from arc_bench.models.baselines.rwham.preprocessing import rgb, PAPER_ROW_ORIGIN
        lut = torch.tensor(colormaps['viridis'](np.arange(256))[:, :3], dtype=torch.float32, device='cuda')
        a = rgb(a, lut, row_origin=PAPER_ROW_ORIGIN)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(model == 'fusion')):
        return net(a, torch.as_tensor(np.array(sp, copy=True), device='cuda')) if model == 'fusion' else net(a)


def chunks(order, size, minimum_two=False):
    batches = [order[i:i+size] for i in range(0, len(order), size)]
    if minimum_two and len(batches[-1]) == 1:
        if len(batches) < 2:raise ValueError('Too few samples for BatchNorm')
        joined = np.r_[batches[-2], batches[-1]]
        batches[-2:] = [joined[:-2], joined[-2:]]
    return batches


def fit(data, model, ids, out, dataset, fold, *, seed=0):
    from arc_bench.runtime import server_only
    server_only();data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter();state = fitted_preprocessing(data, model, ids, out)
    y = np.load(data/'labels.npy');budget = dict(BUDGETS[model])
    if dataset == 'self' and model == 'arcnet' and fold == 2:budget['lr'] = .0001
    if model == 'hydra':
        import torch
        from arc_bench.models.baselines.hydra.transform import SparseScaler
        from arc_bench.models.baselines.hydra.features import fit_l1_hinge
        x, _ = batch_inputs(data, model, ids, state);scaler = SparseScaler()
        z = scaler.fit_transform(torch.from_numpy(x.copy())).numpy()
        w, bias, diagnostic = fit_l1_hinge(z, y[ids], lambda_l1=.001, time_limit=1800,
                                          audit_dir=out/'solver', warmstart_seed=seed)
        state.update(weight=w, intercept=np.asarray(bias), mu=scaler.mu.numpy(),
                     sigma=scaler.sigma.numpy(), epsilon=scaler.epsilon.numpy())
        np.savez(out/'model.npz', **state);checkpoint = 'model.npz'
        write(out/'solver_diagnostic.json', diagnostic)
        if read(out/'solver/certificate.json')['status'] != 'optimal':raise ValueError('HYDRA certificate failed')
    elif model in ('arcnet', 'wavelet'):
        tf, keras = tensorflow();keras.backend.clear_session();keras.utils.set_random_seed(seed)
        from .keras_steps import pin_compute_steps
        with tf.device('/GPU:0'):
            if model == 'arcnet':
                from arc_bench.models.baselines.arcnet.network import build_model
                net = build_model()
            else:
                from arc_bench.models.baselines.wavelet_resnet50.network import model_for
                net, _ = model_for(keras)
            net.compile(optimizer=keras.optimizers.Adam(learning_rate=budget['lr']),
                        loss='categorical_crossentropy' if model == 'arcnet' else 'sparse_categorical_crossentropy',
                        metrics=['accuracy'],
                        jit_compile=False)
        pin_compute_steps(net, tf);history = []
        class Logger(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                loss = float(logs['loss'])
                if not np.isfinite(loss):raise ValueError('Nonfinite training loss')
                history.append(dict(epoch=epoch+1, **{k: float(v) for k, v in logs.items()}))
                write(out/'history.json', history)
        if model == 'arcnet':
            x, _ = batch_inputs(data, model, ids, state)
            net.fit(x, keras.utils.to_categorical(y[ids], 2), epochs=budget['epochs'], batch_size=budget['batch'],
                    shuffle=True, verbose=2, callbacks=[Logger()])
        else:
            n = len(ids)*20
            def generate():
                rng = np.random.default_rng(seed)
                while True:
                    for batch in chunks(rng.permutation(n), budget['batch']):
                        ix = ids[batch//20]
                        yield batch_inputs(data, model, ix, state, batch%20)[0], y[ix]
            ds = tf.data.Dataset.from_generator(generate, output_signature=(
                tf.TensorSpec((None, 100, 100, 3), tf.uint8), tf.TensorSpec((None,), tf.int64)))
            options = tf.data.Options();options.threading.private_threadpool_size = 2
            net.fit(ds.with_options(options).prefetch(2), steps_per_epoch=int(np.ceil(n/budget['batch'])),
                    epochs=budget['epochs'], verbose=2, callbacks=[Logger()])
        if len(history) != budget['epochs']:raise ValueError('Incomplete fixed training budget')
        net.save(out/'model.keras');checkpoint = 'model.keras'
    else:
        from arc_bench.runtime import torch_gpu
        import random
        torch = torch_gpu();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        net = torch_model(model).cuda()
        if model in ('arc1', 'fenet'):
            optimizer = torch.optim.Adam(net.parameters(), lr=budget['lr'], weight_decay=1e-9 if model == 'arc1' else 1e-5)
        elif model == 'rwham':optimizer = torch.optim.SGD(net.parameters(), lr=budget['lr'], momentum=.9)
        else:optimizer = torch.optim.AdamW(net.parameters(), lr=budget['lr'], weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, budget['epochs'], eta_min=1e-6) if model == 'fusion' else None
        # Preserve each historical adapter's shuffle stream, rather than making
        # a new permutation convention for this output-correction experiment.
        generator = torch.Generator().manual_seed(seed + (10000 if model in ('fenet', 'fusion') else 0))
        history = [];loader = None
        if model in ('arc1', 'rwham'):
            from torch.utils.data import DataLoader, TensorDataset, RandomSampler
            ds = TensorDataset(torch.arange(len(ids)))
            kwargs = dict(num_workers=0 if model == 'arc1' else 2, pin_memory=True, generator=generator)
            if model == 'rwham' and len(ids) % budget['batch'] == 1:
                from .batching import MinimumTwoBatchSampler
                sampler = MinimumTwoBatchSampler(RandomSampler(ds, generator=generator), budget['batch'])
                loader = DataLoader(ds, batch_sampler=sampler, **kwargs)
            else:
                loader = DataLoader(ds, batch_size=budget['batch'], shuffle=True, drop_last=False, **kwargs)
        # Noise is fitted above only on ids; cache training transforms once.
        cached = batch_inputs(data, model, ids, state)[0] if model == 'arc1' else None
        input_cache = None
        if model == 'fenet':
            from .training_input_cache import make_fenet_cache
            input_cache = make_fenet_cache(torch, data, ids, y)
            if input_cache is not None:write(out/'INPUT_PIPELINE.json', input_cache.receipt)
        for epoch in range(budget['epochs']):
            net.train();total = 0.
            batches = (v[0].numpy() for v in loader) if loader is not None else chunks(
                torch.randperm(len(ids), generator=generator).numpy(), budget['batch'])
            for positions in batches:
                ix = ids[positions]
                if input_cache is not None and input_cache.active:
                    x, target = input_cache.batch(positions);sp = None
                else:
                    x, sp = (cached[positions], None) if cached is not None else batch_inputs(data, model, ix, state)
                    target = None
                optimizer.zero_grad(set_to_none=True)
                logits = torch_forward(torch, net, model, x, sp)
                if target is None:target = torch.as_tensor(y[ix], device='cuda')
                loss = torch.nn.functional.cross_entropy(logits.float(), target)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                loss.backward();optimizer.step();total += float(loss.detach())*len(ix)
            if scheduler:scheduler.step()
            history.append(dict(epoch=epoch+1, loss=total/len(ids)));write(out/'history.json', history)
        torch.save(net.state_dict(), out/'model.pt');checkpoint = 'model.pt'
    import os, platform
    from arc_bench.runtime import gpu_base
    execution = dict(host=platform.node(), device='authorized_server_cpu' if model == 'hydra' else 'cuda',
                     gpu_uuid=None if model == 'hydra' else gpu_base(),
                     physical_gpu=None if model == 'hydra' else int(os.environ['CUDA_VISIBLE_DEVICES']))
    write(out/'COMPLETE.json', dict(status='complete', model=model, seed=seed, budget=budget, execution=execution,
          training_seconds=time.perf_counter()-started, fit_indices=ids.tolist(), checkpoint=checkpoint,
          files={str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()},
          outer_test_accessed=False, data_sha256=sha(data/'READY.json')))


def predict(data, model, ids, run):
    data, run = Path(data), Path(run);receipt = read(run/'COMPLETE.json')
    for name, digest in receipt['files'].items():
        if sha(run/name) != digest:raise ValueError('Fitted state changed: '+name)
    if sha(data/'READY.json') != receipt['data_sha256']:raise ValueError('Different dataset')
    with np.load(run/'preprocessing.npz') as z:state = dict(z)
    result = [];batch = BUDGETS[model].get('batch', 512)
    if model == 'hydra':
        from arc_bench.runtime import server_only
        from arc_bench.models.baselines.hydra.network import Model
        server_only();net = Model.load(run/'model.npz')
    elif model in ('arcnet', 'wavelet'):
        tf, keras = tensorflow()
        with tf.device('/GPU:0'):
            net = keras.models.load_model(run/'model.keras', compile=False)
            head = net.layers[-1]
            if not isinstance(head, keras.layers.Dense) or head.units != 2:raise ValueError('Binary Dense head required')
            features = keras.Model(net.inputs, head.input)
    else:
        from arc_bench.runtime import torch_gpu
        torch = torch_gpu();net = torch_model(model).cuda()
        net.load_state_dict(torch.load(run/'model.pt', map_location='cpu', weights_only=True));net.eval()
    for ix in chunks(ids, batch):
        x, sp = batch_inputs(data, model, ix, state)
        if model == 'hydra':margin = net.decision_function(x)
        elif model in ('arcnet', 'wavelet'):
            with tf.device('/GPU:0'):
                hidden = features(tf.convert_to_tensor(x), training=False)
                logits = tf.linalg.matmul(hidden, head.kernel)+head.bias
                margin = (logits[:, 1]-logits[:, 0]).numpy()
        else:
            with torch.inference_mode():
                logits = torch_forward(torch, net, model, x, sp).float()
                margin = (logits[:, 1]-logits[:, 0]).cpu().numpy()
        if not np.isfinite(margin).all():raise ValueError('Nonfinite raw margin')
        result.append(margin)
    return np.concatenate(result)
