from settings import PATHS
import sys
import time
import uuid

import numpy as np
from arc_bench.engines import seed0_local_backbones as local
from arc_bench.io import read, sha, write


def input_and_roles(ds, branch, model, fold, stage):
    d = PATHS["baseline_inputs"] / ds / branch / model
    if not (d / "READY.json").is_file():
        raise FileNotFoundError(d / "READY.json")
    with np.load(d / f"roles_f{fold}.npz") as z:
        tr = z["outer_train" if stage == "outer" else stage + "_train"]
        te = z["outer_test" if stage == "outer" else stage + "_val"]
        if stage != "outer":
            np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.sort(z["outer_train"]))
    y = np.load(d / "labels.npy")
    g = np.load(d / "isolation_groups.npy", allow_pickle=True)
    assert not (set(g[tr]) & set(g[te]))
    assert set(np.unique(y[tr])) == {0, 1} and len(np.unique(np.r_[tr, te])) == len(tr) + len(te)
    return d, tr, te, y


def fix_arc1(d, ids, fit):
    import torch
    from torch import nn

    net = local.torch_model("arc1").cuda()
    net.load_state_dict(torch.load(fit / "model.pt", map_location="cuda", weights_only=True))
    bns = [m for m in net.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    net.train()
    with np.load(fit / "preprocessing.npz") as state, torch.no_grad():
        for ch in local.chunks(ids, 64):
            x, _ = local.batch_inputs(d, "arc1", ch, dict(state))
            net(torch.as_tensor(np.array(x, copy=True), device="cuda"))
    for m, momentum in zip(bns, momenta):
        m.momentum = momentum
    torch.save(net.eval().state_dict(), fit / "model.pt")
    r = read(fit / "COMPLETE.json")
    r["files"]["model.pt"] = sha(fit / "model.pt")
    write(fit / "COMPLETE.json", r)


def main(ds, branch, model, seed, fold, stage):
    dest = PATHS["output"] / "baseline" / ds / branch / model / f"s{seed}" / f"f{fold}" / stage
    if stage == "corrected":
        from correction import correct

        correct(PATHS["baseline_inputs"] / ds / branch / model, dest.parent, fold, model, ds)
        return
    done = dest / "VERIFIED.json"
    data, train, test, y = input_and_roles(ds, branch, model, fold, stage)
    if done.is_file():
        record = read(done)
        assert record["source_ready_sha256"] == sha(data / "READY.json")
        assert sha(dest / "fit" / record["checkpoint"]) == record["checkpoint_sha256"]
        assert sha(dest / "held_predictions.npz") == record["prediction_sha256"]
        return
    assert not dest.exists(), dest
    if branch == "original" and (
        model in ("fenet", "fusion") or (model == "hydra" and ds == "public")
    ):
        from arc_bench.engines import seed0_backbones as trainer
    else:
        trainer = local
    attempt = dest.with_name(dest.name + ".attempt-" + uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True)
    if model == "arcnet" and ds == "public":
        local.BUDGETS["arcnet"] = dict(local.BUDGETS["arcnet"], lr=0.0001)
    if model == "arcnet" and ds == "self" and branch == "rcr":
        local.BUDGETS["arcnet"] = dict(local.BUDGETS["arcnet"], lr=0.001 if fold == 0 else 0.0001)
    start = time.monotonic()
    fit = attempt / "fit"
    trainer.fit(data, model, train, fit, ds, fold, seed=seed)
    if model == "arc1":
        fix_arc1(data, train, fit)
    fitted = read(fit / "COMPLETE.json")
    assert fitted["seed"] == seed and fitted["fit_indices"] == train.tolist()
    scores = trainer.predict(data, model, test, fit)
    np.savez_compressed(
        attempt / "held_predictions.npz", indices=test, labels=y[test], margin=scores
    )
    checkpoint = fitted["checkpoint"]
    receipt = dict(
        dataset=ds,
        branch=branch,
        model=model,
        seed=seed,
        fold=fold,
        stage=stage,
        checkpoint=checkpoint,
        checkpoint_sha256=sha(fit / checkpoint),
        prediction_sha256=sha(attempt / "held_predictions.npz"),
        rows=len(test),
        source_ready_sha256=sha(data / "READY.json"),
        seconds=round(time.monotonic() - start, 2),
    )
    write(attempt / "VERIFIED.json", receipt)
    attempt.rename(dest)
    print("VERIFIED", receipt, flush=True)


if __name__ == "__main__":
    ds, branch, model, seed, fold, stage = sys.argv[1:]
    main(ds, branch, model, int(seed), int(fold), stage)
