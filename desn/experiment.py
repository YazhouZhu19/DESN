"""Fit fresh DESN parameters to one noisy observation and evaluate after fitting."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .backend import tf, tensorflow
from .brainweb import SHA256, SIGMA, SLICES, canvas, crop, slice_pair
from .model import build_desn
from .objective import VARIANTS, WEIGHT, metrics, objective

STEPS = 50000
LR = 1e-5
BETAS = (0.9, 0.999)


def _write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def _prepare(folder, config):
    """Resume only when the matching configuration and checkpoint are both present."""
    manifest = folder / "config.json"
    latest = tf.train.latest_checkpoint(str(folder))
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Different run in %s. Choose another output directory." % folder)
    elif latest:
        raise ValueError("No config.json for the checkpoint in %s" % folder)
    if not latest and any(path != manifest for path in folder.iterdir()):
        raise ValueError("No valid checkpoint in nonempty run folder %s" % folder)
    if not manifest.exists():
        _write_json(manifest, config)
    return latest


def fit(noisy, folder, steps, seed, variant, ie_gradient, save_every=1000):
    """Only the noisy slice enters the graph. A checkpoint includes Adam's state."""
    if not 1 <= steps <= STEPS or save_every < 1:
        raise ValueError("Invalid step count or checkpoint interval")
    if variant not in VARIANTS or ie_gradient not in ("linear", "none"):
        raise ValueError("Invalid objective")
    target = canvas(noisy)
    fixed = np.random.RandomState(seed).uniform(size=target.shape).astype(np.float32)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    config = {
        "variant": variant, "ie_gradient": ie_gradient if variant == "desn" else None,
        "fixed_input_sha256": _hash(fixed), "target_sha256": _hash(target),
        "tensorflow": tensorflow.__version__, "seed": seed, "learning_rate": LR,
        "betas": list(BETAS), "lambda": WEIGHT if variant == "desn" else 0,
    }
    latest = _prepare(folder, config)

    with tf.Graph().as_default():
        tf.set_random_seed(seed)
        y = build_desn(tf.constant(fixed))
        terms = objective(y, tf.constant(target), variant, ie_gradient)
        step = tf.train.get_or_create_global_step()
        optimizer = tf.train.AdamOptimizer(LR, beta1=BETAS[0], beta2=BETAS[1])
        # A derivative can bypass evaluation of the scalar loss. Make all
        # numerical checks prerequisites of every parameter update.
        gradients = optimizer.compute_gradients(terms["loss"])
        checks = [tf.check_numerics(terms["loss"], "Non-finite DESN objective")]
        checks.extend(tf.check_numerics(g, w.name) for g, w in gradients)
        with tf.control_dependencies(checks):
            checked = [(tf.identity(g), w) for g, w in gradients]
        update = optimizer.apply_gradients(checked, global_step=step)
        saver = tf.train.Saver(max_to_keep=2, save_relative_paths=True)
        session_config = tf.ConfigProto(intra_op_parallelism_threads=4, inter_op_parallelism_threads=1)
        with tf.Session(config=session_config) as session:
            if latest:
                saver.restore(session, latest)
            else:
                session.run(tf.global_variables_initializer())
            start = int(session.run(step))
            if start > steps:
                raise ValueError("Checkpoint is past requested step. Choose another output directory.")
            for k in range(start + 1, steps + 1):
                session.run(update)
                if k % save_every == 0 or k == steps:
                    current = {key: float(v) for key, v in session.run(terms).items()}
                    if not np.isfinite(list(current.values())).all():
                        raise FloatingPointError("Non-finite losses after update %d" % k)
                    saver.save(session, str(folder / "model"), global_step=step, write_meta_graph=False)
                    _write_json(folder / ("loss-%05d.json" % k), current)
                    print("%s  step %d  loss %.6f" % (folder.name, k, current["loss"]), flush=True)
            # Fetch again after the final update, without selecting a step using the reference.
            return crop(session.run(y))


def evaluate(prediction, reference):
    """Use a separate evaluation graph so a clean image cannot enter the optimizer."""
    with tf.Graph().as_default(), tf.Session() as session:
        x = tf.constant(np.clip(prediction, 0, 1)[None, :, :, None], dtype=tf.float32)
        ref = tf.constant(reference[None, :, :, None], dtype=tf.float32)
        return {k: float(v) for k, v in session.run(metrics(x, ref)).items()}


def run_case(volume, modality, row, variant, args):
    z = SLICES[row - 1]
    clean, noisy = slice_pair(volume, z)
    folder = args.output / ("%s-%d-%s" % (modality, row, variant))
    raw = fit(noisy, folder, args.steps, args.seed, variant, args.ie_gradient, args.save_every)
    scores = evaluate(raw, clean)
    report = {
        "modality": modality, "slice": row, "z": z, "variant": variant,
        "steps": args.steps, "volume_sha256": SHA256[modality],
        "noise": "inferred-polar", "sigma": SIGMA, "noisy_sha256": _hash(noisy),
        "model_seed": args.seed, "metrics": scores,
    }
    np.savez_compressed(folder / "images.npz", noisy=noisy, raw=raw, denoised=raw.clip(0, 1))
    _write_json(folder / "result.json", report)
    return report
