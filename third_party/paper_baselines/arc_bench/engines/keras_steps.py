"""Preserve the audited GPU placement of Keras numerical steps."""

def pin_compute_steps(model, tf):
    """Keep CPU-only Dataset ops outside GPU scope; pin numerical model steps."""
    for variable in model.trainable_variables:
        if 'GPU:0' not in variable.value.device:
            raise RuntimeError('Trainable model variable is not on the verified GPU')
    for name in ('train_step', 'test_step', 'predict_step'):
        original = getattr(model, name)

        def gpu_step(*args, _original=original, **kwargs):
            with tf.device('/GPU:0'):
                return _original(*args, **kwargs)

        setattr(model, name, gpu_step)
