"""ArcNet Fig. 3 using official Keras components; not author-released code.

Keras 2.3.1 source establishes historical defaults, NOT the authors' version.
No optimizer is implied by the article. Binary output is a project adaptation.
See AUDIT.md for source locations, contradictions and residual assumptions.
"""
from __future__ import annotations


def build_model(classes=2):
    import keras
    if classes not in (2, 8):
        raise ValueError('Use the project binary head or the paper eight-class head')
    inputs = keras.Input((200, 1), dtype='float32', name='current')
    x = inputs
    for i, channels in enumerate((96, 128, 96, 64), 1):
        x = keras.layers.Conv1D(
            channels, 5, strides=1, padding='valid', data_format='channels_last',
            activation='relu', use_bias=True, kernel_initializer='glorot_uniform',
            bias_initializer='zeros', name=f'conv{i}')(x)
        # Fig. 3 dimensions imply 2; prose says 1. Keep the conflict explicit.
        x = keras.layers.MaxPooling1D(2, strides=2, padding='valid',
                                     data_format='channels_last', name=f'pool{i}')(x)
    x = keras.layers.Flatten(data_format='channels_last', name='flatten')(x)
    for i, units in enumerate((64, 32), 1):
        x = keras.layers.Dense(units, activation='relu', use_bias=True,
                               kernel_initializer='glorot_uniform',
                               bias_initializer='zeros', name=f'fc{i}')(x)
    outputs = keras.layers.Dense(classes, activation='softmax', use_bias=True,
                                 kernel_initializer='glorot_uniform',
                                 bias_initializer='zeros', name='output')(x)
    return keras.Model(inputs, outputs, name=f'ArcNet_{classes}_keras_reference')


def compile_model(model, *, optimizer_assumption, initial_lr):
    """Require choices instead of silently presenting an optimizer as a paper fact."""
    import keras
    if optimizer_assumption != 'adam':
        raise ValueError('Only explicit Adam hypothesis implemented; paper unspecified')
    if initial_lr not in (1e-3, 1e-5):
        raise ValueError('Choose method-section 1e-3 or results-section 1e-5')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=initial_lr, beta_1=.9,
                                       beta_2=.999, epsilon=1e-7, amsgrad=False),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=[keras.metrics.CategoricalAccuracy(name='accuracy')],
        jit_compile=False)


def plateau_callback():
    import keras
    return keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', mode='min', factor=.1, patience=10,
        min_delta=1e-4, cooldown=0, min_lr=1e-5)


def transfer_legacy_weights(legacy, reference):
    """For forward equivalence checks only; transpose FC1's feature indexing.

PyTorch flattens [channel,time], Keras [time,channel]. This permutation
preserves the function; neither layout makes the legacy architecture wrong.
"""
    for i, block in enumerate(legacy.blocks, 1):
        layer = block[0]
        reference.get_layer(f'conv{i}').set_weights([
            layer.weight.detach().cpu().numpy().transpose(2, 1, 0),
            layer.bias.detach().cpu().numpy()])
    for name, index in [('fc1', 1), ('fc2', 3), ('output', 5)]:
        layer = legacy.head[index]
        w = layer.weight.detach().cpu().numpy()
        if name == 'fc1':
            w = w.reshape(64, 64, 8).transpose(0, 2, 1).reshape(64, 512)
        reference.get_layer(name).set_weights([w.T, layer.bias.detach().cpu().numpy()])
