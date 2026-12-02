"""Native Keras ResNet50 binary adaptation, randomly initialized."""

def model_for(keras):
    backbone = keras.applications.ResNet50(
        include_top=False,weights=None,input_shape=(100,100,3),pooling='avg')
    inputs = keras.Input((100,100,3),name='rgb_image')
    values = keras.layers.Rescaling(1/255.,name='rgb_standardization')(inputs)
    values = backbone(values)
    values = keras.layers.Dropout(.5,name='classification_dropout')(values)
    outputs = keras.layers.Dense(2,activation='softmax',name='arc_state')(values)
    return keras.Model(inputs,outputs),backbone
