class TinygradLayer:
    pass


# `BackendLayer`: what keras >= 3.16 reads from
# `keras_<name>.src.layer`. `Layer`: the older plugin-PoC name.
BackendLayer = TinygradLayer
Layer = TinygradLayer
