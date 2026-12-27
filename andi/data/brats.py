import numpy as np

MODALITIES = ('FLAIR', 'T1', 'T1ce', 'T2')
VOLUME_SHAPE = (128, 128, 155)


def unpack_mask(packed, shape):
    size = int(np.prod(shape))
    if packed.dtype != np.uint8 or packed.shape != ((size + 7) // 8,):
        raise ValueError('Invalid packed BraTS21 mask')
    return np.unpackbits(packed, count=size).reshape(shape).astype(bool)
