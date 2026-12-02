"""Coefficient compression, reconstruction and 10 x 2 color variants."""
import colorsys
import numpy as np
import pywt
from PIL import Image
LUT = np.array([colorsys.hsv_to_rgb(i/64, 1, 1) for i in range(64)])

def reconstruct_detail(coeffs, level):
    selected=[np.zeros_like(c) for c in coeffs];selected[-level]=coeffs[-level]
    return pywt.waverec(selected,'db4',mode='symmetric')[:2500]

def from_decomposition(x):
    coeffs=pywt.wavedec(x,'db4',mode='symmetric',level=5)
    original=np.concatenate(coeffs[1:]);thr=float(np.sqrt(2*np.log(len(original))*np.median(np.abs(original))))
    compressed=[coeffs[0]]+[np.where(np.abs(v)<thr,0.,v) for v in coeffs[1:]]
    before=np.stack([reconstruct_detail(coeffs,i) for i in range(1,6)])
    after=np.stack([reconstruct_detail(compressed,i) for i in range(1,6)])
    after_coeff=np.concatenate(compressed[1:]);den=float(np.dot(original,original))
    return before,after,{'threshold':thr,'zero_fraction':float(np.mean(after_coeff==0)),
        'energy_ratio':float(np.dot(after_coeff,after_coeff)/den) if den else None,
        'detail_median':float(np.median(np.abs(original))),'detail_count':len(original)}


def hue_shift(rgb,shift):
    hsv=np.array(Image.fromarray(np.asarray(rgb,dtype=np.uint8),mode='RGB').convert('HSV'))
    hsv[:,:,0]=((hsv[:,:,0].astype(np.uint16)+int(shift))%256).astype(np.uint8)
    return np.asarray(Image.fromarray(hsv,mode='HSV').convert('RGB'))


def indexed_image(matrix, shift=0):
    # MATLAB wcodemat defaults to absolute values; Figure 6 shows level 5 on top.
    values = np.abs(matrix[::-1])
    low, high = float(values.min()), float(values.max())
    if not np.isfinite(low+high):
        raise ValueError('Nonfinite detail matrix')
    codes = np.zeros(values.shape, dtype=np.int64)
    if high > low:
        codes = np.minimum(((values-low)/(high-low)*64).astype(np.int64), 63)
    rgb = np.round(255*LUT[(codes+shift)%64]).astype(np.uint8)
    return np.asarray(Image.fromarray(rgb).resize((100,100), Image.Resampling.BILINEAR))

def variants(matrix, seed):
    rng = np.random.default_rng(seed)
    base = indexed_image(matrix)
    images = [base]
    images.extend(indexed_image(matrix, int(v)) for v in rng.integers(1,64,size=4))
    images.extend(hue_shift(base, int(v)) for v in rng.integers(1,256,size=5))
    return np.stack(images)
