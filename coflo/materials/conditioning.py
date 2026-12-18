"""Decode material descriptors using fitted intrinsic response parameters."""

import numpy as np


def descriptor_space(d):
    x = np.array(d, dtype=float, copy=True)
    x[:, [0, 2, 9]] = np.log(x[:, [0, 2, 9]])
    return x


def coating_features(x, z):
    # Smooth descriptor conditioning with a linear trend and positive-distance RBFs.
    sq = np.sum((x[:, None]-z[None, :])**2, axis=-1)
    return np.column_stack((np.ones(len(x)), x, np.exp(-sq/(2*2.0**2))))


def decode_coat(checkpoint, d):
    x = (descriptor_space(np.atleast_2d(d))-checkpoint["mean"])/checkpoint["std"]
    field = coating_features(x, checkpoint["descriptors"]) @ checkpoint["weights"]
    return np.maximum(field.reshape(*checkpoint["grid"], 3), 0).astype(np.float32)


def bracket(nodes, x):
    if not nodes[0] <= x <= nodes[-1]:
        raise ValueError(f"Descriptor {x} outside qualified range {nodes[0]} to {nodes[-1]}")
    i = np.searchsorted(nodes,x,side="right").clip(1,len(nodes)-1)-1
    return i, (x-nodes[i])/(nodes[i+1]-nodes[i])


def decode_medium(model, optical, albedo):
    i,t = bracket(model["thickness"],optical)
    f = (1-t)*model["table"][i]+t*model["table"][i+1]
    banks = []
    for x in albedo:
        j,u = bracket(model["albedo"],x)
        banks.append((1-u)*f[...,j]+u*f[...,j+1])
    return np.stack(banks,-1)
