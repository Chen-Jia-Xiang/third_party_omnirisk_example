"""TensorRT-safe policy invocation helpers."""


def forward_with_contiguous_inputs(policy, depth, mask, velocity, obs):
    """Keep contiguous input buffers alive until the policy call returns."""
    inputs = tuple(value.contiguous() for value in (depth, mask, velocity, obs))
    if inputs[0].data_ptr() == inputs[1].data_ptr():
        raise RuntimeError('depth and mask input buffers must not alias')
    return policy(*inputs)


def upload_policy_inputs(arrays, device):
    """Upload four immutable inputs in one transfer, retaining disjoint views."""
    import numpy as np
    import torch
    arrays=tuple(np.asarray(value,dtype=np.float32) for value in arrays)
    storage=torch.from_numpy(np.concatenate([value.reshape(-1) for value in arrays])).to(
        device,non_blocking=True)
    result=[];offset=0
    for value in arrays:
        result.append(storage[offset:offset+value.size].view(value.shape))
        offset+=value.size
    return tuple(result)
