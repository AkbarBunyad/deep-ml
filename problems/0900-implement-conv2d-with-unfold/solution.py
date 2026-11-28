import torch
import torch.nn.functional as F

def conv2d_via_unfold(x, W, b, stride=1, padding=0):

    # extract dimensions for input and weight tensor
    N, C_in, H, W_in = x.shape
    C_out, _, k_H, k_W = W.shape

    # calculate output spatial dimensions
    H_out = (H + 2*padding - k_H) // stride + 1
    W_out = (W_in + 2*padding - k_W) // stride + 1

    # flatten input and weight
    x_unfolded = F.unfold(
        x, 
        (k_H, k_W), 
        stride=stride, 
        padding=padding)
    W_flat = W.reshape(C_out, C_in * k_H * k_W)

    # matrix multiplication and recover spatial dimensions
    out = W_flat @ x_unfolded
    out = out.reshape(N, C_out, H_out, W_out)
    b = b.reshape(1, C_out, 1, 1)

    # broadcast and add bias
    out = out + b.reshape(1, C_out, 1, 1)

    return out

"""
# a batch of 2 RGB images with shape 3*3
x = torch.randn(2, 3, 3, 3)
# a convolutional layer taking 3 input channels and outputting 16 3*3 filters
W = torch.randn(16, 3, 3, 3)
# adding 1 bias to every filter output
b = torch.randn(16)

conv2d_via_unfold(x, W, b, stride=1, padding=0)
"""