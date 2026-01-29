import torch
from .utils import RingComm, update_out_and_lse
from yunchang.kernels import AttnType, select_flash_attn_impl
from typing import Tuple
import torch.distributed as dist

global process_group, attn_type, alibi_slopes, window_size

@torch.library.custom_op("yunchang::_zigzag_ring_flash_attn_skip_kv_forward", mutates_args=(), device_types="cuda")
def zigzag_ring_flash_attn_skip_kv_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    layer_idx: int,
    dropout_p: float=0,
    causal: bool=True,
    softcap: float=0.0,
    deterministic: bool=False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    
    global process_group, attn_type, alibi_slopes, window_size

    assert causal == True, "zigzag ring is meaningless for causal=False"
    comm = RingComm(process_group)

    my_rank = dist.get_rank(process_group)
    ring_size = dist.get_world_size(process_group)

    send_rank = (my_rank + 2) % ring_size
    recv_rank = (my_rank - 2) % ring_size

    if process_group is not None:
        send_rank = dist.get_global_rank(process_group, send_rank)
        recv_rank = dist.get_global_rank(process_group, recv_rank)

    block_seq_len = q.shape[1] // 2
    q1 = q[:, block_seq_len:]

    out = None
    lse = None
    next_k, next_v = None, None

    def forward(q, k, v, causal):
        fn = select_flash_attn_impl(attn_type, stage="fwd-only")
        
        block_out, block_lse = fn(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=True and dropout_p > 0,
        )
        return block_out, block_lse

    for step in range(comm.world_size):
        if step + 1 != comm.world_size:
            # refer to this file: skipkv_pattern.txt
            if step % 2 == layer_idx % 2:
                next_k: torch.Tensor = comm.send_recv(k, send_rank = send_rank, recv_rank = recv_rank)
                next_v: torch.Tensor = comm.send_recv(v, send_rank = send_rank, recv_rank = recv_rank)
                comm.commit()
            elif step == 0:
                next_k: torch.Tensor = comm.send_recv(k)
                next_v: torch.Tensor = comm.send_recv(v)
                comm.commit()
            else:
                pass # no communication

        if step == 0:
            block_out, block_lse = forward(q, k, v, causal=True)
            out, lse = update_out_and_lse(out, lse, block_out, block_lse)
        elif step % 2 == layer_idx % 2 or layer_idx == -1: # Skip blocks
            if step <= comm.rank:
                k0 = k[:, :block_seq_len]
                v0 = v[:, :block_seq_len]
                block_out, block_lse = forward(q, k0, v0, causal=False)
                out, lse = update_out_and_lse(out, lse, block_out, block_lse)
            else:
                block_out, block_lse = forward(q1, k, v, causal=False)
                out, lse = update_out_and_lse(
                    out,
                    lse,
                    block_out,
                    block_lse,
                    slice_=(slice(None), slice(block_seq_len, None)),
                )

        if step + 1 != comm.world_size and (step % 2 == layer_idx % 2 or step == 0):
            comm.wait()
            k = next_k
            v = next_v

    out = out.to(q.dtype)
    lse = lse.squeeze(dim=-1).transpose(1, 2)
    return out, lse

@zigzag_ring_flash_attn_skip_kv_forward.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    layer_idx: int,
    dropout_p: float=0,
    causal: bool=True,
    softcap: float=0.0,
    deterministic: bool=False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    
    bs, sl, nh, d = q.shape
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    lse = torch.empty([bs, sl, nh], dtype=q.dtype, device=q.device)
    return out, lse


def zigzag_ring_flash_attn_skip_kv_backward(
    process_group,
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    softmax_scale,
    layer_idx,
    dropout_p=0,
    causal=True,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    attn_type: AttnType = AttnType.FA,
):
    assert causal == True, "zigzag ring is meaningless for causal=False"
    kv_comm = RingComm(process_group)
    d_kv_comm = RingComm(process_group)

    my_rank = dist.get_rank(process_group)
    ring_size = dist.get_world_size(process_group)

    send_rank = (my_rank + 2) % ring_size
    recv_rank = (my_rank - 2) % ring_size

    if process_group is not None:
        send_rank = dist.get_global_rank(process_group, send_rank)
        recv_rank = dist.get_global_rank(process_group, recv_rank)

    dq, dk, dv = None, None, None
    next_dk, next_dv = None, None
    next_k, next_v = None, None
    dk_comm_buffer, dv_comm_buffer = None, None

    dout1 = dout.chunk(2, dim=1)[1]
    q1 = q.chunk(2, dim=1)[1]
    out1 = out.chunk(2, dim=1)[1]
    softmax_lse1 = softmax_lse.chunk(2, dim=2)[1].contiguous()
    block_seq_len = q.shape[1] // 2

    dq_buffer = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dk_buffer = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    dv_buffer = torch.empty(v.shape, dtype=v.dtype, device=v.device)

    def backward(dout, q, k, v, out, softmax_lse, causal):
        seqlen_q = q.shape[1]
        seqlen_kv = k.shape[1]
        fn = select_flash_attn_impl(attn_type, stage="bwd-only")

        fn(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq_buffer[:, :seqlen_q],
            dk_buffer[:, :seqlen_kv],
            dv_buffer[:, :seqlen_kv],
            dropout_p,
            softmax_scale,
            causal,
            window_size,
            softcap,
            alibi_slopes,
            deterministic,
            rng_state=None,
        )

    for step in range(kv_comm.world_size):
        if step + 1 != kv_comm.world_size:
            if step % 2 == layer_idx % 2:
                next_k = kv_comm.send_recv(k, send_rank = send_rank, recv_rank = recv_rank)
                next_v = kv_comm.send_recv(v, send_rank = send_rank, recv_rank = recv_rank)
                kv_comm.commit()
            elif step == 0:
                next_k = kv_comm.send_recv(k)
                next_v = kv_comm.send_recv(v)
                kv_comm.commit()
            else:
                pass # no communication

        if step == 0:
            backward(dout, q, k, v, out, softmax_lse, causal=True)
            dq = dq_buffer.to(torch.float32)
            dk = dk_buffer.to(torch.float32)
            dv = dv_buffer.to(torch.float32)
        elif step % 2 == layer_idx % 2 or layer_idx == -1: # Skip blocks
            if step <= kv_comm.rank:
                k0 = k[:, :block_seq_len]
                v0 = v[:, :block_seq_len]
                backward(dout, q, k0, v0, out, softmax_lse, causal=False)
                dq += dq_buffer
            else:
                backward(dout1, q1, k, v, out1, softmax_lse1, causal=False)
                # always use the first half in dq_buffer.
                dq[:, block_seq_len:] += dq_buffer[:, :block_seq_len]

            d_kv_comm.wait()
            dk_comm_buffer, dv_comm_buffer = dk, dv
            dk, dv = next_dk, next_dv

            if step <= kv_comm.rank:
                dk[:, :block_seq_len] += dk_buffer[:, :block_seq_len]
                dv[:, :block_seq_len] += dv_buffer[:, :block_seq_len]
            else:
                dk += dk_buffer
                dv += dv_buffer
        else:
            pass
            # d_kv_comm.wait()
            # dk_comm_buffer, dv_comm_buffer = dk, dv
            # dk, dv = next_dk, next_dv

        if step + 1 != kv_comm.world_size and (step % 2 == layer_idx % 2 or step == 0):
            kv_comm.wait()
            k = next_k
            v = next_v

        if step % 2 == layer_idx % 2:
            if step == ring_size - 1 and layer_idx % 2 == 1: # in the last step, the gradient needs to return back to where it originated
                next_dk = d_kv_comm.send_recv(dk, dk_comm_buffer)
                next_dv = d_kv_comm.send_recv(dv, dv_comm_buffer)
                d_kv_comm.commit()
            else:    
                next_dk = d_kv_comm.send_recv(dk, dk_comm_buffer, send_rank = send_rank, recv_rank = recv_rank)
                next_dv = d_kv_comm.send_recv(dv, dv_comm_buffer, send_rank = send_rank, recv_rank = recv_rank)
                d_kv_comm.commit()
        elif step == 0:
            next_dk = d_kv_comm.send_recv(dk, dk_comm_buffer)
            next_dv = d_kv_comm.send_recv(dv, dv_comm_buffer)
            d_kv_comm.commit()
        else:
            pass # no communication

    d_kv_comm.wait()

    # if k.shape[2] != q.shape[2]:
    #     bs, slen, nqh, hdim = q.shape
    #     return dq.to(q.dtype), next_dk.view(bs, slen, k.shape[2], (q.shape[2]//k.shape[2]), hdim).sum(dim=3).to(q.dtype), next_dv.view(bs, slen, v.shape[2], (q.shape[2]//v.shape[2]), hdim).sum(dim=3).to(q.dtype)
    # else:
    return dq.to(q.dtype), next_dk.to(q.dtype), next_dv.to(q.dtype)


class ZigZagRingFlashAttnFuncSkipKV(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        layer_idx,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        group,
        attn_type,
    ):
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        assert alibi_slopes is None
        k = k.contiguous()
        v = v.contiguous()

        # global variables
        global process_group
        import sys
        current_module = sys.modules[__name__]
        current_module.process_group = group
        current_module.attn_type = attn_type
        current_module.alibi_slopes = alibi_slopes
        current_module.window_size = window_size

        out, softmax_lse = zigzag_ring_flash_attn_skip_kv_forward(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            dropout_p=dropout_p,
            layer_idx=layer_idx,
            causal=causal,
            softcap=softcap,
            deterministic=False,
        )
        # this should be out_padded
        ctx.save_for_backward(q, k, v, out, softmax_lse)
        ctx.dropout_p = dropout_p
        ctx.softmax_scale = softmax_scale
        ctx.layer_idx = layer_idx
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.alibi_slopes = alibi_slopes
        ctx.deterministic = deterministic
        ctx.group = group
        ctx.attn_type = attn_type
        return out if not return_softmax else (out, softmax_lse, None)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse = ctx.saved_tensors
        dq, dk, dv = zigzag_ring_flash_attn_skip_kv_backward(
            ctx.group,
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            softmax_scale=ctx.softmax_scale,
            layer_idx=ctx.layer_idx,
            dropout_p=ctx.dropout_p,
            causal=ctx.causal,
            window_size=ctx.window_size,
            softcap=ctx.softcap,
            alibi_slopes=ctx.alibi_slopes,
            deterministic=ctx.deterministic,
            attn_type=ctx.attn_type,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None #14 outputs now since 14 inputs

def zigzag_ring_flash_attn_func_skip_kv(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    layer_idx=-1, # -1 means no skip
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    group=None,
    attn_type: AttnType = AttnType.FA,
    attn_processor=None,
):
    return ZigZagRingFlashAttnFuncSkipKV.apply(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        layer_idx,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        group,
        attn_type,
    )