"""把 nanoGPT 检查点导出成 HuggingFace AutoModelForCausalLM 兼容目录。

nanoGPT 的 GPT 类本来就是按 HF GPT-2 的参数命名写的，可以近乎 1:1 映射。
有三处必须显式处理：

1. **Conv1D 转置**：HF GPT-2 用 Conv1D，权重形状是 (in, out)；
   nanoGPT 用 nn.Linear，是 (out, in)。c_attn / c_proj / c_fc 需要转置。
   注意 c_proj 在注意力里是方阵，形状对得上但语义是反的，必须按 key 名判断。

2. **bias 置零**：nanoGPT 训练时 bias=False，整个模型 76 个参数张量里没有任何 bias；
   HF 的 GPT2Config 在 transformers 4.57 不接受 bias 参数，模型固定带 73 个 bias。
   零 bias 的 Linear/LayerNorm 与无 bias 数学等价，所以全部填 0。

3. **激活函数**：nanoGPT 用精确 GELU，HF 默认 gelu_new（tanh 近似）。
   必须设 activation_function="gelu"，否则 logits 会有可观测偏差。

导出后做数值校验：同一批 token 上，HF 与 nanoGPT 的 logits 必须一致。
"""

import argparse
import re
import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

ROOT = Path("/mnt/workspace/pretrain")
NANO = ROOT / "nanoGPT"

# HF 侧使用 Conv1D 的权重，需要转置
CONV1D_PATTERN = re.compile(r"\.(c_attn|c_proj|c_fc)\.weight$")


def load_nanogpt_state(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in ck["model"].items()
    }
    return ck["model_args"], sd


def build_hf_model(model_args, nano_sd):
    cfg = GPT2Config(
        vocab_size=model_args["vocab_size"],
        n_positions=model_args["block_size"],
        n_ctx=model_args["block_size"],
        n_embd=model_args["n_embd"],
        n_layer=model_args["n_layer"],
        n_head=model_args["n_head"],
        activation_function="gelu",  # 对齐 nanoGPT 的精确 GELU
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        layer_norm_epsilon=1e-5,
        tie_word_embeddings=True,
        bos_token_id=0,
        eos_token_id=0,
    )
    model = GPT2LMHeadModel(cfg)

    new_sd = {}
    unmatched = []
    for key, target_tensor in model.state_dict().items():
        if key in nano_sd:
            v = nano_sd[key]
            if CONV1D_PATTERN.search(key):
                v = v.t()
        elif key.endswith(".bias"):
            # nanoGPT 无 bias；零 bias 与其数学等价
            v = torch.zeros_like(target_tensor)
        else:
            unmatched.append(key)
            continue
        if v.shape != target_tensor.shape:
            raise RuntimeError(f"shape mismatch {key}: {tuple(v.shape)} vs {tuple(target_tensor.shape)}")
        new_sd[key] = v.half()

    if unmatched:
        raise RuntimeError(f"unmatched keys: {unmatched[:5]}")
    model.load_state_dict(new_sd, strict=True)
    return model


@torch.no_grad()
def verify_equivalence(hf_model, nano_model, ids, device="cuda"):
    """同一批 token 上比较 HF 与 nanoGPT 的 logits。"""
    x = torch.tensor([ids], dtype=torch.long, device=device)
    hf_model = hf_model.to(device).eval()
    nano_model = nano_model.to(device).eval()

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        nano_lg, _ = nano_model(x)
        hf_out = hf_model(x).logits
    # nanoGPT 无 targets 时只算最后一个位置，这里取最后一个位置比较
    a = nano_lg[0, -1].float()
    b = hf_out[0, -1].float()
    diff = (a - b).abs().max().item()
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(NANO / "out-skypile/ckpt.pt"))
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer.json"))
    ap.add_argument("--out", default=str(ROOT / "models/skypile-109m-hf"))
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    model_args, nano_sd = load_nanogpt_state(args.ckpt)
    print("nanoGPT model_args:", model_args)
    print("nanoGPT tensors:", len(nano_sd), "| any bias:", any(k.endswith("bias") for k in nano_sd))

    hf_model = build_hf_model(model_args, nano_sd)
    print("HF keys loaded:", len(hf_model.state_dict()))

    # ---- 数值一致性校验 ----
    if not args.skip_verify and torch.cuda.is_available():
        sys.path.insert(0, str(NANO))
        from model import GPT, GPTConfig  # noqa: E402

        nano_model = GPT(GPTConfig(**model_args))
        nano_model.load_state_dict(nano_sd)

        tok = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer)
        ids = tok.encode("人工智能的发展正在改变世界。", add_special_tokens=False)
        diff = verify_equivalence(hf_model, nano_model, ids)
        print(f"max |logit diff| vs nanoGPT: {diff:.6f}")
        if diff > 0.1:
            raise SystemExit(f"导出结果不一致 (diff={diff:.4f})，请检查权重映射")
        print("equivalence check PASSED")

    # ---- 保存 ----
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(str(out), safe_serialization=True)

    tok = PreTrainedTokenizerFast(
        tokenizer_file=args.tokenizer,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    tok.save_pretrained(str(out))

    n_params = sum(p.numel() for p in hf_model.parameters()) / 1e6
    print(f"saved -> {out}")
    print(f"vocab={tok.vocab_size} params={n_params:.1f}M")


if __name__ == "__main__":
    main()
