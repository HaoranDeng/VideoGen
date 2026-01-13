import math
import torch
from dataclasses import dataclass, field
from collections import defaultdict
import ftfy
from diffusers.pipelines.wan import pipeline_wan
pipeline_wan.ftfy = ftfy
from diffusers import WanPipeline

@dataclass
class AttnTopKStats:
    k: int = 256
    records : list = field(default_factory=list)

    def add(self, name: str, probs: torch.Tensor):
        with torch.no_grad():
            B, H, Q, K = probs.shape
            k_eff = min(self.k, K)
            
            topk_sum = torch.topk(probs, k_eff, dim=-1).values.sum().item()
            sum_all = probs.sum().item()
            
            self.records.append({
                "name": name,
                "shape": (B, H, Q, K),
                "k_eff": k_eff,
                "ratio": topk_sum / sum_all if sum_all != 0 else float("nan"),
            })
class AttnProcessorWithTopK:
    """Processor for WanAttention to collect top-k attention statistics."""
    
    def __init__(self, stats: AttnTopKStats, name: str):
        self.stats = stats
        self.name = name

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, 
                 attention_mask=None, rotary_emb=None, **kwargs):
        B, Q, C = hidden_states.shape
        encoder_hidden_states = encoder_hidden_states or hidden_states

        # Projections
        query, key, value = attn.to_q(hidden_states), attn.to_k(encoder_hidden_states), attn.to_v(encoder_hidden_states)

        # Optional normalization
        for norm_attr in ["norm_q", "q_norm"]:
            if norm := getattr(attn, norm_attr, None):
                query = norm(query)
                break
        
        for norm_attr in ["norm_k", "k_norm"]:
            if norm := getattr(attn, norm_attr, None):
                key = norm(key)
                break

        # Multi-head attention reshape
        heads = getattr(attn, "heads", None) or getattr(attn, "num_heads")
        head_dim = C // heads
        
        query = query.view(B, Q, heads, head_dim).transpose(1, 2)
        key = key.view(B, -1, heads, head_dim).transpose(1, 2)
        value = value.view(B, -1, heads, head_dim).transpose(1, 2)

        # Optional rotary embedding
        if rotary_emb:
            for rope_attr in ["apply_rotary_emb", "_apply_rotary_emb"]:
                if apply_rope := getattr(attn, rope_attr, None):
                    query, key = apply_rope(query, key, rotary_emb)
                    break

        # Attention computation
        scale = getattr(attn, "scale", 1.0 / math.sqrt(head_dim))
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        
        if attention_mask is not None:
            scores += attention_mask

        probs = torch.softmax(scores, dim=-1)
        self.stats.add(self.name, probs)
        
        hidden_states = torch.matmul(probs, value).transpose(1, 2).reshape(B, Q, -1)

        # Output projection
        to_out = getattr(attn, "to_out", None) or getattr(attn, "proj_out", None) or getattr(attn, "out_proj", None)
        if to_out:
            if hasattr(to_out, '__iter__') and not isinstance(to_out, torch.nn.Module):
                for layer in to_out:
                    hidden_states = layer(hidden_states)
            else:
                hidden_states = to_out(hidden_states)

        return hidden_states


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = WanPipeline.from_pretrained(
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)

    stats = AttnTopKStats(k=624)
    
    # Replace attention processors
    num_replaced = sum(1 for name, module in pipe.transformer.named_modules() 
                      if hasattr(module, "set_processor") and hasattr(module, "processor") 
                      and (module.set_processor(AttnProcessorWithTopK(stats, name)), True)[1])
    
    print(f"Replaced attention processors: {num_replaced}")

    pipe(
        prompt="A cinematic shot of a small robot walking in the rain, reflections on the street, shallow depth of field.",
        num_frames=12,
        guidance_scale=5.0,
        num_inference_steps=4,
    )

    print_statistics(stats)

def print_statistics(stats):
    recs = stats.records
    print(f"\nCaptured attention calls: {len(recs)}")
    
    if not recs:
        print("No attention records captured.")
        return

    ratios = torch.tensor([r["ratio"] for r in recs])
    print(f"\nTop-{stats.k} ratio (across all modules): mean={ratios.mean():.6f}, "
          f"p50={ratios.median():.6f}, min={ratios.min():.6f}, max={ratios.max():.6f}")

    # Group by layer
    layer_stats = defaultdict(list)
    for r in recs:
        parts = r['name'].split('.')
        if len(parts) >= 2:
            layer_key = '.'.join(parts[:2])
            layer_stats[layer_key].append(r)
    
    print(f"\nDetailed statistics per layer:")
    for layer_key in sorted(layer_stats.keys(), key=lambda x: int(x.split('.')[-1]) if x.split('.')[-1].isdigit() else 0):
        layer_recs = layer_stats[layer_key]
        layer_ratios = torch.tensor([r["ratio"] for r in layer_recs])
        unique_modules = set(r['name'] for r in layer_recs)
        
        print(f"\n{layer_key}: {len(layer_recs)} records, {len(unique_modules)} unique modules")
        print(f"  Top-{stats.k} ratio: mean={layer_ratios.mean():.6f}, "
              f"p50={layer_ratios.median():.6f}, min={layer_ratios.min():.6f}, max={layer_ratios.max():.6f}")
        
        for module_name in sorted(unique_modules):
            module_recs = [r for r in layer_recs if r['name'] == module_name]
            module_ratio = torch.tensor([r["ratio"] for r in module_recs]).mean().item()
            count = len(module_recs)
            shape, k_eff = module_recs[0]['shape'], module_recs[0]['k_eff']
            print(f"    {module_name} ({count} calls): shape={shape} k_eff={k_eff} avg_ratio={module_ratio:.6f}")

if __name__ == "__main__":
    main()
