"""CPU checks of the deletion mask on a tiny random Qwen3: freezing, hard-mask semantics, export and file round trip."""
import copy

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models.deletion_mask import apply_deletion_mask, bake_deletion_mask, hard_masks, save_deletion_mask

TARGET = "mlp.gate_proj"


def tiny_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
    return Qwen3ForCausalLM(cfg).eval()


def masked(model, **kw):
    return apply_deletion_mask(model, target=TARGET, sharpness=(100.0, 1000.0), total_steps=10, init_sparsity=1 / 64,
                               prior_strength=kw.get("prior", 0.0), activation_norms=kw.get("norms"))


def test_only_logits_train():
    m = tiny_model()
    assert masked(m) == 2
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith("logits") for n in trainable)


def test_hard_mask_zeroes_exactly_the_deleted_weights():
    base = tiny_model()
    m = copy.deepcopy(base)
    masked(m)
    layer = m.model.layers[0].mlp.gate_proj
    with torch.no_grad():
        layer.parametrizations.weight[0].logits.fill_(1.0)
        layer.parametrizations.weight[0].logits[0, :4] = -1.0
    m.eval()
    w = layer.weight
    assert torch.all(w[0, :4] == 0)
    assert torch.equal(w[1:], base.model.layers[0].mlp.gate_proj.weight[1:])


def test_bake_matches_masked_forward_and_restores_plain_linears():
    m = tiny_model()
    masked(m)
    with torch.no_grad():
        for mask in [x for x in m.modules() if hasattr(x, "logits")]:
            mask.logits.copy_(torch.randn_like(mask.logits))
    m.eval()
    ids = torch.randint(0, 128, (2, 8))
    before = m(ids).logits
    bake_deletion_mask(m)
    assert not any(hasattr(mod, "parametrizations") for mod in m.modules())
    assert torch.allclose(before, m(ids).logits, atol=1e-5)


def test_mask_file_round_trip(tmp_path):
    m = tiny_model()
    base = copy.deepcopy(m)
    masked(m)
    with torch.no_grad():
        for mask in [x for x in m.modules() if hasattr(x, "logits")]:
            mask.logits.copy_(torch.randn_like(mask.logits))
    m.eval()
    save_deletion_mask(m, tmp_path)
    bake_deletion_mask(m)
    bake_deletion_mask(base, tmp_path / "deletion_mask.npz")
    for (n1, p1), (_, p2) in zip(m.named_parameters(), base.named_parameters()):
        assert torch.equal(p1, p2), n1


def test_training_mask_is_soft_and_trainable():
    m = tiny_model()
    masked(m)
    m.train()
    ids = torch.randint(0, 128, (2, 8))
    m(ids).logits.sum().backward()
    grads = [p.grad for n, p in m.named_parameters() if n.endswith("logits")]
    assert all(g is not None and g.abs().sum() > 0 for g in grads)
    assert all(not (p.requires_grad and p.grad is not None) for n, p in m.named_parameters() if not n.endswith("logits"))


def test_weight_reg_gradient_matches_autograd():
    import torch
    from halo.models.deletion_mask import DeletionMaskCallback, _masks, apply_deletion_mask

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False))
    apply_deletion_mask(model, target="0", sharpness=(50.0, 50.0), total_steps=10, init_sparsity=0.0,
                        prior_strength=0, activation_norms=None)
    mask = next(iter(_masks(model).values()))
    mask.train()
    w = model[0].parametrizations.weight.original.detach()
    expected = torch.autograd.grad((w * torch.sigmoid(mask.logits * 50.0)).pow(2).sum() * 0.5, mask.logits)[0]
    mask.logits.grad = torch.zeros_like(mask.logits)
    DeletionMaskCallback(model, "/tmp", weight_reg=0.5).on_pre_optimizer_step(None, None, None)
    assert torch.allclose(mask.logits.grad, expected, rtol=1e-4, atol=1e-8)
