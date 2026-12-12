import torch

from thriftcast.bench import PATCH, QUANTILES, BenchModel, Config, run_config, train_flops_per_token


def test_flops_formula_matches_hand_count() -> None:
    # 10M params, 6 layers, width 384, 64 tokens: 6e7 + 12*6*64*384
    assert train_flops_per_token(10_000_000, 6, 384, 64) == 60_000_000 + 1_769_472


def test_output_shape() -> None:
    model = BenchModel(d=32, layers=2, heads=4, tokens=8)
    assert model(torch.randn(3, 8, PATCH)).shape == (3, 8, PATCH * QUANTILES)


def test_attention_is_causal() -> None:
    torch.manual_seed(0)
    model = BenchModel(d=32, layers=2, heads=4, tokens=8).eval()
    x = torch.randn(1, 8, PATCH)
    changed = x.clone()
    changed[:, 5:] += 10.0  # change the future
    with torch.no_grad():
        assert torch.allclose(model(x)[:, :5], model(changed)[:, :5], atol=1e-6)
        assert not torch.allclose(model(x)[:, 5:], model(changed)[:, 5:])


def test_checkpointing_gives_same_output() -> None:
    torch.manual_seed(0)
    model = BenchModel(d=32, layers=2, heads=4, tokens=8)
    x = torch.randn(2, 8, PATCH)
    plain = model(x)
    model.use_checkpointing = True
    assert torch.allclose(plain, model(x))


def test_run_config_on_cpu() -> None:
    row = run_config(Config(d=32, layers=2, heads=4, batch=4, tokens=8), device="cpu",
                     steps=2, warmup=1)
    assert not row["oom"]
    assert row["tokens_per_s"] > 0 and row["tflops"] > 0
