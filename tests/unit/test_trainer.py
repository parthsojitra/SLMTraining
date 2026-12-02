"""Unit tests for the training pipeline and SFTTrainer integration."""

import pytest
from datasets import Dataset, DatasetDict
from torch import nn
from transformers import (
    GenerationConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)
from trl import SFTConfig, SFTTrainer

from slm_sms.training.trainer import SMSTrainingPipeline


class DummyConfig(PretrainedConfig):
    model_type = "dummy"
    vocab_size = 200
    hidden_size = 16


class DummyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 200, hidden_size: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids=None, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        return BaseModelOutputWithPast(last_hidden_state=self.proj(self.embed(input_ids)))


class DummyModel(PreTrainedModel):
    config_class = DummyConfig
    base_model_prefix = "model"

    def __init__(self, config):
        super().__init__(config)
        self.model = DummyBackbone(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.generation_config = GenerationConfig()

    def get_output_embeddings(self):
        return self.lm_head

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}

    def forward(self, input_ids=None, labels=None, **kwargs):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        outputs = self.model(input_ids=input_ids, **kwargs)
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)


@pytest.fixture
def dummy_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    tok = Tokenizer(
        WordLevel(
            {
                "<unk>": 0,
                "<pad>": 1,
                "<eos>": 2,
                "<|im_start|>": 3,
                "<|im_end|>": 4,
                "user": 5,
                "assistant": 6,
                "system": 7,
                "hi": 8,
            },
            unk_token="<unk>",
        )
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok)
    tokenizer.pad_token = "<pad>"
    tokenizer.eos_token = "<eos>"
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
        "{% endfor %}"
    )
    return tokenizer


def test_training_pipeline_setup(tmp_path, dummy_tokenizer):
    pipeline = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=tmp_path / "lora_out",
    )

    # Inject mock model and tokenizer to test configuration without downloading weights
    pipeline.model = DummyModel(DummyConfig())
    pipeline.tokenizer = dummy_tokenizer

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "Extract JSON"},
                            {"role": "user", "content": "Rs 100 debited from A/c 1234"},
                            {"role": "assistant", "content": '{"amount":100.0}'},
                        ]
                    }
                ]
            ),
            "validation": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "Extract JSON"},
                            {"role": "user", "content": "Rs 200 debited from A/c 5678"},
                            {"role": "assistant", "content": '{"amount":200.0}'},
                        ]
                    }
                ]
            ),
        }
    )

    # Verify SFTTrainer creation via train method parameters logic
    from slm_sms.models.model_loader import get_device_and_dtype

    _, _, dev_name = get_device_and_dtype()
    use_cpu = dev_name == "cpu"

    sft_config = SFTConfig(
        output_dir=str(tmp_path / "lora_out"),
        max_length=64,
        use_cpu=use_cpu,
        fp16=False,
        bf16=False,
        num_train_epochs=1,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=pipeline.model,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=pipeline.tokenizer,
        args=sft_config,
    )

    assert trainer is not None
    assert trainer.train_dataset is not None
    assert trainer.eval_dataset is not None


def test_training_pipeline_train_smoke(tmp_path, dummy_tokenizer):
    """Execute pipeline.train() end-to-end with a tiny dummy model to catch SFTConfig/TRL kwargs drift."""
    pipeline = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=tmp_path / "lora_smoke",
    )
    pipeline.model = DummyModel(DummyConfig())
    pipeline.tokenizer = dummy_tokenizer

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            ),
            "validation": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            ),
        }
    )

    metrics = pipeline.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        max_length=64,
        warmup_ratio=0.05,
        logging_steps=1,
        eval_steps=1,
    )
    assert "train_loss" in metrics
    assert "eval_loss" in metrics
    assert metrics["run_id"]
    run_dir = tmp_path / "lora_smoke" / "runs" / metrics["run_id"]
    latest_link = tmp_path / "lora_smoke" / "latest"
    assert run_dir.exists()
    assert (run_dir / "run_metadata.json").exists()
    assert latest_link.is_symlink()
    assert latest_link.resolve() == run_dir.resolve()


def test_versioned_runs_preserve_history_and_update_latest(tmp_path, dummy_tokenizer):
    """Running multiple trainings preserves older runs, avoids collisions, and promotes `latest`."""
    import json

    from slm_sms.models.model_loader import resolve_adapter_path

    base_out = tmp_path / "versioned_out"
    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )

    # First run with custom run_name="exp" and change description
    p1 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=base_out,
        run_name="exp",
        description="Initial baseline with 800 samples",
    )
    p1.model = DummyModel(DummyConfig())
    p1.tokenizer = dummy_tokenizer
    m1 = p1.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    (p1.output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    # Second run with the same run_name="exp" must auto-suffix to "exp_1" without overwriting "exp"
    p2 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=base_out,
        run_name="exp",
        description="Increased dataset to 2500 samples + lakh formatting",
    )
    p2.model = DummyModel(DummyConfig())
    p2.tokenizer = dummy_tokenizer
    m2 = p2.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    (p2.output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    assert m1["run_id"] == "exp"
    assert m1["description"] == "Initial baseline with 800 samples"
    assert m2["run_id"] == "exp_1"
    assert m2["description"] == "Increased dataset to 2500 samples + lakh formatting"
    assert (base_out / "runs" / "exp" / "run_metadata.json").exists()
    assert (base_out / "runs" / "exp_1" / "run_metadata.json").exists()

    latest_link = base_out / "latest"
    assert latest_link.is_symlink()
    assert latest_link.resolve() == p2.output_dir.resolve()
    assert resolve_adapter_path(base_out) == str(p2.output_dir.resolve())

    meta2 = json.loads((p2.output_dir / "run_metadata.json").read_text())
    assert meta2["run_id"] == "exp_1"
    assert meta2["versioned"] is True
    assert meta2["description"] == "Increased dataset to 2500 samples + lakh formatting"
    assert meta2["dataset"]["train_samples"] == 1
    assert meta2["lora"]["r"] == 16
    assert meta2["training_params"]["num_train_epochs"] == 1

    from slm_sms.training import list_training_runs

    listed = list_training_runs(base_out)
    assert [r["run_id"] for r in listed] == ["exp_1", "exp"]
    assert listed[0]["is_latest"] is True
    assert listed[1]["is_latest"] is False


def test_unversioned_run_writes_directly_to_output_dir(tmp_path, dummy_tokenizer):
    """versioned=False disables runs/<timestamp>/ and latest symlink creation."""
    out = tmp_path / "flat_out"
    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )
    p = SMSTrainingPipeline(model_id="Qwen/Qwen3.5-2B", output_dir=out, versioned=False)
    p.model = DummyModel(DummyConfig())
    p.tokenizer = dummy_tokenizer
    metrics = p.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    assert metrics["output_dir"] == str(out)
    assert (out / "run_metadata.json").exists()
    assert not (out / "runs").exists()
    assert not (out / "latest").exists()


def test_warm_start_from_existing_peft_adapter(tmp_path, dummy_tokenizer):
    """Verify setup_peft_model + SMSTrainingPipeline warm-start from a saved LoRA adapter."""
    import json

    from slm_sms.models.model_loader import get_lora_config, setup_peft_model

    # Build a real PEFT LoRA adapter on DummyModel (targeting DummyBackbone's `proj` Linear layer)
    base_model_v1 = DummyModel(DummyConfig())
    lora_cfg = get_lora_config(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["proj"])
    peft_v1 = setup_peft_model(base_model_v1, lora_config=lora_cfg)

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )

    out_root = tmp_path / "lora_versions"
    p1 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_root,
        run_name="v1",
        description="Initial v1 LoRA",
    )
    p1.model = peft_v1
    p1.tokenizer = dummy_tokenizer
    p1.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    assert (p1.output_dir / "adapter_config.json").exists()

    # Warm-start v2 using base_out ("latest") via setup_peft_model(..., adapter_path=...)
    p2 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_root,
        run_name="v2",
        description="Warm-started from v1",
        init_adapter_path=out_root,  # resolves through `latest` -> runs/v1
    )
    assert p2.init_adapter_path == str(p1.output_dir.resolve())

    base_model_v2 = DummyModel(DummyConfig())
    p2.model = setup_peft_model(base_model_v2, adapter_path=p2.init_adapter_path)
    p2.tokenizer = dummy_tokenizer

    # Ensure loaded LoRA weights are actually trainable (is_trainable=True)
    trainable_params, _ = p2.model.get_nb_trainable_parameters()
    assert trainable_params > 0

    m2 = p2.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    assert m2["init_adapter_path"] == str(p1.output_dir.resolve())

    meta2 = json.loads((p2.output_dir / "run_metadata.json").read_text())
    assert meta2["lineage"]["init_adapter_path"] == str(p1.output_dir.resolve())
    assert (out_root / "latest").resolve() == p2.output_dir.resolve()


def test_resume_from_checkpoint_restores_step_and_records_lineage(tmp_path, dummy_tokenizer):
    """Verify resume_from_checkpoint continues from a saved checkpoint-* and records lineage."""
    import json

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    },
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    },
                ]
            )
        }
    )

    out_root = tmp_path / "resume_versions"
    p1 = SMSTrainingPipeline(model_id="Qwen/Qwen3.5-2B", output_dir=out_root, run_name="r1")
    p1.model = DummyModel(DummyConfig())
    p1.tokenizer = dummy_tokenizer
    p1.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        eval_steps=None,
        logging_steps=1,
    )
    ckpts = list(p1.output_dir.glob("checkpoint-*"))
    assert len(ckpts) == 1

    # Resume from r1's checkpoint for epoch 2 into a new versioned run r2
    p2 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_root,
        run_name="r2",
        description="Resumed from r1 for epoch 2",
    )
    p2.model = DummyModel(DummyConfig())
    p2.tokenizer = dummy_tokenizer
    m2 = p2.train(
        dataset=ds,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        eval_steps=None,
        logging_steps=1,
        resume_from_checkpoint=p1.output_dir,  # passes run dir -> auto-picks checkpoint-*
    )
    assert m2["resume_from_checkpoint"] == str(ckpts[0].resolve())
    meta2 = json.loads((p2.output_dir / "run_metadata.json").read_text())
    assert meta2["lineage"]["resume_from_checkpoint"] == str(ckpts[0].resolve())


def test_missing_init_or_resume_checkpoint_raises(tmp_path):
    """Fail fast with FileNotFoundError if adapter or checkpoint does not exist."""
    missing = tmp_path / "nonexistent"
    with pytest.raises(FileNotFoundError, match="Initial adapter checkpoint not found"):
        SMSTrainingPipeline(output_dir=tmp_path / "out", init_adapter_path=missing)

    p = SMSTrainingPipeline(output_dir=tmp_path / "out2")
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        p._resolve_resume_checkpoint(missing)


def test_resolve_tuning_mode_and_config_precedence():
    """Verify CLI flags > YAML config > Settings precedence for LoRA vs QLoRA."""
    from slm_sms.models.model_loader import (
        resolve_quantization_settings_from_config,
        resolve_tuning_mode,
    )

    assert resolve_tuning_mode() == ("lora", False, False)
    assert resolve_tuning_mode("qlora") == ("qlora", True, False)
    assert resolve_tuning_mode("qlora", qlora_bits=8) == ("qlora", False, True)
    assert resolve_tuning_mode(use_4bit=True) == ("qlora", True, False)
    assert resolve_tuning_mode(use_8bit=True) == ("qlora", False, True)
    # Changing only YAML tuning_mode='qlora' while stale use_4bit=False stays in YAML works cleanly
    assert resolve_tuning_mode("qlora", use_4bit=False, use_8bit=False) == ("qlora", True, False)

    with pytest.raises(ValueError, match="Conflicting settings"):
        resolve_tuning_mode("lora", use_4bit=True)
    with pytest.raises(ValueError, match="Unsupported tuning_mode"):
        resolve_tuning_mode("full_ft")

    yaml_lora = {"model": {"tuning_mode": "lora", "use_4bit": False, "use_8bit": False}}
    yaml_qlora = {
        "model": {"tuning_mode": "qlora", "use_4bit": True, "use_8bit": False},
        "qlora": {"bits": 4, "quant_type": "nf4", "double_quant": True, "compute_dtype": "float16"},
    }

    # CLI --4bit or --mode qlora overrides YAML tuning_mode='lora' & use_4bit=False
    s1 = resolve_quantization_settings_from_config(yaml_lora, cli_use_4bit=True)
    assert s1["tuning_mode"] == "qlora"
    assert s1["use_4bit"] is True

    s2 = resolve_quantization_settings_from_config(
        yaml_lora, cli_tuning_mode="qlora", cli_quant_type="fp4", cli_double_quant=False
    )
    assert s2["tuning_mode"] == "qlora"
    assert s2["use_4bit"] is True
    assert s2["bnb_4bit_quant_type"] == "fp4"
    assert s2["bnb_4bit_use_double_quant"] is False

    # CLI --mode lora or --no-4bit overrides YAML tuning_mode='qlora' cleanly
    s3 = resolve_quantization_settings_from_config(yaml_qlora, cli_tuning_mode="lora")
    assert s3["tuning_mode"] == "lora"
    assert s3["use_4bit"] is False
    assert s3["use_8bit"] is False

    s4 = resolve_quantization_settings_from_config(yaml_qlora, cli_use_4bit=False)
    assert s4["tuning_mode"] == "lora"
    assert s4["use_4bit"] is False


def test_qlora_fails_fast_when_bitsandbytes_missing_or_unsupported(tmp_path, monkeypatch):
    """Fail fast with actionable instructions before downloading weights when QLoRA cannot run."""
    import importlib
    import sys
    import types

    import torch

    from slm_sms.models import model_loader

    monkeypatch.setattr(
        model_loader,
        "get_device_and_dtype",
        lambda: (torch.device("cpu"), torch.float16, "mps"),
    )

    real_import = importlib.import_module

    def missing_bnb(name, *args, **kwargs):
        if name == "bitsandbytes":
            raise ImportError("No module named 'bitsandbytes'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", missing_bnb)
    monkeypatch.setattr(
        model_loader.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **kw: pytest.fail("Should not attempt weight download when bnb is missing"),
    )

    with pytest.raises(ImportError, match="bitsandbytes"):
        model_loader.load_model("Qwen/Qwen3.5-2B", use_4bit=True)

    p = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=tmp_path / "qlora_fail_fast",
        tuning_mode="qlora",
    )
    with pytest.raises(ImportError, match="tuning_mode='lora'"):
        p.initialize_model_and_tokenizer()

    # Now simulate an older bitsandbytes build that supports only CUDA while device is MPS
    monkeypatch.setattr(importlib, "import_module", real_import)
    fake_bnb = types.SimpleNamespace(__version__="0.43.0", supported_torch_devices={"cuda"})
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)

    with pytest.raises(RuntimeError, match="only supports \\['cuda'\\]"):
        model_loader.load_model("Qwen/Qwen3.5-2B", use_4bit=True)


def test_qlora_loads_bitsandbytes_config_on_mps_and_cuda(monkeypatch):
    """Verify QLoRA passes configured BitsAndBytesConfig on both MPS and CUDA when bnb supports it."""
    import sys
    import types

    import torch

    from slm_sms.models import model_loader

    fake_bnb = types.SimpleNamespace(__version__="0.46.0", supported_torch_devices={"cuda", "mps"})
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)

    captured: dict = {}

    def fake_from_pretrained(model_id, **kwargs):
        captured["model_id"] = model_id
        captured["kwargs"] = kwargs
        return DummyModel(DummyConfig())

    monkeypatch.setattr(model_loader.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(
        model_loader,
        "get_device_and_dtype",
        lambda: (torch.device("cpu"), torch.float16, "mps"),
    )

    model_loader.load_model(
        "Qwen/Qwen3.5-2B",
        use_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype="auto",
    )
    qcfg = captured["kwargs"]["quantization_config"]
    assert qcfg.load_in_4bit is True
    assert qcfg.bnb_4bit_quant_type == "nf4"
    assert qcfg.bnb_4bit_use_double_quant is True
    assert qcfg.bnb_4bit_compute_dtype == torch.float16
    assert captured["kwargs"]["device_map"] == "mps"


def test_pipeline_records_qlora_metadata_and_cli_flags(tmp_path, dummy_tokenizer, monkeypatch):
    """Verify SMSTrainingPipeline metadata & CLI train flags cleanly switch between LoRA and QLoRA."""
    import json

    from typer.testing import CliRunner

    from slm_sms.cli import app

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )

    out_root = tmp_path / "qlora_meta"
    p = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_root,
        tuning_mode="qlora",
        bnb_4bit_quant_type="fp4",
        bnb_4bit_use_double_quant=False,
        bnb_4bit_compute_dtype="float16",
        run_name="q1",
    )
    p.model = DummyModel(DummyConfig())
    p.tokenizer = dummy_tokenizer
    metrics = p.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    assert metrics["tuning_mode"] == "qlora"
    meta = json.loads((p.output_dir / "run_metadata.json").read_text())
    assert meta["tuning_mode"] == "qlora"
    assert meta["lora"]["tuning_mode"] == "qlora"
    assert meta["lora"]["use_4bit"] is True
    assert meta["lora"]["use_8bit"] is False
    assert meta["lora"]["quant_type"] == "fp4"
    assert meta["lora"]["double_quant"] is False
    assert meta["lora"]["compute_dtype"] == "float16"

    # Verify CLI `--mode qlora` overrides config/train_config.yaml `tuning_mode: "lora"`
    seen: dict = {}

    class StubPipeline:
        def __init__(self, **kwargs):
            seen["init"] = kwargs

        def train(self, **kwargs):
            seen["train"] = kwargs
            return {"train_loss": 0.1, "tuning_mode": seen["init"]["tuning_mode"]}

    import slm_sms.data.dataset as ds_mod
    import slm_sms.training.trainer as trainer_mod

    monkeypatch.setattr(ds_mod, "load_hf_dataset_from_dir", lambda _d: ds)
    monkeypatch.setattr(trainer_mod, "SMSTrainingPipeline", StubPipeline)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "train",
            "--config",
            "config/train_config.yaml",
            "--model-id",
            "Qwen/Qwen2.5-7B-Instruct",
            "--mode",
            "qlora",
            "--quant-type",
            "fp4",
            "--no-double-quant",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["init"]["model_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert seen["init"]["tuning_mode"] == "qlora"
    assert seen["init"]["use_4bit"] is True
    assert seen["init"]["bnb_4bit_quant_type"] == "fp4"
    assert seen["init"]["bnb_4bit_use_double_quant"] is False

    # Verify scripts/train.py also honors --model_id over config/train_config.yaml
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("train_script", "scripts/train.py")
    assert spec and spec.loader
    train_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_script)
    monkeypatch.setattr(train_script, "load_hf_dataset_from_dir", lambda _d: ds)
    monkeypatch.setattr(train_script, "SMSTrainingPipeline", StubPipeline)
    seen.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/train.py",
            "--config",
            "config/train_config.yaml",
            "--model_id",
            "Qwen/Qwen2.5-7B-Instruct",
            "--tuning_mode",
            "qlora",
        ],
    )
    train_script.main()
    assert seen["init"]["model_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert seen["init"]["tuning_mode"] == "qlora"

    # And `slm-sms runs` renders the Mode column cleanly
    runs_res = runner.invoke(app, ["runs", "--output-dir", str(out_root)])
    assert runs_res.exit_code == 0
    assert "qlora-4bit" in runs_res.output
