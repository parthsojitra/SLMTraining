"""Command-line interface for the SLM SMS toolkit."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from slm_sms.core.config import load_yaml_config, settings

app = typer.Typer(help="SLM SMS: Indian SMS Entity Extraction & Fine-Tuning CLI")
console = Console()


@app.command("generate")
def generate_cli(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML config (e.g. config/generation_config.yaml)"
    ),
    samples: int = typer.Option(
        2000, "--samples", "-n", help="Total number of samples to generate"
    ),
    output_dir: Path = typer.Option(
        Path("./data"), "--output-dir", "-o", help="Target output directory"
    ),
    val_split: float = typer.Option(0.15, "--val-split", help="Validation set split ratio"),
    test_split: float = typer.Option(0.05, "--test-split", help="Test set split ratio"),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducibility"),
):
    """Generate high-fidelity synthetic Indian SMS dataset."""
    from slm_sms.data.dataset import save_jsonl
    from slm_sms.data.generator import IndianSMSGenerator

    if config is not None:
        ds_cfg = load_yaml_config(config).get("dataset", {})
        samples = int(ds_cfg.get("samples", samples))
        output_dir = Path(ds_cfg.get("output_dir", output_dir))
        val_split = float(ds_cfg.get("val_split", val_split))
        test_split = float(ds_cfg.get("test_split", test_split))
        seed = int(ds_cfg.get("seed", seed))

    console.print(f"[bold green]Generating {samples} Indian SMS samples...[/bold green]")
    generator = IndianSMSGenerator(seed=seed)
    splits = generator.generate_dataset(
        n_samples=samples, val_split=val_split, test_split=test_split
    )

    train_path = save_jsonl(splits["train"], output_dir / "train.jsonl")
    val_path = save_jsonl(splits["validation"], output_dir / "val.jsonl")
    test_path = save_jsonl(splits["test"], output_dir / "test.jsonl")

    table = Table(title="Generated Dataset Summary")
    table.add_column("Split", style="cyan")
    table.add_column("Count", style="magenta")
    table.add_column("File Path", style="green")

    table.add_row("Train", str(len(splits["train"])), str(train_path))
    table.add_row("Validation", str(len(splits["validation"])), str(val_path))
    table.add_row("Test", str(len(splits["test"])), str(test_path))

    console.print(table)
    console.print("\n[bold]Sample Generated SMS:[/bold]")
    sample_msg = splits["train"][0]["messages"]
    console.print(f"[yellow]User SMS:[/yellow] {sample_msg[1]['content']}")
    console.print(f"[green]Extracted JSON:[/green] {sample_msg[2]['content']}")


@app.command("train")
def train_cli(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML config (e.g. config/train_config.yaml)"
    ),
    model_id: str | None = typer.Option(
        None,
        "--model-id",
        "-m",
        help="Hugging Face Model ID (overrides config YAML and SLM_MODEL_ID)",
    ),
    data_dir: Path = typer.Option(
        Path("./data"), "--data-dir", "-d", help="Directory with train.jsonl & val.jsonl"
    ),
    output_dir: Path = typer.Option(
        Path("./output/qwen-sms-lora"), "--output-dir", "-o", help="Adapter save directory"
    ),
    epochs: int = typer.Option(1, "--epochs", "-e", help="Number of training epochs"),
    batch_size: int = typer.Option(1, "--batch-size", "-b", help="Per-device train batch size"),
    grad_accum: int = typer.Option(16, "--grad-accum", help="Gradient accumulation steps"),
    learning_rate: float = typer.Option(2e-4, "--learning-rate", "--lr", help="Learning rate"),
    lora_r: int = typer.Option(16, "--lora-r", help="LoRA rank dimension"),
    tuning_mode: str | None = typer.Option(
        None,
        "--tuning-mode",
        "--mode",
        help="Fine-tuning method: 'lora' (16-bit base) or 'qlora' (4-bit/8-bit quantized base)",
    ),
    use_4bit: bool | None = typer.Option(
        None, "--4bit/--no-4bit", help="Enable or disable 4-bit QLoRA quantization"
    ),
    use_8bit: bool | None = typer.Option(
        None, "--8bit/--no-8bit", help="Enable or disable 8-bit quantization"
    ),
    qlora_bits: int | None = typer.Option(
        None, "--qlora-bits", help="Quantization bit width for QLoRA (4 or 8)"
    ),
    quant_type: str | None = typer.Option(
        None, "--quant-type", help="4-bit QLoRA quant type: 'nf4' or 'fp4'"
    ),
    double_quant: bool | None = typer.Option(
        None,
        "--double-quant/--no-double-quant",
        help="Enable nested double quantization in 4-bit QLoRA",
    ),
    compute_dtype: str | None = typer.Option(
        None,
        "--compute-dtype",
        help="QLoRA compute dtype: auto | bfloat16 | float16 | float32",
    ),
    versioned: bool = typer.Option(
        True,
        "--versioned/--no-versioned",
        help="Save to runs/<timestamp>/ and update latest symlink",
    ),
    run_name: str | None = typer.Option(
        None, "--run-name", help="Optional custom run directory name under runs/"
    ),
    description: str | None = typer.Option(
        None,
        "--description",
        "-D",
        help="Note describing what changed in this versioned run",
    ),
    init_adapter: Path | None = typer.Option(
        None,
        "--init-adapter",
        "-a",
        help="Existing LoRA adapter path to continue training from (fresh optimizer, new version)",
    ),
    resume_from_checkpoint: str | None = typer.Option(
        None,
        "--resume-from-checkpoint",
        "-r",
        help="Trainer checkpoint dir (e.g. checkpoint-125) to resume exact optimizer/step state",
    ),
):
    """Fine-tune Qwen model with PEFT LoRA on Indian SMS extraction."""
    from slm_sms.data.dataset import load_hf_dataset_from_dir
    from slm_sms.models.model_loader import resolve_quantization_settings_from_config
    from slm_sms.training.trainer import SMSTrainingPipeline

    lora_alpha = 32
    lora_dropout = 0.05
    max_length = 256
    warmup_ratio = 0.05
    logging_steps = 10
    eval_steps = 50
    save_total_limit = 2
    eval_batch_size: int | None = None
    gradient_checkpointing: bool | None = None
    resolved_model_id = model_id
    init_adapter_path: str | Path | None = init_adapter
    resume_ckpt: str | bool | None = resume_from_checkpoint
    raw_cfg: dict | None = None

    if config is not None:
        raw_cfg = load_yaml_config(config)
        m_cfg = raw_cfg.get("model", {})
        l_cfg = raw_cfg.get("lora", {})
        t_cfg = raw_cfg.get("training", {})
        if resolved_model_id is None:
            resolved_model_id = m_cfg.get("model_id")
        lora_r = int(l_cfg.get("r", lora_r))
        lora_alpha = int(l_cfg.get("lora_alpha", lora_alpha))
        lora_dropout = float(l_cfg.get("lora_dropout", lora_dropout))
        output_dir = Path(t_cfg.get("output_dir", output_dir))
        versioned = bool(t_cfg.get("versioned", versioned))
        if description is None:
            description = t_cfg.get("description")
        if init_adapter_path is None:
            init_adapter_path = t_cfg.get("init_adapter_path")
        if resume_ckpt is None:
            resume_ckpt = t_cfg.get("resume_from_checkpoint")
        epochs = int(t_cfg.get("num_train_epochs", epochs))
        batch_size = int(t_cfg.get("per_device_train_batch_size", batch_size))
        eval_batch_size = t_cfg.get("per_device_eval_batch_size")
        grad_accum = int(t_cfg.get("gradient_accumulation_steps", grad_accum))
        learning_rate = float(t_cfg.get("learning_rate", learning_rate))
        max_length = int(t_cfg.get("max_length", max_length))
        warmup_ratio = float(t_cfg.get("warmup_ratio", warmup_ratio))
        gradient_checkpointing = t_cfg.get("gradient_checkpointing")
        logging_steps = int(t_cfg.get("logging_steps", logging_steps))
        eval_steps = t_cfg.get("eval_steps", eval_steps)
        save_total_limit = int(t_cfg.get("save_total_limit", save_total_limit))

    resolved_model_id = str(resolved_model_id or settings.model_id)

    quant_settings = resolve_quantization_settings_from_config(
        raw_cfg,
        cli_tuning_mode=tuning_mode,
        cli_use_4bit=use_4bit,
        cli_use_8bit=use_8bit,
        cli_qlora_bits=qlora_bits,
        cli_quant_type=quant_type,
        cli_double_quant=double_quant,
        cli_compute_dtype=compute_dtype,
    )

    console.print(
        f"[bold blue]Starting Fine-Tuning Pipeline for {resolved_model_id} "
        f"(mode={quant_settings['tuning_mode']})[/bold blue]"
    )
    dataset = load_hf_dataset_from_dir(data_dir)

    pipeline = SMSTrainingPipeline(
        model_id=resolved_model_id,
        output_dir=output_dir,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        tuning_mode=quant_settings["tuning_mode"],
        use_4bit=quant_settings["use_4bit"],
        use_8bit=quant_settings["use_8bit"],
        qlora_bits=quant_settings["qlora_bits"],
        bnb_4bit_quant_type=quant_settings["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_settings["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=quant_settings["bnb_4bit_compute_dtype"],
        versioned=versioned,
        run_name=run_name,
        description=description,
        init_adapter_path=init_adapter_path,
    )

    metrics = pipeline.train(
        dataset=dataset,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        max_length=max_length,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        eval_steps=eval_steps,
        save_total_limit=save_total_limit,
        gradient_checkpointing=gradient_checkpointing,
        resume_from_checkpoint=resume_ckpt,
    )
    console.print(f"[bold green]Training complete! Metrics: {metrics}[/bold green]")


@app.command("infer")
def infer_cli(
    text: str = typer.Argument(..., help="Indian SMS text to analyze"),
    model_id: str = typer.Option(settings.model_id, "--model-id", "-m", help="Base model ID"),
    adapter_path: str | None = typer.Option(
        None, "--adapter-path", "-a", help="Path to LoRA adapter"
    ),
):
    """Run entity extraction on a single SMS text."""
    from slm_sms.inference.engine import SMSExtractorEngine

    console.print(f"[bold cyan]Analyzing SMS:[/bold cyan] {text}")
    engine = SMSExtractorEngine(model_id_or_path=model_id, adapter_path=adapter_path)
    result = engine.extract(text)

    console.print("\n[bold green]Extracted Entities (JSON):[/bold green]")
    console.print_json(json.dumps(result["entity"], indent=2))
    console.print(
        f"[dim]Latency: {result['latency_ms']} ms | Fallback used: {result['fallback_used']}[/dim]"
    )


@app.command("evaluate")
def evaluate_cli(
    test_file: Path = typer.Option(
        Path("./data/test.jsonl"), "--test-file", "-t", help="Test JSONL file"
    ),
    model_id: str = typer.Option(settings.model_id, "--model-id", "-m", help="Base model ID"),
    adapter_path: str | None = typer.Option(
        None, "--adapter-path", "-a", help="Path to LoRA adapter"
    ),
    max_samples: int = typer.Option(50, "--max-samples", help="Max evaluation samples"),
):
    """Benchmark extraction accuracy and JSON validity on test dataset."""
    from slm_sms.data.dataset import load_jsonl
    from slm_sms.inference.engine import SMSExtractorEngine
    from slm_sms.training.metrics import compute_extraction_metrics

    records = load_jsonl(test_file)[:max_samples]
    engine = SMSExtractorEngine(model_id_or_path=model_id, adapter_path=adapter_path)

    predictions = []
    ground_truths = []

    with console.status(f"[bold blue]Evaluating {len(records)} test samples..."):
        for rec in records:
            sms_text = rec["messages"][1]["content"]
            gt_json = rec["messages"][2]["content"]
            result = engine.extract(sms_text)
            # Serialize extracted entity back to JSON string for metrics comparison
            predictions.append(json.dumps(result["entity"]))
            ground_truths.append(json.loads(gt_json))

    report = compute_extraction_metrics(predictions, ground_truths)
    table = Table(title="Extraction Benchmark Report")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")

    for k, v in report.to_dict().items():
        table.add_row(k, str(v))

    console.print(table)


@app.command("serve")
def serve_cli(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Bind host"),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port"),
    workers: int = typer.Option(1, "--workers", "-w", help="Number of worker processes"),
    model_id: str = typer.Option(settings.model_id, "--model-id", help="Model ID"),
    adapter_path: str | None = typer.Option(None, "--adapter-path", help="Adapter path"),
):
    """Launch production FastAPI HTTP microservice."""
    import os

    import uvicorn

    os.environ["SLM_MODEL_ID"] = model_id
    if adapter_path:
        os.environ["SLM_ADAPTER_PATH"] = adapter_path

    console.print(f"[bold green]Starting SLM SMS Server on http://{host}:{port}[/bold green]")
    uvicorn.run("slm_sms.inference.server:app", host=host, port=port, workers=workers)


@app.command("runs")
def list_runs_cli(
    output_dir: Path = typer.Option(
        Path("./output/qwen-sms-lora"), "--output-dir", "-o", help="Model output directory"
    ),
):
    """List versioned training runs, descriptions, metrics, and latest pointer."""
    from slm_sms.training.trainer import list_training_runs

    runs = list_training_runs(output_dir)
    if not runs:
        console.print(f"[yellow]No versioned runs found under {output_dir}/runs/[/yellow]")
        return

    table = Table(title=f"Versioned Model Runs ({output_dir})")
    table.add_column("Run ID", style="cyan")
    table.add_column("Latest", style="green")
    table.add_column("Mode", style="yellow", no_wrap=True)
    table.add_column("Created (UTC)", style="dim")
    table.add_column("Train Loss", style="magenta")
    table.add_column("Eval Loss", style="magenta")
    table.add_column("Git", style="blue")
    table.add_column("Description", style="white")

    for r in runs:
        m = r.get("metrics", {})
        lora_meta = r.get("lora") or {}
        mode_val = r.get("tuning_mode") or lora_meta.get("tuning_mode")
        if not mode_val:
            if lora_meta.get("use_4bit"):
                mode_val = "qlora-4bit"
            elif lora_meta.get("use_8bit"):
                mode_val = "qlora-8bit"
            else:
                mode_val = "lora"
        elif mode_val == "qlora":
            mode_val = "qlora-8bit" if lora_meta.get("use_8bit") else "qlora-4bit"

        git_info = r.get("git") or {}
        git_str = str(git_info.get("commit") or "-")
        if git_info.get("dirty"):
            git_str += "*"
        train_loss = m.get("train_loss")
        eval_loss = m.get("eval_loss")
        table.add_row(
            str(r.get("run_id", "-")),
            "*" if r.get("is_latest") else "",
            str(mode_val),
            str(r.get("created_at_utc", "-"))[:19],
            f"{train_loss:.4f}" if isinstance(train_loss, (int, float)) else "-",
            f"{eval_loss:.4f}" if isinstance(eval_loss, (int, float)) else "-",
            git_str,
            str(r.get("description") or "-"),
        )

    console.print(table)


def run_generate():
    typer.run(generate_cli)


def run_train():
    typer.run(train_cli)


def run_infer():
    typer.run(infer_cli)


def run_evaluate():
    typer.run(evaluate_cli)


def run_serve():
    typer.run(serve_cli)


if __name__ == "__main__":
    app()
