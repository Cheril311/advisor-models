"""
Small training run on Modal - 100 examples, 2 epochs
Uses LOCAL code (no GitHub needed)

Run from repo root:
    modal run modal_small_run.py
"""

import modal
from pathlib import Path

app = modal.App("advisor-small-run")

# Get local repo path
local_repo = Path(__file__).parent.resolve()

# Docker image with dependencies + local code baked in
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "transformers==4.44.0",
        "vllm==0.6.0",
        "deepspeed==0.14.0",
        "ray[default]==2.34.0",
        "openai==1.40.0",
        "wandb==0.17.5",
        "litellm==1.74.15",
        "math-verify",
        "datasets",
        "pandas",
        "pyarrow",
        "omegaconf",
        "hydra-core",
        "accelerate",
    )
    .apt_install("git", "build-essential")
    # Copy local code into the image
    .copy_local_dir(local_repo, remote_path="/app")
)

volume = modal.Volume.from_name("advisor-small-data", create_if_missing=True)


@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("openai-secret")],
    timeout=1800,
    cpu=4,
)
def prepare_dataset():
    """Generate small dataset (100 train, 50 val)"""
    import subprocess
    import os

    print("📦 Using local code (uploaded to Modal)")
    os.chdir("/app/advisor_models/math")

    print("📝 Generating dataset (100 train, 50 val)...")
    print("   This will take ~3-5 minutes and cost ~$0.50 in OpenAI API calls")

    subprocess.run([
        "python", "construct_dataset.py",
        "--output_dir", "/data/math_small",
        "--model", "gpt-4o-mini",
        "--train_size", "100",
        "--val_size", "50",
        "--max_workers", "12",
    ], check=True)

    volume.commit()

    print("✅ Dataset prepared successfully!")
    print("   📁 Location: /data/math_small/")
    print("   📊 Train: 100 examples")
    print("   📊 Val: 50 examples")

    return {
        "train_file": "/data/math_small/train_gpt-4o-mini_100.parquet",
        "val_file": "/data/math_small/validation_gpt-4o-mini_50.parquet",
    }


@app.function(
    image=image,
    gpu="T4:1",
    timeout=5400,
    volumes={"/data": volume},
    secrets=[
        modal.Secret.from_name("openai-secret"),
        modal.Secret.from_name("wandb-secret", required=False),
    ],
    cpu=8,
    memory=32 * 1024,
)
def train_small():
    """Train advisor model on small dataset"""
    import subprocess
    import os
    import sys

    print("🚀 Starting training setup...")
    print("📦 Using local code (uploaded to Modal)")

    os.chdir("/app")
    sys.path.insert(0, "/app/SkyRL/skyrl-train")
    os.environ["PYTHONPATH"] = "/app/SkyRL/skyrl-train"
    os.environ["RAY_RUNTIME_ENV_HOOK"] = "ray._private.runtime_env.uv_runtime_env_hook.hook"

    use_wandb = os.getenv("WANDB_API_KEY") is not None
    logger = "wandb" if use_wandb else "console"

    if not use_wandb:
        print("ℹ️  WandB not configured, using console logging")

    cmd = [
        "python", "-m", "advisor_models.math.main_math",
        "data.train_data=['/data/math_small/train_gpt-4o-mini_100.parquet']",
        "data.val_data=['/data/math_small/validation_gpt-4o-mini_50.parquet']",
        "trainer.policy.model.path=HuggingFaceTB/SmolLM2-135M-Instruct",
        "trainer.placement.policy_num_gpus_per_node=1",
        "trainer.placement.ref_num_gpus_per_node=1",
        "trainer.placement.critic_num_gpus_per_node=1",
        "trainer.placement.colocate_all=true",
        "trainer.placement.colocate_policy_ref=true",
        "trainer.placement.colocate_critic_reward=false",
        "generator.num_inference_engines=1",
        "generator.inference_engine_tensor_parallel_size=1",
        "generator.backend=vllm",
        "generator.run_engines_locally=true",
        "generator.async_engine=true",
        "generator.gpu_memory_utilization=0.7",
        "trainer.epochs=2",
        "trainer.train_batch_size=8",
        "trainer.policy_mini_batch_size=4",
        "trainer.micro_forward_batch_size_per_gpu=2",
        "trainer.micro_train_batch_size_per_gpu=2",
        "generator.n_samples_per_prompt=8",
        "trainer.max_prompt_length=2048",
        "generator.sampling_params.max_generate_length=1024",
        "generator.max_input_length=2048",
        "trainer.eval_batch_size=50",
        "trainer.eval_before_train=true",
        "trainer.eval_interval=5",
        "trainer.policy.optimizer_config.lr=5.0e-5",
        "trainer.policy.optimizer_config.adam_betas=[0.9,0.999]",
        "trainer.policy.optimizer_config.weight_decay=1e-2",
        "trainer.policy.optimizer_config.max_grad_norm=1.0",
        "trainer.algorithm.advantage_estimator=grpo",
        "trainer.algorithm.use_kl_loss=true",
        "trainer.algorithm.kl_loss_coef=0.001",
        "trainer.algorithm.grpo_norm_by_std=true",
        "trainer.ckpt_path=/data/ckpts/math_small",
        "trainer.export_path=/data/exports/math_small",
        "trainer.ckpt_interval=10",
        "trainer.max_ckpts_to_keep=3",
        "environment.env_class=math",
        f"trainer.logger={logger}",
        "trainer.project_name=advisor_models_small",
        "trainer.run_name=math_small_modal",
        "trainer.strategy=fsdp2",
        "trainer.gradient_checkpointing=true",
        "trainer.bf16=true",
    ]

    print("\n" + "="*60)
    print("🎓 Training Configuration:")
    print("="*60)
    print(f"  Model:        SmolLM2-135M-Instruct")
    print(f"  GPU:          1x T4 (16GB)")
    print(f"  Train size:   100 examples")
    print(f"  Val size:     50 examples")
    print(f"  Epochs:       2")
    print(f"  Batch size:   8")
    print(f"  Samples:      8 per prompt")
    print(f"  Logger:       {logger}")
    print(f"  Est. time:    ~1 hour")
    print(f"  Est. cost:    ~$1-2")
    print("="*60 + "\n")

    print("🏃 Starting training loop...")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed with error code {e.returncode}")
        raise

    volume.commit()

    print("\n" + "="*60)
    print("✅ Training completed successfully!")
    print("="*60)
    if use_wandb:
        print("📊 View training logs: https://wandb.ai")
    print("💾 Checkpoints saved to: /data/ckpts/math_small")
    print("📦 Export path: /data/exports/math_small")
    print("="*60 + "\n")

    return {
        "status": "success",
        "ckpt_path": "/data/ckpts/math_small",
        "export_path": "/data/exports/math_small",
    }


@app.local_entrypoint()
def main(prepare: bool = True, train: bool = True):
    """Run from your laptop"""

    print("\n🚀 Advisor Models - Small Training Run")
    print("="*60)
    print("📁 Using local code from:", local_repo)
    print("="*60)

    if prepare:
        print("\n📦 Step 1: Preparing dataset...")
        print("-"*60)
        result = prepare_dataset.remote()
        print(f"✅ Dataset ready: {result['train_file']}")

    if train:
        print("\n🎓 Step 2: Training model...")
        print("-"*60)
        result = train_small.remote()
        print(f"\n✅ Training complete!")
        print(f"   Checkpoints: {result['ckpt_path']}")

    print("\n" + "="*60)
    print("🎉 All done!")
    print("="*60 + "\n")


if __name__ == "__main__":
    print("Run this script with: modal run modal_small_run.py")
