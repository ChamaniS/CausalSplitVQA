# ============================================================
# 8_profile_component_complexity_detailed.py
#
# CausalSplit-VQA
# CLIENT / SERVER COMPLEXITY PROFILING
#
# Profiles the CURRENT latent-MCSR pipeline:
#
# CLIENT SIDE
#   Image + Question
#      -> Frozen ViT
#      -> Frozen DistilBERT
#      -> Frozen Grounder
#      -> Frozen MCSR
#      -> Z_min [B,K,384]
#
# SERVER SIDE
#   Z_min + q
#      -> Trainable/Federated Server VQA
#      -> Answer logits
#
# Reports:
#   - Total parameters
#   - Trainable parameters
#   - Frozen parameters
#   - Parameter memory
#   - Forward latency
#   - Peak CUDA memory
#   - Approximate FLOPs from torch.profiler
#   - Visual communication size
#   - Total transmitted payload size (Z_min + q)
#
# NOTE:
# Stage-3 counterfactual analysis and Stage-5 causal verification are
# TRAINING/EVALUATION procedures, not part of the deployed forward path.
# Therefore the runtime profile below focuses on the actual inference/
# SplitFed forward path used after MCSR has already been learned.
# ============================================================
import sys
import json
import time
import math
import importlib.util
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "causalsplit").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
STAGE4_SCRIPT_CANDIDATES = [SCRIPT_DIR / "4_train_minimal_representation_corrected.py",
                            SCRIPT_DIR / "4_train_minimal_representation.py",
                            SCRIPT_DIR / "5_train_minimal_representation.py", ]
STAGE4_SCRIPT = None
for candidate in STAGE4_SCRIPT_CANDIDATES:
    if candidate.exists():
        STAGE4_SCRIPT = candidate
        break
if STAGE4_SCRIPT is None:
    STAGE4_SCRIPT = STAGE4_SCRIPT_CANDIDATES[0]
MCSR_CHECKPOINT_CANDIDATES = [PROJECT_ROOT / "step4_minimal_representation" / "minimal_representation_best.pth",
                              PROJECT_ROOT / "step5_minimal_representation" / "minimal_representation_best.pth", ]
MCSR_CHECKPOINT = None
for candidate in MCSR_CHECKPOINT_CANDIDATES:
    if candidate.exists():
        MCSR_CHECKPOINT = candidate
        break
if MCSR_CHECKPOINT is None:
    MCSR_CHECKPOINT = MCSR_CHECKPOINT_CANDIDATES[0]
SERVER_CHECKPOINT_CANDIDATES = [
    PROJECT_ROOT / "step10_splitfed_3client_modality_ce_kd" / "splitfed_3client_ce_kd_best_global_server.pth",
    PROJECT_ROOT / "step9_splitfed_3client_modality_ce" / "splitfed_3client_ce_best_global_server.pth",
    PROJECT_ROOT / "step8_centralized_server_ce_kd" / "centralized_server_ce_kd_best.pth",
    PROJECT_ROOT / "step7_centralized_trainable_server_ce" / "centralized_server_ce_best.pth", ]
SERVER_CHECKPOINT = None
for candidate in SERVER_CHECKPOINT_CANDIDATES:
    if candidate.exists():
        SERVER_CHECKPOINT = candidate
        break
OUTPUT_DIR = (PROJECT_ROOT / "step8_complexity_profile")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True, )
SUMMARY_PATH = (OUTPUT_DIR / "detailed_component_complexity_summary.json")

SEED = 42
WARMUP_RUNS = 10
TIMED_RUNS = 50
PROFILE_BATCH_SIZE = 1
BYTES_PER_VALUE = 4
SERVER_HIDDEN_DIM = 256
DROPOUT = 0.10

def load_python_module(module_name, file_path, ):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path), )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from:\n{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_torch_load(path, device, ):
    return torch.load(str(path), map_location=device, )

def parameter_stats(model, ):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    parameter_memory_mb = (total * BYTES_PER_VALUE / (1024 ** 2))
    return {"total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "frozen_parameters": int(frozen),
        "parameter_memory_mb_fp32": float(parameter_memory_mb), }

def combined_parameter_stats(models, ):
    total = 0
    trainable = 0
    for model in models:
        total += sum(p.numel() for p in model.parameters())
        trainable += sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {"total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "frozen_parameters": int(frozen),
        "parameter_memory_mb_fp32": float(total * BYTES_PER_VALUE / (1024 ** 2)), }

def format_params(value, ):
    if value >= 1_000_000:
        return f"{value / 1_000_000:.3f} M"
    if value >= 1_000:
        return f"{value / 1_000:.3f} K"
    return str(value)
def bytes_to_kb(n_bytes, ):
    return (n_bytes / 1024.0)
def bytes_to_mb(n_bytes, ):
    return (n_bytes / (1024.0 ** 2))

class MinimalServerVQA(nn.Module):
    def __init__(self, visual_dim, question_dim, hidden_dim=256, num_classes=2, dropout=0.10, ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim, )
        self.question_projection = nn.Linear(question_dim, hidden_dim, )
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.question_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim, ), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2, ), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes, ), )
    def forward(self, z_min, question_embedding, ):
        v = self.visual_norm(self.visual_projection(z_min))
        q = self.question_norm(self.question_projection(question_embedding))
        scores = (v * q.unsqueeze(1)).sum(dim=-1)
        scores = (scores / math.sqrt(self.hidden_dim))
        attention = F.softmax(scores, dim=1, )
        pooled_visual = (attention.unsqueeze(-1) * v).sum(dim=1)
        interaction = (pooled_visual * q)
        fused = torch.cat([pooled_visual, q, interaction, ], dim=-1, )
        return self.classifier(fused)

@torch.no_grad()
def measure_latency_ms(function, device, warmup_runs=WARMUP_RUNS, timed_runs=TIMED_RUNS, ):
    for _ in range(warmup_runs):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize()
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(timed_runs):
            starter.record()
            function()
            ender.record()
            torch.cuda.synchronize()
            times.append(starter.elapsed_time(ender))
        mean_ms = sum(times) / len(times)
        std_ms = (sum((x - mean_ms) ** 2 for x in times) / len(times)) ** 0.5
        return (float(mean_ms), float(std_ms),)
    times = []
    for _ in range(timed_runs):
        start = time.perf_counter()
        function()
        end = time.perf_counter()
        times.append((end - start) * 1000.0)
    mean_ms = sum(times) / len(times)
    std_ms = (sum((x - mean_ms) ** 2 for x in times) / len(times)) ** 0.5
    return (float(mean_ms), float(std_ms),)

@torch.no_grad()
def measure_peak_cuda_memory_mb(function, device, ):
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(device)
    function()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device)
    incremental_peak = max(0, peak - before)
    return float(incremental_peak / (1024 ** 2))

@torch.no_grad()
def estimate_flops(function, device, ):
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    try:
        with profile(activities=activities, record_shapes=True, with_flops=True, ) as prof:
            function()
            if device.type == "cuda":
                torch.cuda.synchronize()
        total_flops = 0
        for event in prof.key_averages():
            flops = getattr(event, "flops", 0, )
            if flops is not None:
                total_flops += int(flops)
        return int(total_flops)
    except Exception as exc:
        print("\nWARNING: FLOP profiling failed:")
        print(exc)
        return None

def main():
    print("\n" + "=" * 112)
    print("CAUSALSPLIT-VQA - CLIENT / SERVER COMPLEXITY PROFILE")
    print("=" * 112)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device, )
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), )
    print("\nStage-4 script:", STAGE4_SCRIPT, )
    print("MCSR checkpoint:", MCSR_CHECKPOINT, )
    print("Server checkpoint:",
        SERVER_CHECKPOINT if SERVER_CHECKPOINT is not None else "None found - architecture will still be profiled", )

    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError("Could not find Stage-4 latent-MCSR script.")
    if not MCSR_CHECKPOINT.exists():
        raise FileNotFoundError(f"Could not find MCSR checkpoint:\n"
        f"{MCSR_CHECKPOINT}")
    s4 = load_python_module("causalsplit_stage4_profile", STAGE4_SCRIPT, )
    mcsr_checkpoint = safe_torch_load(MCSR_CHECKPOINT, device, )
    if mcsr_checkpoint.get("architecture", None, ) != "latent_mcsr":
        raise RuntimeError("Expected latent_mcsr checkpoint.")
    num_latents = int(mcsr_checkpoint["num_latents"])
    model_config = mcsr_checkpoint.get("model_config", {}, )
    num_heads = int(model_config.get("num_heads", 4, ))
    dropout = float(model_config.get("dropout", DROPOUT, ))

    print("\nLoading client-side feature model...")
    feature_model = (s4.FrozenFeatureModel().to(device))
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device, )
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    print("\nLoading frozen MCSR...")
    mcsr = (
        s4.MinimalCausalRepresentationLearner(visual_dim=visual_dim, question_dim=question_dim, num_latents=num_latents,
            num_heads=num_heads, dropout=dropout, ).to(device))
    mcsr.load_state_dict(mcsr_checkpoint["learner_state_dict"], strict=True, )
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False

    server = (MinimalServerVQA(visual_dim=visual_dim, question_dim=question_dim, hidden_dim=SERVER_HIDDEN_DIM,
        num_classes=s4.NUM_CLASSES, dropout=dropout, ).to(device))
    # Current SplitFed server is trainable.
    for p in server.parameters():
        p.requires_grad = True

    loaded_server_checkpoint = False
    if SERVER_CHECKPOINT is not None:
        server_checkpoint = safe_torch_load(SERVER_CHECKPOINT, device, )
        candidate_keys = ["global_server_state_dict", "server_state_dict", ]
        server_state = None
        for key in candidate_keys:
            if (isinstance(server_checkpoint, dict, ) and key in server_checkpoint):
                server_state = server_checkpoint[key]
                break
        if server_state is not None:
            server.load_state_dict(server_state, strict=True, )
            loaded_server_checkpoint = True
    server.eval()

    client_stats = combined_parameter_stats([feature_model, mcsr, ])
    server_stats = parameter_stats(server)
    vision_stats = parameter_stats(feature_model.vision_encoder)
    question_stats = parameter_stats(feature_model.question_encoder)
    grounder_stats = parameter_stats(feature_model.grounder)
    mcsr_stats = parameter_stats(mcsr)

    dummy_images = torch.randn(PROFILE_BATCH_SIZE, 3, 224, 224, device=device, )
    dummy_questions = ["Is there an abnormality in this medical image?" for _ in range(PROFILE_BATCH_SIZE)]

    @torch.no_grad()
    def client_forward():
        (z_full, q, grounding,) = feature_model.extract(dummy_images, dummy_questions, )
        (z_min, latent_attention,) = mcsr(z_full, q, )
        return (z_full, q, z_min,)
    # Run once so server dummy tensors are the actual shapes.
    (dummy_z_full, dummy_q, dummy_z_min,) = client_forward()
    # Cache the Grounder output once for shape reporting.
    with torch.no_grad():
        dummy_grounding = feature_model.grounder(dummy_z_full, dummy_q, )

    @torch.no_grad()
    def vision_forward():
        z = feature_model.vision_encoder(dummy_images)
        return s4.keep_patch_tokens_only(z)
    @torch.no_grad()
    def question_forward():
        return feature_model.question_encoder(dummy_questions, device, )
    @torch.no_grad()
    def grounder_forward():
        return feature_model.grounder(dummy_z_full, dummy_q, )
    @torch.no_grad()
    def mcsr_forward():
        return mcsr(dummy_z_full, dummy_q, )
    @torch.no_grad()
    def client_without_mcsr_forward():
        z = s4.keep_patch_tokens_only(feature_model.vision_encoder(dummy_images))
        q = feature_model.question_encoder(dummy_questions, device, )
        g = feature_model.grounder(z, q)
        return z, q, g
    @torch.no_grad()
    def server_forward():
        return server(dummy_z_min, dummy_q, )
    @torch.no_grad()
    def end_to_end_forward():
        (z_full, q, z_min,) = client_forward()
        return server(z_min, q, )

    print("\nMeasuring latency...")
    vision_latency_mean, vision_latency_std = measure_latency_ms(vision_forward, device, )
    question_latency_mean, question_latency_std = measure_latency_ms(question_forward, device, )
    grounder_latency_mean, grounder_latency_std = measure_latency_ms(grounder_forward, device, )
    mcsr_latency_mean, mcsr_latency_std = measure_latency_ms(mcsr_forward, device, )
    client_without_mcsr_latency_mean, client_without_mcsr_latency_std = measure_latency_ms(client_without_mcsr_forward,
        device, )
    client_latency_mean, client_latency_std = measure_latency_ms(client_forward, device, )
    server_latency_mean, server_latency_std = measure_latency_ms(server_forward, device, )
    e2e_latency_mean, e2e_latency_std = measure_latency_ms(end_to_end_forward, device, )

    print("Measuring peak CUDA memory...")
    vision_peak_memory_mb = measure_peak_cuda_memory_mb(vision_forward, device)
    question_peak_memory_mb = measure_peak_cuda_memory_mb(question_forward, device)
    grounder_peak_memory_mb = measure_peak_cuda_memory_mb(grounder_forward, device)
    mcsr_peak_memory_mb = measure_peak_cuda_memory_mb(mcsr_forward, device)
    client_without_mcsr_peak_memory_mb = measure_peak_cuda_memory_mb(client_without_mcsr_forward, device)
    client_peak_memory_mb = measure_peak_cuda_memory_mb(client_forward, device, )
    server_peak_memory_mb = measure_peak_cuda_memory_mb(server_forward, device, )
    e2e_peak_memory_mb = measure_peak_cuda_memory_mb(end_to_end_forward, device, )

    print("Estimating FLOPs using torch.profiler...")
    vision_flops = estimate_flops(vision_forward, device)
    question_flops = estimate_flops(question_forward, device)
    grounder_flops = estimate_flops(grounder_forward, device)
    mcsr_flops = estimate_flops(mcsr_forward, device)
    client_without_mcsr_flops = estimate_flops(client_without_mcsr_forward, device)
    client_flops = estimate_flops(client_forward, device, )
    server_flops = estimate_flops(server_forward, device, )
    e2e_flops = estimate_flops(end_to_end_forward, device, )

    full_visual_values = (s4.NUM_VISUAL_TOKENS * visual_dim)
    minimal_visual_values = (num_latents * visual_dim)
    question_values = (question_dim)
    full_visual_bytes = (full_visual_values * BYTES_PER_VALUE)
    minimal_visual_bytes = (minimal_visual_values * BYTES_PER_VALUE)
    question_bytes = (question_values * BYTES_PER_VALUE)
    full_payload_bytes = (full_visual_bytes + question_bytes)
    minimal_payload_bytes = (minimal_visual_bytes + question_bytes)
    visual_reduction = (1.0 - minimal_visual_bytes / full_visual_bytes)
    total_payload_reduction = (1.0 - minimal_payload_bytes / full_payload_bytes)

    summary = {"device": str(device),
        "gpu": (torch.cuda.get_device_name(0) if device.type == "cuda" else None),
        "server_checkpoint_loaded": bool(loaded_server_checkpoint),
        "split_point": {"z_full_shape": [PROFILE_BATCH_SIZE, int(s4.NUM_VISUAL_TOKENS), int(visual_dim), ],
            "z_min_shape": [PROFILE_BATCH_SIZE, int(num_latents), int(visual_dim), ],
            "question_embedding_shape": [PROFILE_BATCH_SIZE, int(question_dim), ], },
        "client": {"overall": client_stats,
            "components": {"vision_encoder": {**vision_stats, "trainable_during_own_stage": 0,
                "latency_ms_per_sample_mean": vision_latency_mean, "latency_ms_per_sample_std": vision_latency_std,
                "peak_incremental_cuda_memory_mb": vision_peak_memory_mb, "estimated_flops_per_sample": vision_flops,
                "input_shape": [PROFILE_BATCH_SIZE, 3, 224, 224], "output_shape": list(dummy_z_full.shape), },
                "question_encoder": {**question_stats, "trainable_during_own_stage": 0,
                    "latency_ms_per_sample_mean": question_latency_mean,
                    "latency_ms_per_sample_std": question_latency_std,
                    "peak_incremental_cuda_memory_mb": question_peak_memory_mb,
                    "estimated_flops_per_sample": question_flops, "input": "question text",
                    "output_shape": list(dummy_q.shape), },
                "grounder": {**grounder_stats, "trainable_during_stage_2": grounder_stats["total_parameters"],
                    "trainable_during_splitfed_server_training": 0, "latency_ms_per_sample_mean": grounder_latency_mean,
                    "latency_ms_per_sample_std": grounder_latency_std,
                    "peak_incremental_cuda_memory_mb": grounder_peak_memory_mb,
                    "estimated_flops_per_sample": grounder_flops, "input_Z_shape": list(dummy_z_full.shape),
                    "input_q_shape": list(dummy_q.shape), "output_shape": list(dummy_grounding.shape), },
                "mcsr": {**mcsr_stats, "trainable_during_stage_4": mcsr_stats["total_parameters"],
                    "trainable_during_splitfed_server_training": 0, "latency_ms_per_sample_mean": mcsr_latency_mean,
                    "latency_ms_per_sample_std": mcsr_latency_std,
                    "peak_incremental_cuda_memory_mb": mcsr_peak_memory_mb, "estimated_flops_per_sample": mcsr_flops,
                    "input_Z_shape": list(dummy_z_full.shape), "input_q_shape": list(dummy_q.shape),
                    "output_Zmin_shape": list(dummy_z_min.shape), }, },
            "client_without_mcsr": {"latency_ms_per_sample_mean": client_without_mcsr_latency_mean,
                "latency_ms_per_sample_std": client_without_mcsr_latency_std,
                "peak_incremental_cuda_memory_mb": client_without_mcsr_peak_memory_mb,
                "estimated_flops_per_sample": client_without_mcsr_flops, },
            "mcsr_added_overhead": {"additional_parameters": mcsr_stats["total_parameters"],
                "additional_parameter_memory_mb_fp32": mcsr_stats["parameter_memory_mb_fp32"],
                "direct_mcsr_latency_ms_per_sample": mcsr_latency_mean,
                "measured_client_latency_difference_ms": (client_latency_mean - client_without_mcsr_latency_mean),
                "estimated_mcsr_flops_per_sample": mcsr_flops, },
            "latency_ms_per_sample_mean": float(client_latency_mean),
            "latency_ms_per_sample_std": float(client_latency_std),
            "peak_incremental_cuda_memory_mb": client_peak_memory_mb,
            "estimated_flops_per_sample": client_flops, },
        "server": {"overall": server_stats,
            "latency_ms_per_sample_mean": float(server_latency_mean),
            "latency_ms_per_sample_std": float(server_latency_std),
            "peak_incremental_cuda_memory_mb": server_peak_memory_mb,
            "estimated_flops_per_sample": server_flops, },
        "end_to_end": {"latency_ms_per_sample_mean": float(e2e_latency_mean),
            "latency_ms_per_sample_std": float(e2e_latency_std),
            "peak_incremental_cuda_memory_mb": e2e_peak_memory_mb,
            "estimated_flops_per_sample": e2e_flops, },
        "communication": {"precision": "FP32",
            "bytes_per_value": int(BYTES_PER_VALUE),
            "full_visual_representation_bytes": int(full_visual_bytes),
            "minimal_visual_representation_bytes": int(minimal_visual_bytes),
            "question_embedding_bytes": int(question_bytes),
            "full_payload_bytes_z_plus_q": int(full_payload_bytes),
            "minimal_payload_bytes_zmin_plus_q": int(minimal_payload_bytes),
            "visual_token_payload_reduction": float(visual_reduction),
            "total_payload_reduction_including_question": float(total_payload_reduction), }, }

    print("\n" + "=" * 112)
    print("CLIENT-SIDE COMPLEXITY")
    print("=" * 112)
    print(f"Total parameters       : "f"{format_params(client_stats['total_parameters'])}")
    print(f"Trainable parameters   : "f"{format_params(client_stats['trainable_parameters'])}")
    print(f"Frozen parameters      : "f"{format_params(client_stats['frozen_parameters'])}")
    print(f"Parameter memory FP32  : "f"{client_stats['parameter_memory_mb_fp32']:.2f} MB")
    print(f"Forward latency        : "f"{client_latency_mean:.3f} ± "f"{client_latency_std:.3f} ms/sample")
    if client_peak_memory_mb is not None:
        print(f"Peak CUDA memory       : "f"{client_peak_memory_mb:.2f} MB")
    if client_flops is not None:
        print(f"Estimated FLOPs        : "f"{client_flops / 1e9:.4f} GFLOPs/sample")
    print("\nClient component parameters:")
    for name, stats in [("ViT", vision_stats), ("DistilBERT", question_stats), ("Grounder", grounder_stats),
        ("MCSR", mcsr_stats), ]:
        print(f"  {name:<12}: "f"{format_params(stats['total_parameters'])}")
    print("\n" + "=" * 112)
    print("CLIENT COMPONENT BREAKDOWN")
    print("=" * 112)
    print(f"{'Component':<14}{'Total Params':>15}{'Own-stage train':>18}"f"{'SplitFed train':>18}{'Latency ms':>14}{'GFLOPs':>14}")
    print("-" * 93)
    component_rows = [("ViT", vision_stats, 0, vision_latency_mean, vision_flops),
        ("DistilBERT", question_stats, 0, question_latency_mean, question_flops),
        ("Grounder", grounder_stats, grounder_stats["total_parameters"], grounder_latency_mean, grounder_flops),
        ("MCSR", mcsr_stats, mcsr_stats["total_parameters"], mcsr_latency_mean, mcsr_flops), ]
    for name, stats, own_train, latency, flops in component_rows:
        flops_text = f"{flops / 1e9:.4f}" if flops is not None else "N/A"
        print(f"{name:<14}"
        f"{format_params(stats['total_parameters']):>15}"
        f"{format_params(own_train):>18}"
        f"{format_params(stats['trainable_parameters']):>18}"
        f"{latency:>14.3f}"
        f"{flops_text:>14}")
    print("\nGrounder details:")
    print(f"  Input Z_full        : {tuple(dummy_z_full.shape)}")
    print(f"  Input q             : {tuple(dummy_q.shape)}")
    print(f"  Output grounding    : {tuple(dummy_grounding.shape)}")
    print(f"  Stage-2 trainable   : {format_params(grounder_stats['total_parameters'])}")
    print(f"  SplitFed trainable  : 0")
    if grounder_peak_memory_mb is not None:
        print(f"  Peak CUDA memory    : {grounder_peak_memory_mb:.2f} MB")
    print("\nMCSR details:")
    print(f"  Input Z_full        : {tuple(dummy_z_full.shape)}")
    print(f"  Input q             : {tuple(dummy_q.shape)}")
    print(f"  Output Z_min        : {tuple(dummy_z_min.shape)}")
    print(f"  Stage-4 trainable   : {format_params(mcsr_stats['total_parameters'])}")
    print(f"  SplitFed trainable  : 0")
    print(f"  Direct latency      : {mcsr_latency_mean:.3f} ms/sample")
    print(f"  Added client latency: "
    f"{client_latency_mean - client_without_mcsr_latency_mean:.3f} ms/sample")
    if mcsr_peak_memory_mb is not None:
        print(f"  Peak CUDA memory    : {mcsr_peak_memory_mb:.2f} MB")
    if mcsr_flops is not None:
        print(f"  Estimated FLOPs     : {mcsr_flops / 1e9:.4f} GFLOPs/sample")
    print("\n" + "=" * 112)
    print("SERVER-SIDE COMPLEXITY")
    print("=" * 112)
    print(f"Total parameters       : "f"{format_params(server_stats['total_parameters'])}")
    print(f"Trainable parameters   : "f"{format_params(server_stats['trainable_parameters'])}")
    print(f"Frozen parameters      : "f"{format_params(server_stats['frozen_parameters'])}")
    print(f"Parameter memory FP32  : "f"{server_stats['parameter_memory_mb_fp32']:.2f} MB")
    print(f"Forward latency        : "f"{server_latency_mean:.3f} ± "f"{server_latency_std:.3f} ms/sample")
    if server_peak_memory_mb is not None:
        print(f"Peak CUDA memory       : "f"{server_peak_memory_mb:.2f} MB")
    if server_flops is not None:
        print(f"Estimated FLOPs        : "f"{server_flops / 1e9:.4f} GFLOPs/sample")
    print("\n" + "=" * 112)
    print("COMMUNICATION AT THE SPLIT POINT")
    print("=" * 112)
    print(f"Full visual Z          : "f"{s4.NUM_VISUAL_TOKENS} x {visual_dim}")
    print(f"Minimal Z_min          : "f"{num_latents} x {visual_dim}")
    print(f"Full visual payload    : "f"{bytes_to_kb(full_visual_bytes):.2f} KB/sample")
    print(f"Z_min visual payload   : "f"{bytes_to_kb(minimal_visual_bytes):.2f} KB/sample")
    print(f"Visual reduction       : "f"{100.0 * visual_reduction:.2f}%")
    print(f"Question embedding     : "f"{bytes_to_kb(question_bytes):.2f} KB/sample")
    print(f"Full Z + q payload     : "f"{bytes_to_kb(full_payload_bytes):.2f} KB/sample")
    print(f"Z_min + q payload      : "f"{bytes_to_kb(minimal_payload_bytes):.2f} KB/sample")
    print(f"Total payload reduction: "f"{100.0 * total_payload_reduction:.2f}%")
    print("\n" + "=" * 112)
    print("END-TO-END")
    print("=" * 112)
    print(f"Forward latency        : "f"{e2e_latency_mean:.3f} ± "f"{e2e_latency_std:.3f} ms/sample")
    if e2e_peak_memory_mb is not None:
        print(f"Peak CUDA memory       : "f"{e2e_peak_memory_mb:.2f} MB")
    if e2e_flops is not None:
        print(f"Estimated FLOPs        : "f"{e2e_flops / 1e9:.4f} GFLOPs/sample")

    with open(SUMMARY_PATH, "w", encoding="utf-8", ) as f:
        json.dump(summary, f, indent=2, )
    print("\nSaved:")
    print(SUMMARY_PATH)
    print("\nNOTE:")
    print("  Stage-3 counterfactual analysis and Stage-5 causal "
          "verification are not included in deployed inference latency.")
    print("  They are training/evaluation procedures used to learn and "
          "validate the MCSR representation.")
    print("=" * 112 + "\n")

if __name__ == "__main__":
    main()
