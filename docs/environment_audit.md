## 29 June 2026

Environment:
Deepak_Prakash

Changes Required:
- Transformer:
- bitsandbytes: Installion needed?
- accelerate: unchanged 



Qwen 2.5-VL

Reason:
Qwen2.5-VL requires newer Transformers.

Current Transformers : 4.46.3
Qwen Import:
FAILED

Reason:
Qwen2_5_VLForConditionalGeneration missing.





Current Environment Situation:
Deepak_Prakash

ENVIRONMENT SNAPSHOT
============================================================
Python       : 3.9.13 (main, Aug 25 2022, 23:26:10) 
[GCC 11.2.0]
Torch        : 2.6.0+cu124
CUDA Runtime : 12.4
Transformers : 4.46.3
Accelerate   : 1.10.1




Transformers : 4.49.0
Torch        : 2.6.0
CUDA         : 12.4
Accelerate   : 1.10.1

BitsAndBytes : Pending verification

Status:
Storage cleaned and ready for package installation.







# Multimodal Benchmark Project
## Environment Status Report
### Date: 30 June 2026

---

# Overall Progress

This document records the current state of the project after setting up the common environment for running Vision Language Models (VLMs).

The goal is to have one stable environment that can be reused for every VLM instead of repeatedly creating new environments.

Current working environment:

Linux Account:
yashv7523

Python:
3.9.13

CUDA (Torch):
12.4

GPU:
2 × RTX 3090

Transformers:
4.49.0

Accelerate:
Working

Torch:
2.6.0

---

# Folder Structure

Current project location

Deepak/
    AnjaliSingh/
        multimodal_benchmark/
            data/
            models/
            notebooks/
            outputs/
            metrics/
            docs/
            requirements/
            scripts/

Documentation will always be stored inside docs/.

---

# Major Work Completed

## 1. Project Organization

✓ Clean project structure created.

✓ Documentation folder created.

✓ Models folder created.

✓ Notebook folder separated.

✓ Outputs folder separated.

---

## 2. Environment Upgraded

Originally:

Transformers 4.46.3

Qwen2.5-VL classes unavailable.

Upgraded successfully to:

Transformers 4.49.0

Result:

Qwen2_5_VLForConditionalGeneration imports successfully.

No further Transformer upgrade currently required.

---

## 3. GPU Check

GPU status checked.

Result:

CUDA available.

RTX 3090 detected.

GPU memory available.

GPU itself is NOT the bottleneck.

---

## 4. Storage Investigation

Large storage issue discovered.

Disk full was NOT caused by GPU memory.

It was caused by Linux account storage.

Investigation revealed:

~/.cache/huggingface

occupied

179 GB

Major storage consumers included:

Tabula-8B

Qwen2.5-14B

Qwen2.5-7B

DeepSeek

Gemma

Airavata

OpenHathi

etc.

Most of these were old cached models.

---

## 5. Permission

Supervisor permission obtained before deleting models.

Deleted models:

✓ DeepSeek

✓ Gemma

✓ Qwen2.5-14B

✓ Qwen2.5-7B

✓ Airavata

✓ OpenHathi

Tabula remained because ownership/details were still being confirmed.

Result:

HuggingFace cache reduced

179 GB

↓

81 GB

Server free storage increased to approximately

99 GB.

---

## 6. BitsAndBytes Investigation

Initially:

bitsandbytes installation failed.

Reason:

No disk space.

After storage cleanup:

Installation succeeds.

Package now exists.

However importing fails.

Current error:

cannot find -lcuda

This is NOT a Python package issue.

This is NOT a storage issue anymore.

This is NOT a Transformers issue.

This is NOT a Torch issue.

---

# Current Technical Issue

bitsandbytes imports fail because Triton attempts to compile CUDA utilities.

The linker searches for:

libcuda.so

64-bit version.

Current system has:

libcuda.so.1

but not

libcuda.so

for x86_64.

Therefore:

gcc

fails during compilation with

cannot find -lcuda

This appears to be a system configuration issue rather than a project issue.

Likely requires:

Administrator

or

System maintainer

to adjust CUDA linker configuration.

---

# Environment Status

Python:
✓ Working

Torch:
✓ Working

CUDA:
✓ Working

GPU:
✓ Working

Transformers:
✓ Working

Accelerate:
✓ Working

Qwen Import:
✓ Working

bitsandbytes:
Installed
Import currently blocked by CUDA linker configuration.

---

# Important Conclusion

The project environment is now approximately 95% ready.

The remaining blocker is ONLY:

bitsandbytes CUDA linker issue.

Everything else required for running VLMs is ready.

---

# Planned Next Steps

Priority 1

Attempt loading:

Qwen2.5-VL-3B

without bitsandbytes.

Load using:

torch_dtype=float16

device_map="auto"

No 4-bit quantization.

Reason:

3B model should fit comfortably on RTX3090.

If successful:

Proceed with inference pipeline.

---

Priority 2

Complete notebook:

01_load_qwen25_vl.ipynb

Verify:

Model loading

Processor loading

Single image inference

Single text inference

Text + Image inference

---

Priority 3

Run pilot inference.

Dataset:

20 samples

↓

400 samples

↓

Entire dataset

---

Priority 4

After Qwen pipeline is stable,

repeat exactly the same process for:

MiniCPM-V

InternVL2.5

LLaVA-NeXT

IDEFICS2

InstructBLIP

Only one model should be worked on at a time.

---

# Long-Term Pipeline

For each VLM:

1.
Load model

↓

2.
Verify loading

↓

3.
Run one sample

↓

4.
Run 20 samples

↓

5.
Run 400 samples

↓

6.
Generate outputs

↓

7.
Calculate BLEU

↓

8.
Calculate ROUGE

↓

9.
Calculate BERTScore

↓

10.
Save metrics

↓

11.
Move to next model

---

# Things NOT To Change

Do NOT upgrade Torch unless absolutely necessary.

Do NOT downgrade Transformers.

Do NOT create multiple environments.

Keep using the common environment.

Avoid installing unnecessary packages.

---

# Current Confidence

Environment:
★★★★★

Storage:
★★★★★

Project structure:
★★★★★

Transformers:
★★★★★

CUDA runtime:
★★★★★

bitsandbytes:
★★☆☆☆

Remaining work:

Model loading.








Date: 30 June 2026

Environment Status

Python: 3.9.13
Torch: 2.6.0+cu124
Torchvision: 0.21.0+cu124 (JUST Loaded)
Transformers: 4.53.3
Accelerate: 1.10.1

Model:
Qwen/Qwen2.5-VL-3B-Instruct

Status:
✓ Processor loads successfully
✓ Model loads successfully
✓ GPU detected
✓ Ready for inference















---

# Update: 01 July 2026

## Environment Verification

Environment Name:
Deepak_Prakash

Python
✓ 3.9.13

Torch
✓ 2.6.0+cu124

Torchvision
✓ 0.21.0+cu124

CUDA Runtime
✓ 12.4

Transformers
✓ 4.53.3

Accelerate
✓ 1.10.1

GPU
✓ 2 × NVIDIA RTX3090 detected

Storage
✓ Approximately 99 GB available after HuggingFace cache cleanup.

---

## Qwen2.5-VL Verification

Model

Qwen/Qwen2.5-VL-3B-Instruct

Status

✓ Imports successfully

✓ Processor loads successfully

✓ Model loads successfully

✓ device_map="auto" works

✓ Model distributed across available GPUs

✓ Ready for inference

---

## Torchvision

Previous Issue

AutoProcessor required torchvision.

Status

Resolved.

Installed

torchvision==0.21.0+cu124

Processor now loads normally.

---

## bitsandbytes

Status

Still not required.

Current issue remains

cannot find -lcuda

Decision

Do not use 4-bit quantization.

Continue using

torch_dtype=torch.float16

device_map="auto"

---

## Current Remaining Work

Prompt Engineering

In Progress

Inference Pipeline

In Progress

Metrics

Pending

Remaining Models

Pending

- LLaVA-NeXT
- IDEFICS2
- InstructBLIP
- MiniCPM-V
- InternVL2.5










---

# Update: 01 July 2026 (Model Loading Progress)

## Environment Status

Environment Name

Deepak_Prakash

Python
3.9.13

Torch
2.6.0+cu124

Torchvision
0.21.0+cu124

Transformers
4.53.3

Accelerate
1.10.1

CUDA Runtime
12.4

GPUs
2 × NVIDIA RTX3090 (24 GB)

Status

Environment frozen.

No further package upgrades planned.

---

## Storage

HuggingFace Cache

133 GB

Available Storage (/mnt/Data)

Approximately 47 GB

Status

Sufficient storage remains for remaining VLM downloads.

---

## BitsAndBytes

Status

Not used.

Import still fails because of server linker issue
(cannot find -lcuda).

Decision

Continue using

torch_dtype=torch.float16

device_map="auto"

for all models.

No 4-bit quantization.

---

## Verified Models

### Qwen2.5-VL-3B-Instruct

Status

✓ Processor loaded

✓ Model loaded

✓ Multi-GPU

✓ device_map="auto"

✓ Ready for inference

---

### LLaVA-NeXT (llava-v1.6-mistral-7b-hf)

Status

✓ Processor loaded

✓ Model loaded

✓ Multi-GPU

✓ device_map="auto"

✓ Ready for inference

---

### IDEFICS2-8B

Status

✓ Processor loaded

✓ Model loaded

✓ Multi-GPU

✓ device_map="auto"

✓ Ready for inference

---

### InstructBLIP-Flan-T5-XL

Status

✓ Processor loaded

✓ Model loaded

✓ Multi-GPU

✓ device_map="auto"

✓ Ready for inference

---

## GPU Verification

All loading notebooks completed successfully.

GPU memory released after validation by shutting down notebook kernels.

Current idle GPU memory:

GPU0 : ~8 MiB

GPU1 : ~8 MiB

Environment ready for loading remaining VLMs.

---

## Remaining Models

Pending

- InternVL2.5-4B
- MiniCPM-V-2.6

Next task

Validate loading of InternVL2.5-4B.




## Environment Status (2026-07-01)

Python              : 3.9.13
PyTorch             : 2.6.0+cu124
Transformers        : 4.53.3
Accelerate          : 1.10.1

CUDA                : Available
GPUs                : 2 × NVIDIA RTX 3090 (24 GB)

Model Loading
--------------
✓ Qwen2.5-VL-3B-Instruct
✓ LLaVA-NeXT
✓ IDEFICS2-8B
✓ InstructBLIP (Flan-T5 XL)
✓ InternVL2.5-4B
⏳ MiniCPM-V-2.6 (authentication required)

Loading Strategy
----------------
- torch_dtype=torch.float16
- device_map="auto"
- Accelerate-based model partitioning
- One frozen environment shared across all VLMs
- No BitsAndBytes or 4-bit quantization


7. Deliverables from this session (file manifest)

All delivered to /mnt/user-data/outputs/ during the session:

Core pipeline (Qwen) — ⚠️ superseded by the Section 4 regression, needs reverting:


benchmark_config.py
common_utils.py
11_qwen_text_only_inference.py
12_qwen_image_only_inference_FINAL.py
13_qwen_text_image_inference_FINAL.py
updated_triage_cell.py (small snippet to paste into 11/12/13's last cell)


LLaVA-NeXT — standalone, not yet integrated:


PASTE_LATER_llava_build_inputs_snippet.py
21_llava_text_only_inference.py
22_llava_image_only_inference.py
23_llava_text_image_inference.py


IDEFICS2 — standalone, not yet integrated:


PASTE_LATER_idefics2_build_inputs_snippet.py
31_idefics2_text_only_inference.py
32_idefics2_image_only_inference.py
33_idefics2_text_image_inference.py


InstructBLIP — standalone, not yet integrated:


PASTE_LATER_instructblip_build_inputs_snippet.py
41_instructblip_text_only_SKIPPED_explanation.py (explanatory stub, not runnable code)
42_instructblip_image_only_inference.py
43_instructblip_text_image_inference.py


Every notebook above (LLaVA/IDEFICS2/InstructBLIP) includes a one-row manual
verification cell immediately before the full 20-row batch call — prints
inputs.keys(), pixel_values.shape, and a sample raw generation, so a bad
integration is caught on row 1, not after processing all 20.