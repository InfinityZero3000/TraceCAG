# LexiLingo — Unified LoRA Adapter: Báo Cáo Fine-tuning

**Notebook:** `finetune_qwen_lora.v3.0.ipynb`  
**Version:** 3.0 (Profile: `quality-v3.4-clean-v2-stable-tutor`)  
**Ngày hoàn thành:** 2026-05-29  
**Trạng thái:** `training_completed`

---

## 1. Tổng Quan

Fine-tune **Qwen3-1.7B** với một **unified LoRA adapter duy nhất** để xử lý đồng thời 5 tasks trong ứng dụng học tiếng Anh LexiLingo:

| Task | Mô tả |
|------|--------|
| `fluency` | Chấm điểm độ trôi chảy (0.0–1.0) |
| `vocabulary` | Phân loại cấp độ từ vựng (A1–C2) |
| `grammar` | Sửa lỗi ngữ pháp (GEC) |
| `dialogue` | Sinh hội thoại tự nhiên |
| `explanation` | Giải thích ngữ pháp / từ vựng (tutor) |

---

## 2. Môi Trường & Thư Viện

### 2.1 Nền tảng chạy
- **Platform:** Google Colab (GPU T4)
- **Checkpoint storage:** Google Drive (`/content/drive/MyDrive/LexiLingo/`)
- **Seed:** 42 (reproducibility)

### 2.2 Thư viện chính

| Thư viện | Vai trò |
|----------|---------|
| `unsloth` | Tối ưu LoRA training: 2× nhanh hơn, giảm 70% VRAM |
| `transformers ≥ 4.41.0` | Model loading, Trainer, TrainingArguments |
| `peft ≥ 0.10.0` | LoRA adapter (CAUSAL_LM) |
| `trl ≥ 0.18.2` | SFTTrainer, EarlyStoppingCallback |
| `bitsandbytes ≥ 0.43.1` | 4-bit quantization (NF4), paged AdamW |
| `datasets ≥ 3.4.1` | Load JSONL train/val/test |
| `torch` | Backend GPU, mixed precision |
| `pymongo` | MongoDB logging middleware |
| `jiwer` | WER metric cho fluency |
| `bert-score` | Semantic similarity evaluation |
| `scikit-learn` | Accuracy, F1, confusion matrix |

### 2.3 Cấu hình bộ nhớ GPU
```
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```
Tránh phân mảnh bộ nhớ VRAM, giảm OOM khi training dài.

---

## 3. Mô Hình Cơ Sở & Cấu Hình LoRA

### 3.1 Base Model
- **Model:** `Qwen/Qwen3-1.7B`
- **Max sequence length:** 1024 tokens
- **Quantization (load):** 4-bit NF4 (double quant, compute dtype fp16)
- **Load path:** Unsloth `FastLanguageModel` (fallback: `AutoModelForCausalLM` + BitsAndBytesConfig)

### 3.2 LoRA Configuration

| Tham số | Giá trị |
|---------|---------|
| `task_type` | `CAUSAL_LM` |
| `r` (rank) | **48** |
| `lora_alpha` | **96** (scale = alpha/r = 2.0) |
| `lora_dropout` | **0.06** |
| `bias` | `none` |
| `target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |

> Tất cả 7 projection layers của Transformer đều được fine-tune, bao gồm cả FFN (gate/up/down). Điều này giúp adapter học được cả attention patterns và feed-forward representations.

---

## 4. Dữ Liệu Huấn Luyện

### 4.1 Nguồn dữ liệu
- **Format:** JSONL (`train_clean.jsonl`, `val_clean.jsonl`, `test_clean.jsonl`)
- **Pipeline làm sạch:** `clean-v2` — bổ sung harder tutor-explanation targets
- **Storage:** Google Drive → `training_data_clean_v2/`

### 4.2 Phân phối dataset

| Split | Samples | dialogue | explanation | fluency | grammar | vocabulary |
|-------|---------|----------|-------------|---------|---------|------------|
| **Train** | 23,428 | 5,296 (22.6%) | 3,715 (15.9%) | 4,024 (17.2%) | 4,707 (20.1%) | 5,686 (24.3%) |
| **Validation** | 1,620 | 349 (21.5%) | 208 (12.8%) | 381 (23.5%) | 309 (19.1%) | 373 (23.0%) |
| **Test** | 5,581 | 1,345 (24.1%) | 208 (3.7%) | 1,445 (25.9%) | 1,174 (21.0%) | 1,409 (25.3%) |

### 4.3 Token statistics (supervised labels)

| Split | Samples (sau filter) | Mean tokens | P50 tokens | P95 tokens |
|-------|----------------------|-------------|------------|------------|
| Train | 23,309 | 60.2 | 36 | 145 |
| Validation | 1,607 | 58.1 | 32 | 147 |
| Test | 5,559 | 54.1 | 29 | 152 |

### 4.4 Tokenization & Loss Masking
- Chỉ tính loss trên **assistant response tokens** (`assistant_only_loss = True`)
- Prompt tokens (system + user) bị mask thành `-100`
- Filter bỏ các mẫu có < **8 supervised tokens** (`min_supervised_tokens = 8`)

---

## 5. Cấu Hình Huấn Luyện

### 5.1 Training Hyperparameters

| Tham số | Giá trị |
|---------|---------|
| `num_train_epochs` | **4** |
| `per_device_train_batch_size` | 2 |
| `gradient_accumulation_steps` | 12 |
| **Effective batch size** | **24** |
| `learning_rate` | **8e-5** |
| `lr_scheduler_type` | `cosine` |
| `warmup_ratio` | 0.10 |
| `weight_decay` | 0.02 |
| `max_grad_norm` | **0.25** |
| `adam_beta2` | 0.95 |
| `optimizer` | `paged_adamw_8bit` |
| `fp16` | True (T4 GPU) |
| `gradient_checkpointing` | True |
| `group_by_length` | True |
| `dataloader_num_workers` | 2 |

### 5.2 Checkpoint & Evaluation

| Tham số | Giá trị |
|---------|---------|
| `eval_steps` | 150 |
| `save_steps` | 150 |
| `save_total_limit` | 5 |
| `eval_accumulation_steps` | 8 |
| `metric_for_best_model` | `eval_token_accuracy_macro_tasks` |
| Best checkpoint | `checkpoint-2850` |

---

## 6. Thuật Toán & Kỹ Thuật

### 6.1 LoRA (Low-Rank Adaptation)
Thay vì fine-tune toàn bộ trọng số W, LoRA học thêm 2 ma trận nhỏ A và B:

```
ΔW = B × A     (rank r = 48)
W_effective = W_frozen + (alpha/r) × ΔW
```

Scale factor `alpha/r = 96/48 = 2.0` — giúp gradient ổn định hơn so với standard setting (alpha = r).

### 6.2 4-bit NF4 Quantization (QLoRA)
- Base model nạp ở 4-bit NF4 với double quantization
- Tiết kiệm ~75% VRAM so với fp32, ~50% so với fp16
- Adapter LoRA vẫn train ở fp16 (mixed precision)

### 6.3 Paged AdamW 8-bit
- Optimizer state được quantize xuống 8-bit
- Paging sang CPU RAM khi VRAM đầy
- Giảm peak VRAM ~30% so với standard AdamW

### 6.4 Metric đánh giá: Token Accuracy

Thay vì dùng ROUGE/BLEU thông thường, hệ thống sử dụng **token-level accuracy**:

```python
# Shift: predict token t+1 from token t
preds_shift = preds[:, :-1]
labels_shift = labels[:, 1:]

# Chỉ tính trên supervised tokens (không phải -100)
valid_mask = labels_shift != -100
token_acc = mean(preds_shift[valid_mask] == labels_shift[valid_mask])
```

Hai aggregation:
- **Macro**: trung bình đơn giản giữa các tasks (metric chính cho best model)
- **Weighted**: trung bình có trọng số theo số lượng mẫu mỗi task

### 6.5 Cosine LR Scheduler với Warmup
```
epoch:  0  →  0.1   : linear warmup  (0 → 8e-5)
epoch:  0.1 →  4.0  : cosine decay   (8e-5 → ~0)
```

---

## 7. Callbacks & Cơ Chế Dừng Sớm

### 7.1 QualityGateEarlyStopCallback (Custom)
Dừng training dựa trên 3 điều kiện:

| Điều kiện | Tham số |
|-----------|---------|
| Đạt quality target rồi không cải thiện | `quality_target=0.78`, `patience_after_target=4` |
| Validation plateau (loss không giảm) | `plateau_patience=5`, `plateau_loss_min_delta=0.01` |
| Degradation sau khi đạt peak | `degradation_metric_drop=0.035`, `degradation_loss_ratio=1.25` |

### 7.2 StabilityGuardCallback (Custom)
Bảo vệ khỏi fp16/QLoRA instability:
- Phát hiện **NaN/Inf loss** → dừng sau `non_finite_patience=2` lần
- Phát hiện **loss spike** (> 5× median) → giảm LR × 0.8, dừng sau `spike_patience=3` lần

### 7.3 EarlyStoppingCallback (HuggingFace)
- `early_stopping_patience = 5`
- `early_stopping_threshold = 0.001`
- Metric theo dõi: `eval_token_accuracy_macro_tasks`

### 7.4 CheckpointArtifactCallback (Custom)
Tự động lưu artifacts tại mỗi checkpoint:
- `checkpoint_summary.json`
- `metrics_snapshot.json`
- `training_history.json` + `training_history.csv`
- `loss_curve.png`
- `macro_task_accuracy_curve.png`

---

## 8. Kết Quả Đạt Được

### 8.1 Tổng quan kết quả

| Split | Loss | Token Acc | Macro Task Acc | Weighted Task Acc |
|-------|------|-----------|----------------|-------------------|
| **Train sample** | 0.3122 | 0.8950 | 0.9368 | 0.9378 |
| **Validation** | 0.4355 | 0.8150 | **0.8735** | 0.8868 |
| **Test** | 0.5318 | 0.8277 | **0.8730** | 0.8988 |

> Best checkpoint: **step 2850** với `eval_token_accuracy_macro_tasks = 0.8735`  
> Quality target (`0.78`) đã **vượt qua** ở cả validation và test.

### 8.2 Kết quả chi tiết theo task

#### Validation set
| Task | Token Accuracy |
|------|---------------|
| `fluency` | **0.9912** |
| `grammar` | **0.9566** |
| `vocabulary` | **0.9493** |
| `explanation` | 0.7529 |
| `dialogue` | 0.7177 |

#### Test set
| Task | Token Accuracy |
|------|---------------|
| `fluency` | **0.9911** |
| `grammar` | **0.9562** |
| `vocabulary` | **0.9504** |
| `explanation` | 0.7518 |
| `dialogue` | 0.7154 |

### 8.3 Nhận xét

- **Fluency, Grammar, Vocabulary** đạt kết quả rất tốt (>95%), phù hợp với tính chất structured output của các task này.
- **Dialogue và Explanation** thấp hơn (~71–75%) do output mang tính open-ended và creative, khó predict chính xác từng token.
- **Generalization tốt**: khoảng cách val/test rất nhỏ (0.8735 vs 0.8730), không có dấu hiệu overfitting đáng kể.
- **Train vs Val gap nhỏ** trên macro metric (0.9368 vs 0.8735) — mô hình học được generalization, không chỉ memorize.

---

## 9. Artifacts & Checkpoint

### 9.1 Đường dẫn
| Artifact | Path |
|----------|------|
| Adapter (LoRA weights) | `/content/drive/MyDrive/LexiLingo/unified_lora_adapter/unified_lora_adapter` |
| Best checkpoint | `/content/drive/MyDrive/LexiLingo/unified_lora_adapter/checkpoint-2850` |
| Training state | `unified_lora_adapter/training_state.json` |

### 9.2 Final artifacts (step 3888)
| File | Mô tả |
|------|--------|
| `checkpoint_summary.json` | Tóm tắt checkpoint cuối |
| `metrics_snapshot.json` | Snapshot metrics tại best step |
| `training_history.json/csv` | Toàn bộ log history |
| `loss_curve.png` | Biểu đồ train/eval loss |
| `macro_task_accuracy_curve.png` | Biểu đồ accuracy theo task |
| `final_split_eval_results.json` | Kết quả đánh giá đầy đủ 3 splits |

---

## 10. Cấu Hình Đánh Giá Cuối (Final Evaluation)

Sau khi training hoàn thành, script chạy full evaluation với:

| Tham số | Giá trị |
|---------|---------|
| `max_new_tokens` (fluency/vocab) | 96 |
| `max_new_tokens` (grammar) | 128 |
| `max_new_tokens` (dialogue) | 160 |
| `max_new_tokens` (explanation) | 220 |
| `max_generation_time_seconds` | 20.0 |
| `max_input_tokens` | 1024 |
| Metrics bổ sung | WER (jiwer), BERTScore (optional) |
| Test samples | Tất cả 5,559 samples |
| Train eval samples | 1,000 samples (sampled) |
