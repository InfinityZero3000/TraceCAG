#!/usr/bin/env python3
"""
extract_kg.py - LexiLingo Knowledge Graph Extractor & Pipeline
===================================================
Pipeline: Dataset thô -> Tiền xử lý -> Xây dựng KG -> Tạo Entity Card -> Knowledge Prefix

Extracts learning concepts, vocabulary words, error patterns, and their relations
from raw or clean datasets using the Groq API. Includes real-time checkpointing
and automatic API key rotation.
"""

import os
import re
import csv
import json
import time
import hashlib
import threading
import argparse
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any, Optional
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

# ─── Config & Constants ────────────────────────────────────────────────────
ALLOWED_ENTITY_TYPES = {"Concept", "Vocabulary", "ErrorPattern", "WordClass", "CEFRLevel", "Domain"}

ALLOWED_RELATIONS = {
    "prerequisite_of",
    "related_to",
    "corrected_to",
    "has_error_pattern",
    "has_cefr_level",
    "belongs_to_domain",
    "part_of_speech",
    "defined_as",
    "example_sentence"
}

# Relation mapping to handle slight variations in LLM outputs
RELATION_MAPPINGS = {
    "is_prerequisite_of": "prerequisite_of",
    "prerequisite": "prerequisite_of",
    "related": "related_to",
    "is_related_to": "related_to",
    "correct_to": "corrected_to",
    "corrects_to": "corrected_to",
    "has_error": "has_error_pattern",
    "error_pattern": "has_error_pattern",
    "cefr": "has_cefr_level",
    "level": "has_cefr_level",
    "domain": "belongs_to_domain",
    "in_domain": "belongs_to_domain",
    "pos": "part_of_speech",
    "definition": "defined_as",
    "meaning": "defined_as",
    "example": "example_sentence",
    "usage": "example_sentence"
}

# Thread Locks
checkpoint_lock = threading.Lock()
key_lock = threading.Lock()

# Global rotation index
current_key_idx = 0

def get_next_groq_key(keys: List[str]) -> str:
    """Get the current API key based on rotation index."""
    global current_key_idx
    with key_lock:
        return keys[current_key_idx % len(keys)]

def rotate_groq_key(keys: List[str]):
    """Advance the rotation index to use the next API key."""
    global current_key_idx
    with key_lock:
        current_key_idx = (current_key_idx + 1) % len(keys)

# ─── Helper & Preprocessing Functions ──────────────────────────────────────
def clean_text(text: Any) -> str:
    """Normalize whitespace and clean input string."""
    if text is None:
        return ""
    text_str = str(text)
    text_str = re.sub(r'\s+', ' ', text_str)
    return text_str.strip()

def get_canonical_key(name: Any) -> str:
    """Generate a clean, lowercase key for entity matching/merging."""
    if name is None:
        return ""
    name_str = str(name)
    if not name_str:
        return ""
    cleaned = re.sub(r'[^a-z0-9\s-]', '', name_str.lower())
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def make_stable_id(label: Any, entity_type: Any) -> str:
    """Create a stable identifier: type:snake_case_label."""
    label_str = str(label)
    type_str = str(entity_type)
    clean_label = get_canonical_key(label_str)
    snake = re.sub(r'[\s-]+', '_', clean_label)
    if not snake:
        snake = f"unknown_{hash(label_str) & 0xffffffff}"
    return f"{type_str.lower()}:{snake}"

def extract_messages_text(sample: dict) -> str:
    """Extract messages content from LexiLingo sample."""
    messages = sample.get("messages", [])
    text_parts = []
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        text_parts.append(f"{role.capitalize()}: {content}")
    return "\n".join(text_parts)

def compile_sample_text(sample: Any, index: int) -> Tuple[str, str]:
    """Compile sample content into a prompt string and return (content, source_id)."""
    source_id = f"sample_{index}"

    if isinstance(sample, dict):
        metadata = sample.get("metadata", {})
        if isinstance(metadata, dict) and metadata.get("source"):
            source_id = f"{metadata.get('source')}_{index}"

        task = sample.get("task", "")
        task_str = f"Task: {task}\n" if task else ""

        if "messages" in sample:
            msgs_text = extract_messages_text(sample)
            return f"{task_str}--- Sample Content ---\n{msgs_text}", source_id
        elif "input" in sample:
            inp = sample.get("input", "")
            out = json.dumps(sample.get("output", {}), ensure_ascii=False)
            return f"{task_str}--- Sample Content ---\nInput: {inp}\nOutput: {out}", source_id
        else:
            content = json.dumps(sample, ensure_ascii=False)
            return f"--- Sample Content ---\n{content}", source_id
    else:
        return f"--- Sample Content ---\n{str(sample)}", source_id

def looks_english(text: str, max_non_ascii_ratio: float = 0.2) -> bool:
    """Check if the text is mostly English based on ASCII ratio."""
    if not text:
        return False
    try:
        text_clean = text.split(" | fluency:")[0]
        non_ascii = sum(1 for c in text_clean if ord(c) > 127)
        return (non_ascii / max(1, len(text_clean))) <= max_non_ascii_ratio
    except Exception:
        return False

def preprocess_raw_samples(raw_samples: List[Any], min_input_chars: int = 5) -> List[dict]:
    """
    Preprocess raw samples:
    1. Text normalization & cleaning.
    2. Filter out non-English content (looks_english ratio).
    3. Global & per-task deduplication using MD5 hash.
    4. Remove extremely short inputs.
    """
    print(f"Starting Preprocessing on {len(raw_samples)} raw samples...")
    clean_samples = []
    seen_hashes = set()

    dropped_short = 0
    dropped_non_english = 0
    dropped_duplicate = 0

    for idx, sample in enumerate(raw_samples):
        task = "general"
        input_text = ""
        output_obj = {}
        metadata_obj = {}

        if isinstance(sample, dict):
            task = sample.get("task", "general")
            metadata_obj = sample.get("metadata", {})

            if "input" in sample:
                input_text = sample["input"]
                output_obj = sample.get("output", {})
            elif "messages" in sample:
                for msg in sample["messages"]:
                    if msg.get("role") == "user":
                        input_text = msg.get("content", "")
                        break
                for msg in sample["messages"]:
                    if msg.get("role") == "assistant":
                        try:
                            output_obj = json.loads(msg.get("content", ""))
                        except:
                            output_obj = {"response": msg.get("content", "")}
            else:
                input_text = json.dumps(sample, ensure_ascii=False)
        else:
            input_text = str(sample)

        input_text = input_text.strip()

        # 1. Length check
        if len(input_text) < min_input_chars:
            dropped_short += 1
            continue

        # 2. English check
        if not looks_english(input_text):
            dropped_non_english += 1
            continue

        # 3. Deduplication using stable hash
        norm_text = re.sub(r"\s+", " ", input_text.lower()).strip()
        shash = hashlib.md5(f"{task}::{norm_text}".encode("utf-8")).hexdigest()
        if shash in seen_hashes:
            dropped_duplicate += 1
            continue
        seen_hashes.add(shash)

        # Save preprocessed sample
        preprocessed = {
            "task": task,
            "input": clean_text(input_text),
            "output": output_obj,
            "metadata": dict(metadata_obj)
        }
        preprocessed["metadata"].setdefault("raw_text", input_text)

        if isinstance(sample, dict) and "messages" in sample:
            msgs = []
            for m in sample["messages"]:
                msgs.append({
                    "role": m.get("role", "user"),
                    "content": clean_text(m.get("content", ""))
                })
            preprocessed["messages"] = msgs

        clean_samples.append(preprocessed)

    print(f"Preprocessing completed:")
    print(f"  - Total In      : {len(raw_samples)}")
    print(f"  - Dropped Short : {dropped_short}")
    print(f"  - Dropped Non-EN: {dropped_non_english}")
    print(f"  - Dropped Dupes : {dropped_duplicate}")
    print(f"  - Total Clean Out: {len(clean_samples)}")
    return clean_samples

# ─── Groq API Calling Logic ───────────────────────────────────────────────
def call_groq_api(
    sample_text: str,
    api_keys: List[str],
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.0
) -> Optional[dict]:
    """Call Groq API with JSON mode to extract entities and quadruples (rotates keys on 429/401)."""
    url = "https://api.groq.com/openai/v1/chat/completions"

    system_prompt = """You are an expert language education AI specializing in Knowledge Graph extraction.
Your task is to extract learning concepts, vocabulary words, error patterns, and their relationships from the given educational sample.

ALLOWED ENTITY TYPES:
- Concept: Grammar or vocabulary rules, linguistic concepts (e.g., "Present Simple", "Relative Clauses", "Subject-Verb Agreement").
- Vocabulary: Specific words, phrases, spelling, or terms (e.g., "travel", "Vietnam", "worth").
- ErrorPattern: Specific types of learner mistakes (e.g., "article omission", "wrong preposition", "spelling mistake").
- WordClass: Part of speech (e.g., "Noun", "Verb", "Adjective").
- CEFRLevel: English proficiency levels (e.g., "A1", "A2", "B1", "B2", "C1", "C2").
- Domain: Semantic topics or categories (e.g., "Transport", "Emotions", "Academic").

ALLOWED RELATION PREDICATES (Schema):
- prerequisite_of: Indicates that the Subject entity must be learned or understood before the Object entity.
- related_to: Indicates a semantic relationship between two entities.
- corrected_to: Subject (incorrect form/spelling/usage) is corrected to Object (correct form/spelling/usage).
- has_error_pattern: Links a language pattern or sentence to an ErrorPattern.
- has_cefr_level: Links a Concept or Vocabulary to a CEFRLevel.
- belongs_to_domain: Links an entity to a Domain.
- part_of_speech: Links a Vocabulary entity to its WordClass.
- defined_as: Explains the meaning or usage of an entity.
- example_sentence: Provides an example sentence illustrating the entity.

CRITICAL RULES:
1. Do NOT extract or invent any fact that is not directly supported by evidence in the provided sample. Every relationship must have direct evidence from the sample.
2. The Subject and Object in quadruples MUST correspond to entities defined in the "entities" list.
3. Every quadruple must have a "context" object containing:
   - evidence: The exact text snippet from the sample that proves this fact.
   - confidence: A float between 0.0 and 1.0 indicating your certainty.
   - sentence_id: (Optional) The sentence index or identifier if available.
   - domain: (Optional) The task domain (e.g. grammar, vocabulary, fluency).
   - time: (Optional) A time reference if mentioned.
   - condition: (Optional) Any specific condition under which the relationship holds.

Output your response ONLY as a JSON object with the following structure:
{
  "entities": [
    {
      "name": "Unique entity name (e.g., 'Present Simple' or 'Vietnam')",
      "type": "One of the allowed entity types",
      "aliases": ["Alternative names/spellings used"],
      "description": "Brief description of the entity"
    }
  ],
  "quadruples": [
    {
      "subject": "Entity name (must match an entity name in the list above)",
      "predicate": "One of the allowed relation predicates",
      "object": "Entity name (must match an entity in the list) or a value",
      "evidence": "Exact quote or text snippet from the sample",
      "confidence": 0.0 to 1.0,
      "sentence_id": "optional string or int",
      "domain": "optional string",
      "time": "optional string",
      "condition": "optional string"
    }
  ]
}"""

    max_retries = 8
    backoff_factor = 2
    for attempt in range(max_retries):
        # Dynamically retrieve the current rotated key
        api_key = get_next_groq_key(api_keys)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": sample_text}
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"}
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=30)
            if response.status_code == 200:
                resp_json = response.json()
                content = resp_json.get("choices", [{}])[0].get("message", {}).get("content", "")
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    clean_content = content
                    if "```" in content:
                        match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
                        if match:
                            clean_content = match.group(1)
                        else:
                            match = re.search(r'```\s*(.*?)\s*```', content, re.DOTALL)
                            if match:
                                clean_content = match.group(1)
                    return json.loads(clean_content.strip())
            elif response.status_code == 429:
                # Rotate key immediately to distribute load on retry
                print("[Warning] Rate limit (429). Rotating to next key.")
                rotate_groq_key(api_keys)
                wait_time = backoff_factor ** attempt
                time.sleep(wait_time)
            elif response.status_code == 401:
                print("[Error] Invalid key (401). Rotating.")
                rotate_groq_key(api_keys)
                time.sleep(1)
            else:
                print(f"[Error] Groq API returned {response.status_code}: {response.text}")
                time.sleep(2)
        except Exception as e:
            print(f"[Error] API request failed: {e}")
            time.sleep(2)

    return None

# ─── Pipeline Runner ───────────────────────────────────────────────────────
def run_extraction_pipeline(
    input_file: Path,
    output_dir: Path,
    num_samples: int,
    groq_key: str,
    groq_model: str,
    conf_threshold: float,
    unc_threshold: float,
    concurrency: int,
    skip_preprocess: bool,
    delay: float
) -> None:
    # 1. Read dataset
    samples = []

    if input_file.is_dir():
        print(f"Loading all JSON/JSONL datasets from directory: {input_file}")
        unified_file = input_file / "unified_training_data.json"
        if unified_file.exists():
            print(f"Found unified training data file: {unified_file.name}")
            with open(unified_file, 'r', encoding='utf-8') as f:
                samples.extend(json.load(f))
        else:
            for file in input_file.glob("*.json"):
                if file.name != "clean_report.json" and "report" not in file.name:
                    print(f"Loading raw file: {file.name}")
                    with open(file, 'r', encoding='utf-8') as f:
                        try:
                            data = json.load(f)
                            if isinstance(data, list):
                                samples.extend(data)
                            else:
                                samples.append(data)
                        except Exception as e:
                            print(f"Error reading {file.name}: {e}")
            for file in input_file.glob("*.jsonl"):
                print(f"Loading raw file: {file.name}")
                with open(file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            samples.append(json.loads(line))
    else:
        print(f"Reading dataset file: {input_file}")
        ext = input_file.suffix.lower()
        if ext == '.jsonl':
            with open(input_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
        elif ext == '.json':
            with open(input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    samples = data
                else:
                    samples = [data]
        elif ext == '.csv':
            with open(input_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                samples = list(reader)
        else:
            with open(input_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        samples.append(line.strip())

    total_found = len(samples)
    print(f"Loaded {total_found} raw samples.")

    # 2. Preprocess raw samples
    if not skip_preprocess:
        samples = preprocess_raw_samples(samples)
    else:
        print("Skipping preprocessing step as requested.")

    # Apply limit if specified
    if num_samples > 0:
        samples = samples[:num_samples]

    print(f"Total clean samples to be indexed/processed: {len(samples)}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Parse API keys
    groq_keys = [k.strip() for k in groq_key.split(",") if k.strip()]
    if not groq_keys:
        raise ValueError("No valid Groq API keys provided.")
    print(f"Loaded {len(groq_keys)} Groq API keys for rotation.")

    # 4. Load Checkpoint file (for resuming)
    checkpoint_file = output_dir / "kg_checkpoint.jsonl"
    checkpoint_cache = {}

    if checkpoint_file.exists():
        print(f"Loading existing checkpoint file: {checkpoint_file.name}")
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        checkpoint_cache[record["hash"]] = record["extraction"]
                    except:
                        pass
        print(f"Loaded {len(checkpoint_cache)} cached extractions from checkpoint.")

    # 5. Extract entities & quadruples
    extracted_results = []
    pending_samples = []

    for idx, sample in enumerate(samples):
        comp_text, source_id = compile_sample_text(sample, idx)
        norm_text = re.sub(r"\s+", " ", comp_text.lower()).strip()
        shash = hashlib.md5(f"{sample.get('task','general')}::{norm_text}".encode("utf-8")).hexdigest()

        if shash in checkpoint_cache:
            extracted_results.append({
                "index": idx,
                "sample": sample,
                "extraction": checkpoint_cache[shash],
                "source_id": source_id,
                "hash": shash
            })
        else:
            pending_samples.append({
                "index": idx,
                "sample": sample,
                "comp_text": comp_text,
                "source_id": source_id,
                "hash": shash
            })

    print(f"Status: {len(extracted_results)} cached, {len(pending_samples)} pending Groq API calls.")

    if pending_samples:
        print(f"Launching Groq API queries for {len(pending_samples)} pending samples...")

        def process_pending(idx_in_pending, item):
            if delay > 0:
                time.sleep(delay * (idx_in_pending % concurrency))

            shash = item["hash"]
            comp_text = item["comp_text"]
            source_id = item["source_id"]
            idx = item["index"]

            cleaned_input = clean_text(comp_text)

            # API query with key rotation
            res = call_groq_api(cleaned_input, groq_keys, groq_model)

            if res:
                with checkpoint_lock:
                    with open(checkpoint_file, "a", encoding="utf-8") as f:
                        checkpoint_record = {
                            "hash": shash,
                            "source_id": source_id,
                            "extraction": res
                        }
                        f.write(json.dumps(checkpoint_record, ensure_ascii=False) + "\n")
            return idx, item["sample"], res, source_id, shash

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(process_pending, i, item): item
                for i, item in enumerate(pending_samples)
            }

            for future in as_completed(futures):
                item = futures[future]
                try:
                    idx, sample, res, src_id, shash = future.result()
                    if res:
                        extracted_results.append({
                            "index": idx,
                            "sample": sample,
                            "extraction": res,
                            "source_id": src_id,
                            "hash": shash
                        })
                        print(f"  [Progress] Processed sample {idx+1}/{len(samples)}: Extracted {len(res.get('entities', []))} entities, {len(res.get('quadruples', []))} quadruples.")
                    else:
                        print(f"  [Progress] Processed sample {idx+1}/{len(samples)}: Groq extraction failed or empty.")
                except Exception as exc:
                    print(f"  [Error] Sample index {item['index']} generated an exception: {exc}")

    # 6. Normalize entities and resolve duplicates/aliases
    entity_registry: Dict[str, Dict[str, Any]] = {}
    canonical_name_to_key: Dict[str, str] = {}

    print("Normalizing entities and resolving duplicates/aliases...")
    for item in extracted_results:
        extraction = item["extraction"]
        entities = extraction.get("entities", [])

        for ent in entities:
            raw_name = ent.get("name", "")
            raw_etype = ent.get("type", "Concept")
            name = str(raw_name).strip() if raw_name is not None else ""
            etype = str(raw_etype).strip() if raw_etype is not None else "Concept"

            if not name:
                continue
            if etype not in ALLOWED_ENTITY_TYPES:
                etype = "Concept"

            canon_key = get_canonical_key(name)
            aliases = set(get_canonical_key(a) for a in ent.get("aliases", []) if a)
            aliases.add(canon_key)

            matched_key = None
            for key in entity_registry:
                if key == canon_key or key in aliases or any(a in entity_registry[key]["aliases"] for a in aliases):
                    matched_key = key
                    break

            description = clean_text(ent.get("description", ""))

            if matched_key:
                entity_registry[matched_key]["aliases"].update(aliases)
                entity_registry[matched_key]["aliases"].add(canon_key)

                if len(name) > len(entity_registry[matched_key]["label"]):
                    entity_registry[matched_key]["label"] = name
                if len(description) > len(entity_registry[matched_key]["description"]):
                    entity_registry[matched_key]["description"] = description
            else:
                entity_registry[canon_key] = {
                    "label": name,
                    "type": etype,
                    "aliases": aliases,
                    "description": description
                }

            canonical_name_to_key[canon_key] = canon_key
            for alias in aliases:
                canonical_name_to_key[alias] = canon_key
            canonical_name_to_key[name.lower()] = canon_key

    # Assign stable IDs
    entity_id_map: Dict[str, str] = {}
    nodes_out: List[dict] = []

    for key, ent in entity_registry.items():
        stable_id = make_stable_id(ent["label"], ent["type"])
        entity_id_map[key] = stable_id

        nodes_out.append({
            "id": stable_id,
            "label": ent["label"],
            "aliases": sorted(list(ent["aliases"])),
            "type": ent["type"],
            "description": ent["description"] if ent["description"] else None,
            "properties": {}
        })

    print(f"Generated {len(nodes_out)} canonical nodes.")

    # 7. Extract and validate Quadruples
    quadruples_out: List[dict] = []
    edges_out: List[dict] = []

    def resolve_to_stable_id(name: Any) -> Optional[str]:
        if name is None:
            return None
        name_str = str(name).strip()
        if not name_str:
            return None
        ckey = get_canonical_key(name_str)
        canon_key = canonical_name_to_key.get(ckey) or canonical_name_to_key.get(name_str.lower())
        if canon_key:
            return entity_id_map.get(canon_key)
        return None

    print("Validating schema and formatting quadruples...")
    for item in extracted_results:
        extraction = item["extraction"]
        raw_quads = extraction.get("quadruples", [])
        source_id = item["source_id"]

        for q in raw_quads:
            raw_sub = q.get("subject", "")
            raw_pred = q.get("predicate", "")
            raw_obj = q.get("object", "")

            sub_raw = str(raw_sub).strip() if raw_sub is not None else ""
            pred_raw = str(raw_pred).strip() if raw_pred is not None else ""
            obj_raw = str(raw_obj).strip() if raw_obj is not None else ""

            predicate = RELATION_MAPPINGS.get(pred_raw.lower(), pred_raw)
            if predicate not in ALLOWED_RELATIONS:
                continue

            sub_id = resolve_to_stable_id(sub_raw)
            if not sub_id:
                canon_key = get_canonical_key(sub_raw)
                if canon_key:
                    sub_id = make_stable_id(sub_raw, "Concept")
                    entity_id_map[canon_key] = sub_id
                    canonical_name_to_key[canon_key] = canon_key
                    canonical_name_to_key[sub_raw.lower()] = canon_key
                    nodes_out.append({
                        "id": sub_id,
                        "label": sub_raw,
                        "aliases": [canon_key],
                        "type": "Concept",
                        "description": "Auto-generated node",
                        "properties": {}
                    })
                else:
                    continue

            obj_id = resolve_to_stable_id(obj_raw)
            is_literal = False

            if not obj_id:
                if predicate == "has_cefr_level":
                    level_clean = get_canonical_key(obj_raw).upper()
                    if level_clean in {"A1", "A2", "B1", "B2", "C1", "C2"}:
                        obj_id = f"cefrlevel:{level_clean.lower()}"
                        if not any(n["id"] == obj_id for n in nodes_out):
                            nodes_out.append({
                                "id": obj_id,
                                "label": level_clean,
                                "aliases": [level_clean.lower()],
                                "type": "CEFRLevel",
                                "description": f"CEFR Level {level_clean}",
                                "properties": {}
                            })
                elif predicate == "part_of_speech":
                    pos_clean = get_canonical_key(obj_raw)
                    if pos_clean:
                        obj_id = f"wordclass:{pos_clean}"
                        if not any(n["id"] == obj_id for n in nodes_out):
                            nodes_out.append({
                                "id": obj_id,
                                "label": obj_raw,
                                "aliases": [pos_clean],
                                "type": "WordClass",
                                "description": f"Word Class: {obj_raw}",
                                "properties": {}
                            })
                elif predicate == "belongs_to_domain":
                    dom_clean = get_canonical_key(obj_raw)
                    if dom_clean:
                        obj_id = f"domain:{dom_clean}"
                        if not any(n["id"] == obj_id for n in nodes_out):
                            nodes_out.append({
                                "id": obj_id,
                                "label": obj_raw,
                                "aliases": [dom_clean],
                                "type": "Domain",
                                "description": f"Semantic domain: {obj_raw}",
                                "properties": {}
                            })

                if not obj_id:
                    obj_id = obj_raw
                    is_literal = True

            conf = q.get("confidence", 1.0)
            if not isinstance(conf, (int, float)):
                try:
                    conf = float(conf)
                except ValueError:
                    conf = 1.0

            if conf < conf_threshold:
                continue

            uncertain = conf < unc_threshold

            context = {
                "evidence": clean_text(q.get("evidence", "")),
                "source_id": source_id,
                "confidence": conf,
                "uncertain": uncertain
            }
            for key in ["sentence_id", "domain", "time", "condition"]:
                if key in q and q[key]:
                    context[key] = q[key]

            quad = {
                "subject": sub_id,
                "predicate": predicate,
                "object": obj_id,
                "context": context
            }
            quadruples_out.append(quad)

            if not is_literal:
                edges_out.append({
                    "source": sub_id,
                    "target": obj_id,
                    "relation": predicate,
                    "confidence": conf,
                    "source_id": source_id,
                    "uncertain": uncertain
                })

    # Update properties
    for quad in quadruples_out:
        sub_id = quad["subject"]
        pred = quad["predicate"]
        obj = quad["object"]
        if pred in {"defined_as", "example_sentence"}:
            for n in nodes_out:
                if n["id"] == sub_id:
                    if pred not in n["properties"]:
                        n["properties"][pred] = []
                    if obj not in n["properties"][pred]:
                        n["properties"][pred].append(obj)

    # 8. Generate Entity Cards
    print("Generating Entity Cards...")
    entity_cards: Dict[str, dict] = {}
    for node in nodes_out:
        node_id = node["id"]
        relations = []

        for edge in edges_out:
            if edge["source"] == node_id:
                target_node = next((n for n in nodes_out if n["id"] == edge["target"]), None)
                target_label = target_node["label"] if target_node else edge["target"]
                relations.append({
                    "type": "outgoing",
                    "relation": edge["relation"],
                    "target": edge["target"],
                    "target_label": target_label,
                    "confidence": edge["confidence"],
                    "uncertain": edge["uncertain"]
                })
            elif edge["target"] == node_id:
                source_node = next((n for n in nodes_out if n["id"] == edge["source"]), None)
                source_label = source_node["label"] if source_node else edge["source"]
                relations.append({
                    "type": "incoming",
                    "relation": edge["relation"],
                    "source": edge["source"],
                    "source_label": source_label,
                    "confidence": edge["confidence"],
                    "uncertain": edge["uncertain"]
                })

        literal_relations = []
        for quad in quadruples_out:
            if quad["subject"] == node_id and quad["predicate"] in {"defined_as", "example_sentence"}:
                literal_relations.append({
                    "type": "property",
                    "relation": quad["predicate"],
                    "value": quad["object"],
                    "confidence": quad["context"]["confidence"],
                    "uncertain": quad["context"]["uncertain"],
                    "evidence": quad["context"]["evidence"]
                })

        entity_cards[node_id] = {
            "id": node_id,
            "label": node["label"],
            "type": node["type"],
            "aliases": node["aliases"],
            "description": node["description"],
            "properties": node["properties"],
            "relations": relations,
            "literal_properties": literal_relations
        }

    # 9. Build Knowledge Prefix
    print("Building Knowledge Prefix...")
    knowledge_lines = []
    for edge in edges_out:
        if not edge["uncertain"]:
            src_node = next((n for n in nodes_out if n["id"] == edge["source"]), None)
            tgt_node = next((n for n in nodes_out if n["id"] == edge["target"]), None)
            src_lbl = f"{src_node['label']} ({src_node['type']})" if src_node else edge["source"]
            tgt_lbl = f"{tgt_node['label']} ({tgt_node['type']})" if tgt_node else edge["target"]

            line = f"- ({src_lbl}) -[{edge['relation']}]-> ({tgt_lbl}) [Source: {edge['source_id']}]"
            if line not in knowledge_lines:
                knowledge_lines.append(line)

    for quad in quadruples_out:
        if not quad["context"]["uncertain"] and quad["predicate"] in {"defined_as", "example_sentence"}:
            src_node = next((n for n in nodes_out if n["id"] == quad["subject"]), None)
            src_lbl = f"{src_node['label']} ({src_node['type']})" if src_node else quad["subject"]
            line = f"- ({src_lbl}) -[{quad['predicate']}]-> \"{quad['object']}\" [Source: {quad['context']['source_id']}]"
            if line not in knowledge_lines:
                knowledge_lines.append(line)

    knowledge_prefix = "[LEXILINGO KNOWLEDGE BASE]\n" + "\n".join(knowledge_lines)

    # 10. Generate Fine-tune Samples
    print("Exporting fine-tune samples...")
    finetune_samples = []
    for item in extracted_results:
        idx = item["index"]
        orig_sample = item["sample"]
        source_id = item["source_id"]

        sample_quads = [q for q in quadruples_out if q["context"]["source_id"] == source_id]

        involved_node_ids = set()
        for q in sample_quads:
            involved_node_ids.add(q["subject"])
            if isinstance(q["object"], str) and (":" in q["object"]):
                involved_node_ids.add(q["object"])

        sample_kb_lines = []
        for edge in edges_out:
            if not edge["uncertain"] and (edge["source"] in involved_node_ids or edge["target"] in involved_node_ids):
                src_n = next((n for n in nodes_out if n["id"] == edge["source"]), None)
                tgt_n = next((n for n in nodes_out if n["id"] == edge["target"]), None)
                src_lbl = f"{src_n['label']} ({src_n['type']})" if src_n else edge["source"]
                tgt_lbl = f"{tgt_n['label']} ({tgt_n['type']})" if tgt_n else edge["target"]

                line = f"- ({src_lbl}) -[{edge['relation']}]-> ({tgt_lbl})"
                if line not in sample_kb_lines:
                    sample_kb_lines.append(line)

        for q in sample_quads:
            if not q["context"]["uncertain"] and q["predicate"] in {"defined_as", "example_sentence"}:
                src_n = next((n for n in nodes_out if n["id"] == q["subject"]), None)
                src_lbl = f"{src_n['label']} ({src_n['type']})" if src_n else q["subject"]
                line = f"- ({src_lbl}) -[{q['predicate']}]-> \"{q['object']}\""
                if line not in sample_kb_lines:
                    sample_kb_lines.append(line)

        augmented_messages = []
        if sample_kb_lines:
            kb_str = "[LEXILINGO KNOWLEDGE CONTEXT]\n" + "\n".join(sample_kb_lines)
            system_msg = {
                "role": "system",
                "content": f"You are a helpful educational assistant. Use the following knowledge context if relevant to ground your responses:\n{kb_str}"
            }
            augmented_messages.append(system_msg)

        if isinstance(orig_sample, dict) and "messages" in orig_sample:
            augmented_messages.extend(orig_sample["messages"])
        else:
            comp_text, _ = compile_sample_text(orig_sample, idx)
            augmented_messages.append({"role": "user", "content": comp_text})
            augmented_messages.append({"role": "assistant", "content": json.dumps(item.get("extraction", {}))})

        ft_sample = {
            "task": orig_sample.get("task", "general") if isinstance(orig_sample, dict) else "general",
            "messages": augmented_messages,
            "metadata": {
                "source_id": source_id,
                "has_kg_context": len(sample_kb_lines) > 0,
                "original_metadata": orig_sample.get("metadata", {}) if isinstance(orig_sample, dict) else {}
            }
        }
        finetune_samples.append(ft_sample)

    # 11. Save final output files
    preprocessed_dataset_file = output_dir / "preprocessed_dataset.jsonl"
    with open(preprocessed_dataset_file, 'w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')

    nodes_file = output_dir / "nodes.json"
    nodes_file.write_text(json.dumps(nodes_out, indent=2, ensure_ascii=False), encoding="utf-8")

    edges_file = output_dir / "edges.json"
    edges_file.write_text(json.dumps(edges_out, indent=2, ensure_ascii=False), encoding="utf-8")

    quads_file = output_dir / "quadruples.json"
    quads_file.write_text(json.dumps(quadruples_out, indent=2, ensure_ascii=False), encoding="utf-8")

    cards_file = output_dir / "entity_cards.json"
    cards_file.write_text(json.dumps(entity_cards, indent=2, ensure_ascii=False), encoding="utf-8")

    prefix_file = output_dir / "knowledge_prefix.txt"
    prefix_file.write_text(knowledge_prefix, encoding="utf-8")

    ft_file = output_dir / "finetune_samples.jsonl"
    with open(ft_file, 'w', encoding='utf-8') as f:
        for s in finetune_samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')

    print(f"\nExtraction completed successfully!")
    print(f"Artifacts exported to: {output_dir}")
    print(f"  - preprocessed_dataset.jsonl: {len(samples)} clean samples")
    print(f"  - nodes.json              : {len(nodes_out)} nodes")
    print(f"  - edges.json              : {len(edges_out)} edges")
    print(f"  - quadruples.json         : {len(quadruples_out)} quadruples")
    print(f"  - entity_cards.json       : {len(entity_cards)} cards")
    print(f"  - knowledge_prefix.txt    : {len(knowledge_lines)} facts in base")
    print(f"  - finetune_samples.jsonl  : {len(finetune_samples)} samples")

# ─── Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LexiLingo Knowledge Graph Extractor Pipeline")
    parser.add_argument(
        "--input-file",
        default="/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development/scripts/downloaded_datasets",
        help="Path to training dataset file or folder containing task datasets"
    )
    parser.add_argument(
        "--output-dir",
        default="/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development/datasets/kg_output",
        help="Directory to save output files"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=-1,
        help="Number of samples to process (use -1 for all)"
    )
    parser.add_argument(
        "--groq-key",
        default=os.getenv("GROQ_API_KEYS") or os.getenv("GROQ_API_KEY", ""),
        help="Groq API Key (comma-separated list for rotation)"
    )
    parser.add_argument(
        "--groq-model",
        default="llama-3.1-8b-instant",
        help="Groq Chat Completion Model ID"
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Threshold to discard quadruples (default 0.5)"
    )
    parser.add_argument(
        "--uncertain-threshold",
        type=float,
        default=0.75,
        help="Threshold to mark quadruple as uncertain (default 0.75)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Number of concurrent api worker threads"
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip cleaning and deduplication steps"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Staggered delay in seconds between starting parallel queries (default 0.1)"
    )
    args = parser.parse_args()

    run_extraction_pipeline(
        input_file=Path(args.input_file),
        output_dir=Path(args.output_dir),
        num_samples=args.num_samples,
        groq_key=args.groq_key,
        groq_model=args.groq_model,
        conf_threshold=args.confidence_threshold,
        unc_threshold=args.uncertain_threshold,
        concurrency=args.concurrency,
        skip_preprocess=args.skip_preprocess,
        delay=args.delay
    )
