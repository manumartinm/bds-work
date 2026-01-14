"""
MedGemma Inference Pipeline for Spinal Pathology Detection

This module provides zero-shot inference using Google's MedGemma-4B-IT model
with three novel techniques:
1. 4-bit NF4 Quantization - Memory-efficient inference
2. Chain-of-Thought (CoT) Clinical Reasoning - Step-by-step diagnostic reasoning
3. Self-Consistency Decoding - Multiple sampling with majority voting

References:
- Wei et al. (2022) "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"
- Wang et al. (2023) "Self-Consistency Improves Chain of Thought Reasoning in Language Models"

Usage:
    python medgemma_pipeline.py --data_dir ./data --output ./results/evaluation_results.ndjson
    python medgemma_pipeline.py --use_cot --self_consistency_k 5  # Enable novel techniques
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional
from collections import Counter

import torch
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
)


class MedGemmaConfig:
    """Configuration for MedGemma inference with novel techniques."""

    def __init__(
        self,
        model_id: str = "google/medgemma-4b-it",
        use_quantization: bool = True,
        max_new_tokens: int = 768,
        temperature: float = 0.1,
        do_sample: bool = True,
        device_map: str = "auto",
        # Novel Technique 1: Chain-of-Thought
        use_chain_of_thought: bool = True,
        # Novel Technique 2: Self-Consistency
        use_self_consistency: bool = False,
        self_consistency_k: int = 5,
        self_consistency_temperature: float = 0.7,
    ):
        self.model_id = model_id
        self.use_quantization = use_quantization
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        self.device_map = device_map
        # Novel techniques
        self.use_chain_of_thought = use_chain_of_thought
        self.use_self_consistency = use_self_consistency
        self.self_consistency_k = self_consistency_k
        self.self_consistency_temperature = self_consistency_temperature


class ChainOfThoughtPromptGenerator:
    """
    Generates Chain-of-Thought (CoT) clinical prompts for spinal pathology detection.
    
    Chain-of-Thought prompting encourages the model to reason step-by-step through
    the diagnostic process, improving accuracy and providing interpretable reasoning.
    
    Reference: Wei et al. (2022) "Chain-of-Thought Prompting Elicits Reasoning in LLMs"
    """

    def __init__(self):
        # Standard prompt without CoT
        self.standard_template = """You are an expert radiologist specializing in spinal imaging. Analyze this MRI image and provide a detailed clinical assessment.

Study Information:
- Imaging sequence: {sequence}
- Clinical context: Lumbar spine evaluation for back pain
- Patient presentation: Possible radiculopathy symptoms

Identify any of the following spinal pathologies:
1. Neural Foraminal Narrowing (Left/Right sides)
2. Subarticular Stenosis (Left/Right sides)
3. Spinal Canal Stenosis

Provide your assessment:

CLINICAL ASSESSMENT:
[Overall impression]

DETAILED FINDINGS:
[Specific pathologies with locations]

SEVERITY:
[Mild/Moderate/Severe]

PREDICTED_CLASS:
[One of: normal, neural_foraminal_narrowing, subarticular_stenosis, spinal_canal_stenosis]

CONFIDENCE:
[A number between 0.0 and 1.0]"""

        # Chain-of-Thought prompt with step-by-step reasoning
        self.cot_template = """You are an expert radiologist specializing in spinal imaging. Analyze this MRI image using systematic clinical reasoning.

Study Information:
- Imaging sequence: {sequence}
- Clinical context: Lumbar spine evaluation for back pain
- Patient presentation: Possible radiculopathy symptoms

Please reason through this diagnosis step-by-step:

STEP 1 - IMAGE QUALITY ASSESSMENT:
First, assess the image quality and identify the anatomical structures visible.
Think: What spinal levels are visible? Is the image adequate for diagnosis?

STEP 2 - SYSTEMATIC ANATOMICAL REVIEW:
Examine each structure systematically from top to bottom:
- Vertebral bodies: alignment, height, signal intensity
- Intervertebral discs: height, hydration, herniation
- Spinal canal: diameter, CSF signal, cord compression
- Neural foramina: patency bilaterally at each level
- Facet joints: hypertrophy, arthropathy
- Ligamentum flavum: thickness, buckling

STEP 3 - PATHOLOGY IDENTIFICATION:
Based on your systematic review, identify specific pathologies:
- Neural Foraminal Narrowing: Is there narrowing? Which side? Which level?
- Subarticular Stenosis: Is there lateral recess narrowing? Root compression?
- Spinal Canal Stenosis: Is the central canal narrowed? What's causing it?

STEP 4 - SEVERITY GRADING:
Grade the severity of identified pathologies:
- Mild: <1/3 narrowing, no nerve contact
- Moderate: 1/3-2/3 narrowing, nerve contact without compression
- Severe: >2/3 narrowing, nerve compression or displacement

STEP 5 - CLINICAL CORRELATION:
Consider how findings explain the patient's symptoms.

STEP 6 - FINAL DIAGNOSIS:
Based on your step-by-step analysis, provide your final assessment:

REASONING_SUMMARY:
[Summarize your key reasoning steps and findings]

CLINICAL ASSESSMENT:
[Overall impression of spinal condition]

DETAILED FINDINGS:
[Specific pathologies with precise anatomical locations]

SEVERITY:
[Mild/Moderate/Severe classification]

CLINICAL CORRELATION:
[Relevance to patient symptoms]

PREDICTED_CLASS:
[One of: normal, neural_foraminal_narrowing, subarticular_stenosis, spinal_canal_stenosis]

CONFIDENCE:
[A number between 0.0 and 1.0 indicating confidence in the prediction]"""

    def create_prompt(self, study_info: dict, use_cot: bool = True) -> str:
        """Create a prompt for the given study information."""
        sequence = study_info.get("series_description", "Sagittal T2/STIR")
        template = self.cot_template if use_cot else self.standard_template
        return template.format(sequence=sequence)


class SelfConsistencyDecoder:
    """
    Self-Consistency Decoding for robust predictions.
    
    Generates multiple responses with different sampling paths and aggregates
    predictions via majority voting. This improves reliability by reducing
    the impact of sampling variance.
    
    Reference: Wang et al. (2023) "Self-Consistency Improves Chain of Thought Reasoning"
    """

    def __init__(self, k: int = 5, temperature: float = 0.7):
        """
        Args:
            k: Number of reasoning paths to sample
            temperature: Sampling temperature (higher = more diverse paths)
        """
        self.k = k
        self.temperature = temperature
        self.valid_classes = [
            "normal",
            "neural_foraminal_narrowing",
            "subarticular_stenosis",
            "spinal_canal_stenosis",
        ]

    def aggregate_predictions(
        self, 
        predictions: list[dict]
    ) -> tuple[str, float, dict]:
        """
        Aggregate multiple predictions using majority voting.
        
        Args:
            predictions: List of prediction dicts with 'predicted_class' and 'confidence'
            
        Returns:
            final_class: Majority-voted class
            final_confidence: Weighted confidence score
            metadata: Aggregation statistics
        """
        # Extract classes and confidences
        classes = [p["predicted_class"] for p in predictions]
        confidences = [p["confidence"] for p in predictions]
        
        # Majority voting
        class_counts = Counter(classes)
        majority_class, majority_count = class_counts.most_common(1)[0]
        
        # Calculate agreement ratio
        agreement_ratio = majority_count / len(classes)
        
        # Weighted confidence: higher weight for predictions matching majority
        weighted_confidences = []
        for pred_class, conf in zip(classes, confidences):
            if pred_class == majority_class:
                weighted_confidences.append(conf)
        
        # Final confidence is mean of agreeing predictions, scaled by agreement
        if weighted_confidences:
            base_confidence = np.mean(weighted_confidences)
            # Boost confidence based on agreement (more agreement = higher confidence)
            final_confidence = base_confidence * (0.7 + 0.3 * agreement_ratio)
        else:
            final_confidence = 0.5
        
        final_confidence = min(1.0, max(0.0, final_confidence))
        
        # Collect metadata for analysis
        metadata = {
            "num_samples": len(predictions),
            "class_distribution": dict(class_counts),
            "agreement_ratio": agreement_ratio,
            "individual_confidences": confidences,
            "mean_confidence": np.mean(confidences),
            "confidence_std": np.std(confidences),
        }
        
        return majority_class, final_confidence, metadata


class MedGemmaInference:
    """
    MedGemma inference engine with three novel techniques:
    1. 4-bit NF4 Quantization for memory efficiency
    2. Chain-of-Thought clinical reasoning for interpretability
    3. Self-Consistency decoding for robust predictions
    """

    def __init__(self, config: MedGemmaConfig):
        self.config = config
        self.model = None
        self.processor = None
        self.prompt_generator = ChainOfThoughtPromptGenerator()
        self.self_consistency = SelfConsistencyDecoder(
            k=config.self_consistency_k,
            temperature=config.self_consistency_temperature,
        )
        self.device = None

    def load_model(self):
        """Load the MedGemma model with optional 4-bit quantization."""
        print(f"\n{'='*60}")
        print("Loading MedGemma Model")
        print(f"{'='*60}")
        print(f"Model ID: {self.config.model_id}")
        print(f"Quantization: {'4-bit NF4' if self.config.use_quantization else 'None'}")
        print(f"Chain-of-Thought: {'Enabled' if self.config.use_chain_of_thought else 'Disabled'}")
        print(f"Self-Consistency: {'Enabled (k={})'.format(self.config.self_consistency_k) if self.config.use_self_consistency else 'Disabled'}")

        if self.config.use_quantization:
            # Novel Technique 1: 4-bit NF4 Quantization with double quantization
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",  # NormalFloat4 - optimal for normally distributed weights
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,  # Quantize the quantization constants
            )
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.config.model_id,
                quantization_config=quantization_config,
                device_map=self.config.device_map,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.config.model_id,
                device_map=self.config.device_map,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_id,
            trust_remote_code=True,
        )

        self.device = next(self.model.parameters()).device
        print(f"\nModel loaded successfully!")
        print(f"Device: {self.device}")
        print(f"Memory footprint: {self.model.get_memory_footprint() / 1e9:.2f} GB")

    def _generate_single_response(
        self, 
        inputs: dict, 
        temperature: float,
        do_sample: bool = True
    ) -> str:
        """Generate a single response from the model."""
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=0.9 if do_sample else 1.0,
            )
        
        response = self.processor.batch_decode(
            outputs[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )[0]
        
        return response

    def analyze_image(self, image_path: str, study_info: dict) -> dict:
        """
        Analyze a single MRI image using configured techniques.
        
        Uses Chain-of-Thought prompting if enabled, and Self-Consistency
        decoding if enabled for more robust predictions.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        start_time = time.time()

        # Load and prepare image
        image = Image.open(image_path).convert("RGB")

        # Generate prompt (with or without Chain-of-Thought)
        prompt = self.prompt_generator.create_prompt(
            study_info, 
            use_cot=self.config.use_chain_of_thought
        )

        # Format for MedGemma chat template
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Process inputs
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        if self.config.use_self_consistency:
            # Novel Technique 3: Self-Consistency Decoding
            # Generate k different reasoning paths
            predictions = []
            responses = []
            
            for i in range(self.config.self_consistency_k):
                response = self._generate_single_response(
                    inputs,
                    temperature=self.config.self_consistency_temperature,
                    do_sample=True,
                )
                pred_class, confidence = self._parse_response(response)
                predictions.append({
                    "predicted_class": pred_class,
                    "confidence": confidence,
                })
                responses.append(response)
            
            # Aggregate predictions via majority voting
            final_class, final_confidence, sc_metadata = \
                self.self_consistency.aggregate_predictions(predictions)
            
            # Use the response from the first prediction matching majority class
            final_response = responses[0]
            for i, pred in enumerate(predictions):
                if pred["predicted_class"] == final_class:
                    final_response = responses[i]
                    break
            
            inference_time = (time.time() - start_time) * 1000
            
            return {
                "study_id": study_info.get("study_id", "unknown"),
                "response": final_response.strip(),
                "predicted_class": final_class,
                "confidence": round(final_confidence, 4),
                "inference_time_ms": round(inference_time, 2),
                "success": True,
                "technique_metadata": {
                    "chain_of_thought": self.config.use_chain_of_thought,
                    "self_consistency": {
                        "enabled": True,
                        "k": self.config.self_consistency_k,
                        "agreement_ratio": round(sc_metadata["agreement_ratio"], 3),
                        "class_distribution": sc_metadata["class_distribution"],
                        "confidence_std": round(sc_metadata["confidence_std"], 4),
                    },
                    "quantization": "4-bit NF4" if self.config.use_quantization else "none",
                },
            }
        else:
            # Standard single-pass inference
            response = self._generate_single_response(
                inputs,
                temperature=self.config.temperature,
                do_sample=self.config.do_sample,
            )
            
            inference_time = (time.time() - start_time) * 1000
            predicted_class, confidence = self._parse_response(response)
            
            return {
                "study_id": study_info.get("study_id", "unknown"),
                "response": response.strip(),
                "predicted_class": predicted_class,
                "confidence": round(confidence, 4),
                "inference_time_ms": round(inference_time, 2),
                "success": True,
                "technique_metadata": {
                    "chain_of_thought": self.config.use_chain_of_thought,
                    "self_consistency": {"enabled": False},
                    "quantization": "4-bit NF4" if self.config.use_quantization else "none",
                },
            }

    def _parse_response(self, response: str) -> tuple[str, float]:
        """Parse the model response to extract predicted class and confidence."""
        predicted_class = "normal"
        confidence = 0.5

        response_lower = response.lower()
        
        # Extract predicted class
        if "predicted_class:" in response_lower:
            try:
                class_line = response_lower.split("predicted_class:")[1].split("\n")[0]
                class_line = class_line.strip()
                valid_classes = [
                    "normal",
                    "neural_foraminal_narrowing",
                    "subarticular_stenosis",
                    "spinal_canal_stenosis",
                ]
                for vc in valid_classes:
                    if vc in class_line:
                        predicted_class = vc
                        break
            except (IndexError, ValueError):
                pass

        # Extract confidence
        if "confidence:" in response_lower:
            try:
                conf_line = response_lower.split("confidence:")[1].split("\n")[0]
                conf_value = "".join(c for c in conf_line if c.isdigit() or c == ".")
                if conf_value:
                    confidence = float(conf_value)
                    confidence = max(0.0, min(1.0, confidence))
            except (IndexError, ValueError):
                pass

        # Fallback: infer from response content
        if predicted_class == "normal" and confidence == 0.5:
            # Check for pathology mentions in reasoning
            if "neural foraminal narrowing" in response_lower:
                predicted_class = "neural_foraminal_narrowing"
                confidence = 0.75
            elif "subarticular stenosis" in response_lower:
                predicted_class = "subarticular_stenosis"
                confidence = 0.75
            elif "spinal canal stenosis" in response_lower or "central canal stenosis" in response_lower:
                predicted_class = "spinal_canal_stenosis"
                confidence = 0.75
            elif "normal" in response_lower and ("no significant" in response_lower or "no pathology" in response_lower):
                predicted_class = "normal"
                confidence = 0.85

        return predicted_class, confidence


def load_dataset(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Load dataset metadata and annotations."""
    datasets = ["processed_spider", "processed_lsd", "processed_osf", "processed_tseg"]
    all_metadata = []

    for dataset in datasets:
        metadata_path = data_dir / dataset / "metadata.csv"
        if metadata_path.exists():
            df = pd.read_csv(metadata_path)
            df["dataset_source"] = dataset.replace("processed_", "").upper()
            df["image_dir"] = str(data_dir / f"{dataset}_jpgs")
            all_metadata.append(df)

    if not all_metadata:
        raise ValueError(f"No metadata found in {data_dir}")

    combined = pd.concat(all_metadata, ignore_index=True)

    # Load annotations if available
    annotations_path = data_dir / "coords_rsna_improved.csv"
    annotations = None
    if annotations_path.exists():
        annotations = pd.read_csv(annotations_path)

    return combined, {"annotations": annotations}


def get_ground_truth(study_id: int, annotations: Optional[pd.DataFrame]) -> str:
    """Get ground truth label for a study from annotations."""
    if annotations is None:
        return "unknown"

    study_annotations = annotations[annotations["study_id"] == study_id]
    if len(study_annotations) == 0:
        return "normal"

    conditions = study_annotations["condition"].value_counts()
    if len(conditions) == 0:
        return "normal"

    top_condition = conditions.index[0].lower()
    if "neural foraminal" in top_condition:
        return "neural_foraminal_narrowing"
    elif "subarticular" in top_condition:
        return "subarticular_stenosis"
    elif "spinal canal" in top_condition or "central" in top_condition:
        return "spinal_canal_stenosis"

    return "normal"


def run_inference(
    config: MedGemmaConfig,
    data_dir: Path,
    output_path: Path,
    max_samples: Optional[int] = None,
):
    """Run inference on the dataset and save results."""
    print("\n" + "=" * 60)
    print("MedGemma Zero-Shot Spinal Pathology Detection")
    print("=" * 60)
    print("\nNovel Techniques Applied:")
    print("  1. 4-bit NF4 Quantization" if config.use_quantization else "  1. No Quantization")
    print("  2. Chain-of-Thought Clinical Reasoning" if config.use_chain_of_thought else "  2. Standard Prompting")
    print(f"  3. Self-Consistency Decoding (k={config.self_consistency_k})" if config.use_self_consistency else "  3. Single-Pass Inference")

    # Environment info
    print(f"\nExecution Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")

    # Load dataset
    print("\nLoading dataset...")
    metadata, extra = load_dataset(data_dir)
    annotations = extra.get("annotations")
    print(f"Total samples: {len(metadata)}")

    if max_samples:
        metadata = metadata.head(max_samples)
        print(f"Limited to: {max_samples} samples")

    # Initialize inference engine
    inference_engine = MedGemmaInference(config)
    inference_engine.load_model()

    # Run inference
    print("\nRunning inference...")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    with open(output_path, "w") as f:
        for idx, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Processing"):
            try:
                # Construct image path
                image_name = f"{row['idx']}.jpg"
                image_path = Path(row["image_dir"]) / image_name

                if not image_path.exists():
                    image_path = Path(row["image_dir"]) / f"{row['study_id']}.jpg"

                if not image_path.exists():
                    print(f"Image not found: {image_path}")
                    continue

                study_info = {
                    "study_id": row.get("study_id", idx),
                    "series_description": row.get("series_description", "Sagittal T2/STIR"),
                    "dataset_source": row.get("dataset_source", "UNKNOWN"),
                }

                # Run inference with configured techniques
                result = inference_engine.analyze_image(str(image_path), study_info)

                # Add ground truth
                ground_truth = get_ground_truth(study_info["study_id"], annotations)
                result["ground_truth"] = ground_truth
                result["predicted"] = result["predicted_class"]
                result["correct"] = result["predicted_class"] == ground_truth

                # Write result
                f.write(json.dumps(result) + "\n")
                f.flush()
                results.append(result)

            except Exception as e:
                print(f"Error processing {row.get('idx', idx)}: {e}")
                continue

    # Summary
    print("\n" + "=" * 60)
    print("Inference Complete")
    print("=" * 60)
    print(f"Total processed: {len(results)}")
    if results:
        correct = sum(1 for r in results if r.get("correct", False))
        print(f"Accuracy: {correct / len(results):.2%}")
        avg_time = np.mean([r["inference_time_ms"] for r in results])
        print(f"Average inference time: {avg_time:.2f} ms")
        
        # Self-consistency statistics
        if config.use_self_consistency:
            agreement_ratios = [
                r.get("technique_metadata", {}).get("self_consistency", {}).get("agreement_ratio", 0)
                for r in results
            ]
            if agreement_ratios:
                print(f"Average self-consistency agreement: {np.mean(agreement_ratios):.2%}")
    
    print(f"Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="MedGemma Zero-Shot Spinal Pathology Detection with Novel Techniques"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Path to data directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/evaluation_results.ndjson",
        help="Output path for results",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="google/medgemma-4b-it",
        help="HuggingFace model ID",
    )
    # Technique 1: Quantization
    parser.add_argument(
        "--no_quantization",
        action="store_true",
        help="Disable 4-bit NF4 quantization",
    )
    # Technique 2: Chain-of-Thought
    parser.add_argument(
        "--use_cot",
        action="store_true",
        default=True,
        help="Enable Chain-of-Thought clinical reasoning (default: enabled)",
    )
    parser.add_argument(
        "--no_cot",
        action="store_true",
        help="Disable Chain-of-Thought prompting",
    )
    # Technique 3: Self-Consistency
    parser.add_argument(
        "--self_consistency",
        action="store_true",
        help="Enable Self-Consistency decoding with majority voting",
    )
    parser.add_argument(
        "--self_consistency_k",
        type=int,
        default=5,
        help="Number of reasoning paths for Self-Consistency (default: 5)",
    )
    parser.add_argument(
        "--self_consistency_temp",
        type=float,
        default=0.7,
        help="Temperature for Self-Consistency sampling (default: 0.7)",
    )
    # General parameters
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to process",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=768,
        help="Maximum new tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature for single-pass inference",
    )

    args = parser.parse_args()

    config = MedGemmaConfig(
        model_id=args.model_id,
        use_quantization=not args.no_quantization,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        use_chain_of_thought=not args.no_cot,
        use_self_consistency=args.self_consistency,
        self_consistency_k=args.self_consistency_k,
        self_consistency_temperature=args.self_consistency_temp,
    )

    run_inference(
        config=config,
        data_dir=Path(args.data_dir),
        output_path=Path(args.output),
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
