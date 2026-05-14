"""Chandra OCR 2 — OCR/layout-aware document parsing (Qwen3.5-VL based)."""
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

print(f"[module] loading at t={time.time()}", flush=True)
sys.stdout.flush()
import torch
print(f"[module] torch {torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
sys.stdout.flush()
from PIL import Image
from cog import BasePredictor, Input, Path
sys.stdout.flush()

WEIGHTS = "/src/weights/chandra-ocr-2"

DEFAULT_PROMPT = (
    "Extract all text from this document image. Preserve original layout, tables, "
    "and structure using markdown formatting. For tables, use markdown tables. "
    "For lists, use markdown lists. Maintain reading order."
)


class Predictor(BasePredictor):
    def setup(self):
        t0 = time.time()
        print(f"[setup] === START === t={t0}", flush=True)
        sys.stdout.flush()
        self.model = None
        self.processor = None
        self.setup_error = None
        try:
            from transformers import AutoProcessor, AutoModelForImageTextToText
            print(f"[setup] loading processor", flush=True)
            self.processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
            print(f"[setup] loading model", flush=True)
            sys.stdout.flush()
            self.model = AutoModelForImageTextToText.from_pretrained(
                WEIGHTS, local_files_only=True,
                torch_dtype=torch.bfloat16, device_map="auto",
            )
            self.model.eval()
            print(f"[setup] DONE (t={time.time()-t0:.1f}s)", flush=True)
            sys.stdout.flush()
        except Exception as e:
            import traceback
            print(f"[setup] FATAL: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            self.setup_error = f"setup failed: {e}"

    def predict(
        self,
        image: Path = Input(description="Imagem de documento (PDF page, scan, foto)."),
        prompt: str = Input(default="", description="(Opcional) prompt customizado."),
        max_new_tokens: int = Input(default=2048, ge=128, le=8192,
            description="Documentos longos precisam mais tokens."),
        temperature: float = Input(default=0.0, ge=0.0, le=2.0),
    ) -> str:
        if self.model is None:
            return f"Erro: {getattr(self, 'setup_error', '?')}"
        t0 = time.time()
        pil = Image.open(image).convert("RGB")
        if not prompt:
            prompt = DEFAULT_PROMPT

        messages = [{"role": "user", "content": [
            {"type": "image", "image": pil},
            {"type": "text", "text": prompt},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device, dtype=torch.bfloat16)

        input_len = inputs["input_ids"].shape[-1]
        do_sample = temperature > 0.0
        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
        if do_sample: gen_kwargs["temperature"] = temperature

        with torch.inference_mode():
            output = self.model.generate(**inputs, **gen_kwargs)
        text = self.processor.decode(output[0][input_len:], skip_special_tokens=True)
        print(f"[predict] generated {output.shape[-1]-input_len} tokens in {time.time()-t0:.1f}s", flush=True)
        return text.strip()
