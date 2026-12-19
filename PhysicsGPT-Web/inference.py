import os
from typing import Any, Dict, List, Optional, Tuple
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

defaultModelId = os.getenv("PHYSICSGPT_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
defaultAdapterPath = os.getenv(
    "PHYSICSGPT_ADAPTER_PATH",
    "SchrodingerJAG/PhysicsGPT-0.1"
)
defaultSystemPrompt = (
    "You are PhysicsGPT, a precise and helpful physics tutor. "
    "Explain concepts clearly, state valid equations with symbols and SI units, "
    "and show step-by-step reasoning for numerical problems."
)


class PhysicsInferenceEngine:
    def __init__(
        self,
        modelId: str = defaultModelId,
        adapterPath: str = defaultAdapterPath,
        systemPrompt: str = defaultSystemPrompt,
    ) -> None:
        self.modelId = modelId
        self.adapterPath = adapterPath
        self.systemPrompt = systemPrompt
        self.isReady = False
        self.loadError: Optional[str] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = None
        self.model = None
        self._initializeModel()

    def _initializeModel(self) -> None:
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.modelId)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"

            useAutoDeviceMap = self.device.type == "cuda"
            baseModel = AutoModelForCausalLM.from_pretrained(
                self.modelId,
                dtype=self.dtype,
                device_map="auto" if useAutoDeviceMap else None,
                low_cpu_mem_usage=True,
                use_kernels=False,
            )
            if not useAutoDeviceMap:
                baseModel.to(self.device)

            peftModel = PeftModel.from_pretrained(baseModel, self.adapterPath)
            peftModel.eval()
            self.model = peftModel
            self.isReady = True
            self.loadError = None
        except Exception as exc:
            self.isReady = False
            self.loadError = f"Failed to initialize PhysicsGPT inference engine: {exc}"
            self.model = None

    def _formatMessages(
        self,
        question: str,
        history: Optional[List[Any]] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.systemPrompt}
        ]

        if history:
            for item in history:
                if isinstance(item, dict) and "role" in item and "content" in item:
                    roleValue = str(item["role"])
                    contentValue = str(item["content"]).strip()
                    if roleValue in ("user", "assistant") and contentValue:
                        messages.append({"role": roleValue, "content": contentValue})
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    userTurn, assistantTurn = item[0], item[1]
                    if userTurn and str(userTurn).strip():
                        messages.append({"role": "user", "content": str(userTurn).strip()})
                    if assistantTurn and str(assistantTurn).strip():
                        messages.append({"role": "assistant", "content": str(assistantTurn).strip()})

        messages.append({"role": "user", "content": question.strip()})
        return messages

    def generateResponse(
        self,
        question: str,
        history: Optional[List[Any]] = None,
        max_new_tokens: int = 400,
        temperature: float = 0.3,
    ) -> str:
        if not question or not question.strip():
            return "Please enter a physics question so I can help."

        if not self.isReady or self.model is None or self.tokenizer is None:
            return self.loadError or "Model is not initialized."

        try:
            formattedMessages = self._formatMessages(question, history=history)
            promptText = self.tokenizer.apply_chat_template(
                formattedMessages,
                tokenize=False,
                add_generation_prompt=True,
            )
            encodedInputs = self.tokenizer(
                promptText,
                return_tensors="pt",
            )
            targetDevice = next(self.model.parameters()).device
            inputIds = encodedInputs["input_ids"].to(targetDevice)
            attentionMask = encodedInputs.get("attention_mask")
            if attentionMask is not None:
                attentionMask = attentionMask.to(targetDevice)

            safeTokens = max(16, min(int(max_new_tokens), 1024))
            safeTemp = max(0.0, float(temperature))
            doSample = safeTemp > 0.0

            genKwargs: Dict[str, Any] = {
                "input_ids": inputIds,
                "max_new_tokens": safeTokens,
                "do_sample": doSample,
                "repetition_penalty": 1.05,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if attentionMask is not None:
                genKwargs["attention_mask"] = attentionMask
            if doSample:
                genKwargs["temperature"] = safeTemp

            with torch.inference_mode():
                outputIds = self.model.generate(**genKwargs)

            promptLength = inputIds.shape[-1]
            generatedSlice = outputIds[0][promptLength:]
            replyText = self.tokenizer.decode(
                generatedSlice,
                skip_special_tokens=True,
            ).strip()

            return replyText if replyText else "No response text was generated."
        except Exception as exc:
            return f"Error during response generation: {exc}"


_activeEngine: Optional[PhysicsInferenceEngine] = None
_activeConfig: Optional[Tuple[str, str]] = None


def getInferenceEngine(
    modelId: str = defaultModelId,
    adapterPath: str = defaultAdapterPath,
) -> PhysicsInferenceEngine:
    global _activeEngine, _activeConfig
    requestedConfig = (modelId, adapterPath)
    if _activeEngine is None or _activeConfig != requestedConfig:
        _activeEngine = PhysicsInferenceEngine(
            modelId=modelId,
            adapterPath=adapterPath,
        )
        _activeConfig = requestedConfig
    return _activeEngine


def generate_response(
    question: str,
    history: Optional[List[Any]] = None,
    max_new_tokens: int = 400,
    temperature: float = 0.3,
) -> str:
    engine = getInferenceEngine()
    return engine.generateResponse(
        question=question,
        history=history,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
