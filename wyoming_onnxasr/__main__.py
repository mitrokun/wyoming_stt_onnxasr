#!/usr/bin/env python3
import argparse
import asyncio
import logging
from functools import partial
from importlib.metadata import PackageNotFoundError, version as pkg_version

import onnx_asr
from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from . import __version__
from .handler import OnnxAsrEventHandler

_LOGGER = logging.getLogger(__name__)

MODELS_RU = [
    "t-tech/t-one",
    "gigaam-v2-ctc",
    "gigaam-v2-rnnt",
    "gigaam-v3-ctc",
    "gigaam-v3-rnnt",
    "gigaam-v3-e2e-ctc",
    "gigaam-v3-e2e-rnnt",
    "nemo-fastconformer-ru-ctc",
    "nemo-fastconformer-ru-rnnt",
    "alphacep/vosk-model-ru",
    "alphacep/vosk-model-small-ru",
]

MODELS_RU_EN = [
    "gigaam-v4-ctc",
    "gigaam-v4-e2e-ctc",
    "gigaam-v4-rnnt",
    "gigaam-v4-e2e-rnnt",
]

MODELS_EN = [
    "nemo-parakeet-ctc-0.6b",
    "nemo-parakeet-rnnt-0.6b",
    "nemo-parakeet-tdt-0.6b-v2",
]

MODELS_WHISPER = [
    "whisper-base",
    "onnx-community/whisper-tiny",
    "onnx-community/whisper-base",
    "onnx-community/whisper-small",
    "onnx-community/whisper-large-v3-turbo",
]

MODELS_GIGAAM_MULTILINGUAL = [
    "istupakov/gigaam-multilingual-large-ctc-onnx",
    "istupakov/gigaam-multilingual-ctc-onnx",
]

MODELS_GIGAAM_MULTILINGUAL_V2 = [
    "gigaam-multilingual-v2-rnnt",
    "gigaam-multilingual-v2-e2e-rnnt",
]

WHISPER_LANGUAGES = [
    "bg", "ca", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "he",
    "hi", "hr", "hu", "id", "is", "it", "ja", "ko", "lt", "lv", "my", "nl",
    "no", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "sw", "ta", "th", "tr",
    "uk", "ur", "vi", "zh",
]

GIGAAM_MULTILINGUAL_V2_LANGUAGES = [
    "ru", "en", "fr", "es", "ka", "hy", "ro", "de", "it", "nl", "pl", "pt",
]

# Языки для Canary и Parakeet v3
MULTILINGUAL_LANGUAGES = [
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu",
    "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
]

MODELS_SPECIAL = {
    "nemo-parakeet-tdt-0.6b-v3": MULTILINGUAL_LANGUAGES,
    "nemo-canary-1b-v2": MULTILINGUAL_LANGUAGES,
}

DEFAULT_LANGUAGES = ["ru", "en"]
MODEL_LANGUAGES: dict[str, list[str]] = {}

for model_name in MODELS_RU:
    MODEL_LANGUAGES[model_name] = ["ru"]

for model_name in MODELS_RU_EN:
    MODEL_LANGUAGES[model_name] = ["ru", "en"]

for model_name in MODELS_EN:
    MODEL_LANGUAGES[model_name] = ["en"]

for model_name in MODELS_WHISPER:
    MODEL_LANGUAGES[model_name] = WHISPER_LANGUAGES

for model_name in MODELS_GIGAAM_MULTILINGUAL:
    MODEL_LANGUAGES[model_name] = DEFAULT_LANGUAGES

for model_name in MODELS_GIGAAM_MULTILINGUAL_V2:
    MODEL_LANGUAGES[model_name] = GIGAAM_MULTILINGUAL_V2_LANGUAGES

MODEL_LANGUAGES.update(MODELS_SPECIAL)

SUPPORTED_MODELS = sorted(MODEL_LANGUAGES.keys())


def _get_model_url(model_name: str) -> str:
    """Return a best-effort HuggingFace URL for model attribution."""
    if "/" in model_name:
        return f"https://huggingface.co/{model_name}"
    if model_name.startswith("gigaam-multilingual-v2-"):
        return "https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx"
    if model_name.startswith("gigaam-v4-"):
        return "https://huggingface.co/istupakov/gigaam-v4-onnx"
    if model_name.startswith("gigaam-v3-"):
        return "https://huggingface.co/istupakov/gigaam-v3-onnx"
    if model_name.startswith("gigaam-v2-"):
        return "https://huggingface.co/istupakov/gigaam-v2-onnx"
    return "https://github.com/istupakov/onnx-asr"


async def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Name of the model to load (e.g., gigaam-v4-rnnt or HuggingFace repo ID). "
            f"Predefined models: {', '.join(SUPPORTED_MODELS)}"
        ),
    )
    parser.add_argument(
        "--quantization",
        choices=["int8", "fp16", "fp32"],
        default=None,
        help="Model quantization to use (if available). Default is fp32.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help=(
            "Force language or hyphen-separated group ONLY for gigaam-multilingual-v2 models "
            "(e.g., 'auto', 'ru', 'ru-en'). If omitted, uses the language from the client request "
            "(or 'auto' if the client does not specify one)."
        ),
    )
    parser.add_argument("--uri", required=True, help="unix:// or tcp://")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to use for inference ('cpu' or 'cuda'). Requires correct onnxruntime installation.",
    )
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages")
    parser.add_argument(
        "--log-format", default=logging.BASIC_FORMAT, help="Format for log messages"
    )
    parser.add_argument(
        "--version",
        action="version",
        version=__version__,
        help="Print version and exit",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format=args.log_format,
    )
    _LOGGER.debug(args)

    is_gigaam_v2_multi = args.model in MODELS_GIGAAM_MULTILINGUAL_V2

    if args.language is not None:
        if not is_gigaam_v2_multi:
            parser.error(
                f"--language is only supported for: {', '.join(MODELS_GIGAAM_MULTILINGUAL_V2)}"
            )
        if args.language != "auto":
            valid_codes = set(GIGAAM_MULTILINGUAL_V2_LANGUAGES)
            requested_codes = args.language.split("-")
            invalid_codes = [c for c in requested_codes if c not in valid_codes]
            if invalid_codes or not all(requested_codes):
                parser.error(
                    f"Invalid --language '{args.language}' for {args.model}. "
                    f"Use 'auto' or codes from: {', '.join(sorted(valid_codes))} (e.g., 'ru-en')."
                )

    try:
        onnx_asr_version = pkg_version("onnx-asr")
    except PackageNotFoundError:
        onnx_asr_version = "unknown"

    if args.model not in MODEL_LANGUAGES:
        _LOGGER.warning(
            "Model '%s' is not in predefined list, exposing default languages: %s",
            args.model,
            DEFAULT_LANGUAGES,
        )

    supported_languages = MODEL_LANGUAGES.get(args.model, DEFAULT_LANGUAGES)
    if is_gigaam_v2_multi and args.language is not None and args.language != "auto":
        # If languages ​​are specified, then pass this combination to the HA
        supported_languages = list(dict.fromkeys(args.language.split("-")))

    wyoming_info = Info(
        asr=[
            AsrProgram(
                name="onnx-asr",
                description="Speech-to-text with ONNX Runtime",
                attribution=Attribution(
                    name="istupakov",
                    url="https://github.com/istupakov/onnx-asr",
                ),
                installed=True,
                version=onnx_asr_version,
                models=[
                    AsrModel(
                        name=args.model,
                        description=f"ONNX model: {args.model}",
                        attribution=Attribution(
                            name="HuggingFace / onnx-asr",
                            url=_get_model_url(args.model),
                        ),
                        installed=True,
                        languages=supported_languages,
                        version=args.quantization or "fp32",
                    )
                ],
            )
        ],
    )

    quantization = None if args.quantization == "fp32" else args.quantization
    _LOGGER.info(
        "Loading model '%s' (quantization: %s, device: %s, language: %s)",
        args.model,
        args.quantization or "fp32",
        args.device,
        args.language or "client/model-default",
    )

    providers = []
    if args.device == "cuda":
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")

    model = onnx_asr.load_model(
        args.model,
        quantization=quantization,
        providers=providers,
    )
    _LOGGER.info("Model '%s' loaded successfully.", args.model)

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Ready")
    model_lock = asyncio.Lock()
    await server.run(
        partial(
            OnnxAsrEventHandler,
            wyoming_info,
            args,
            model,
            model_lock,
        )
    )


def run() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        _LOGGER.info("Interrupted by user, exiting...")