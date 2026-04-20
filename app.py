import os
import time
import uuid
import json
import base64
import threading
import subprocess
import statistics
from dotenv import load_dotenv
load_dotenv()

from telemetry import init_telemetry
init_telemetry()

from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

os.makedirs("temp_audio", exist_ok=True)

SPEECH_KEY = os.environ.get("AZURE_SPEECH_KEY")
SPEECH_REGION = os.environ.get("AZURE_SPEECH_REGION")
LANGUAGE_KEY = os.environ.get("AZURE_LANGUAGE_KEY")
LANGUAGE_ENDPOINT = os.environ.get("AZURE_LANGUAGE_ENDPOINT")

_speech_sdk = None
_language_client = None
_tracer = None
_meter = None
_metrics = {}

def get_speech_sdk():
    global _speech_sdk
    if _speech_sdk is None:
        import azure.cognitiveservices.speech as speechsdk
        _speech_sdk = speechsdk
    return _speech_sdk

def get_language_client():
    global _language_client
    if _language_client is None:
        from azure.ai.textanalytics import TextAnalyticsClient
        from azure.core.credentials import AzureKeyCredential
        _language_client = TextAnalyticsClient(
            endpoint=LANGUAGE_ENDPOINT,
            credential=AzureKeyCredential(LANGUAGE_KEY)
        )
    return _language_client

def get_tracer():
    global _tracer
    if _tracer is None:
        from opentelemetry import trace
        _tracer = trace.get_tracer("memo-analyzer")
    return _tracer

def get_metrics():
    global _meter, _metrics
    if _meter is None:
        from opentelemetry import metrics
        _meter = metrics.get_meter("memo-analyzer")
        _metrics = {
            "stt_confidence": _meter.create_gauge("stt_confidence"),
            "stt_duration": _meter.create_gauge("stt_duration_seconds"),
            "stt_word_count": _meter.create_gauge("stt_word_count"),
            "entity_count": _meter.create_gauge("language_entity_count"),
            "keyphrase_count": _meter.create_gauge("language_keyphrase_count"),
            "sentiment": _meter.create_gauge("language_sentiment"),
            "tts_char_count": _meter.create_gauge("tts_char_count"),
            "stage_stt": _meter.create_histogram("stage_stt_ms"),
            "stage_language": _meter.create_histogram("stage_language_ms"),
            "stage_tts": _meter.create_histogram("stage_tts_ms"),
        }
    return _metrics

session_log = []


def emit_pipeline_metrics(stt_result, lang_result, tts_result, stage_timings, audio_format):
    try:
        m = get_metrics()
        attrs = {"audio_format": audio_format, "language": stt_result["language"]}
        m["stt_confidence"].set(stt_result["confidence"], attrs)
        m["stt_duration"].set(stt_result["duration_seconds"], attrs)
        m["stt_word_count"].set(len(stt_result["transcript"].split()), attrs)
        m["entity_count"].set(len(lang_result["entities"]), attrs)
        m["keyphrase_count"].set(len(lang_result["key_phrases"]), attrs)
        sentiment_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        m["sentiment"].set(sentiment_map.get(lang_result["sentiment"]["label"], 0.0), attrs)
        m["tts_char_count"].set(tts_result["char_count"], attrs)
        m["stage_stt"].record(stage_timings["stt_ms"], attrs)
        m["stage_language"].record(stage_timings["language_ms"], attrs)
        m["stage_tts"].record(stage_timings["tts_ms"], attrs)
    except Exception as e:
        print(f"WARNING: Failed to emit metrics: {e}")


def emit_pipeline_event(stt_result, lang_result, audio_format, success=True, error_stage=None, error_msg=None):
    try:
        from opentelemetry import trace
        span = trace.get_current_span()
        if success:
            span.set_attribute("event.name", "pipeline_completed")
            span.set_attribute("stt.confidence", stt_result["confidence"])
            span.set_attribute("stt.language", stt_result["language"])
            span.set_attribute("entities.count", len(lang_result["entities"]))
            span.set_attribute("sentiment", lang_result["sentiment"]["label"])
            span.set_attribute("audio.format", audio_format)
        else:
            span.set_attribute("event.name", "pipeline_error")
            span.set_attribute("error.stage", error_stage)
            span.set_attribute("error.message", error_msg)
    except Exception as e:
        print(f"WARNING: Failed to emit event: {e}")


def log_pipeline_call(stt_result, lang_result, timings):
    session_log.append({
        "confidence": stt_result["confidence"],
        "language": stt_result["language"],
        "entity_count": len(lang_result["entities"]),
        "sentiment": lang_result["sentiment"]["label"],
        "stt_ms": timings["stt_ms"],
        "language_ms": timings["language_ms"],
        "tts_ms": timings["tts_ms"],
    })


def transcribe_audio(file_path):
    ext = file_path.rsplit(".", 1)[-1].lower()
    if ext != "wav":
        import imageio_ffmpeg
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        wav_path = file_path.rsplit(".", 1)[0] + ".wav"
        subprocess.run(
            [ffmpeg_path, "-i", file_path, "-ar", "16000", "-ac", "1", "-y", wav_path],
            capture_output=True
        )
        file_path = wav_path

    speechsdk = get_speech_sdk()
    speech_config = speechsdk.SpeechConfig(
        subscription=SPEECH_KEY, region=SPEECH_REGION
    )
    speech_config.request_word_level_timestamps()
    audio_config = speechsdk.audio.AudioConfig(filename=file_path)
    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config, audio_config=audio_config
    )

    done = threading.Event()
    result_holder = {}

    def on_recognized(evt):
        result_holder["result"] = evt.result
        done.set()

    def on_canceled(evt):
        result_holder["error"] = evt.result
        done.set()

    recognizer.recognized.connect(on_recognized)
    recognizer.canceled.connect(on_canceled)

    recognizer.recognize_once()
    done.wait(timeout=30)

    if "error" in result_holder:
        cancellation = speechsdk.CancellationDetails(result_holder["error"])
        raise Exception(f"Speech recognition canceled: {cancellation.reason} - {cancellation.error_details}")

    if "result" not in result_holder:
        raise Exception("Speech recognition timed out")

    result = result_holder["result"]

    if result.reason == speechsdk.ResultReason.NoMatch:
        raise Exception("No speech could be recognized from the audio")

    transcript = result.text
    confidence = 0.0
    words = []
    duration_seconds = result.duration / 10_000_000

    json_result = result.properties.get(
        speechsdk.PropertyId.SpeechServiceResponse_JsonResult, "{}"
    )
    parsed = json.loads(json_result)

    if "NBest" in parsed and len(parsed["NBest"]) > 0:
        best = parsed["NBest"][0]
        confidence = best.get("Confidence", 0.0)
        for w in best.get("Words", []):
            words.append({
                "word": w.get("Word", ""),
                "offset": w.get("Offset", 0) / 10_000_000,
                "duration": w.get("Duration", 0) / 10_000_000,
                "confidence": w.get("Confidence", 0.0),
            })

    language = parsed.get("PrimaryLanguage", {}).get("Language", "en-US")

    return {
        "transcript": transcript,
        "language": language,
        "duration_seconds": round(duration_seconds, 2),
        "confidence": round(confidence, 3),
        "words": words,
    }


def analyze_text(text):
    client = get_language_client()
    documents = [text]

    key_phrases_result = client.extract_key_phrases(documents)[0]
    key_phrases = list(key_phrases_result.key_phrases) if not key_phrases_result.is_error else []

    entities_result = client.recognize_entities(documents)[0]
    entities = []
    if not entities_result.is_error:
        for entity in entities_result.entities:
            entities.append({
                "text": entity.text,
                "category": entity.category,
                "subcategory": entity.subcategory,
                "confidence": round(entity.confidence_score, 3),
            })

    sentiment_result = client.analyze_sentiment(documents)[0]
    sentiment = {}
    if not sentiment_result.is_error:
        sentiment = {
            "label": sentiment_result.sentiment,
            "scores": {
                "positive": round(sentiment_result.confidence_scores.positive, 3),
                "neutral": round(sentiment_result.confidence_scores.neutral, 3),
                "negative": round(sentiment_result.confidence_scores.negative, 3),
            }
        }

    linked_result = client.recognize_linked_entities(documents)[0]
    linked_entities = []
    if not linked_result.is_error:
        for entity in linked_result.entities:
            linked_entities.append({
                "name": entity.name,
                "url": entity.url,
                "data_source": entity.data_source,
            })

    return {
        "key_phrases": key_phrases,
        "entities": entities,
        "sentiment": sentiment,
        "linked_entities": linked_entities,
    }


def build_summary(language_result):
    phrases = language_result["key_phrases"]
    sentiment = language_result["sentiment"]
    entities = language_result["entities"]

    phrase_text = ", ".join(phrases[:5]) if phrases else "no specific topics"
    phrase_count = len(phrases)

    entity_types = {}
    for e in entities:
        cat = e["category"]
        entity_types[cat] = entity_types.get(cat, 0) + 1
    entity_summary = ", ".join(f"{count} {cat}" for cat, count in entity_types.items())
    if not entity_summary:
        entity_summary = "no named entities"

    sentiment_label = sentiment.get("label", "unknown")

    summary = (
        f"Your memo mentions {phrase_count} key topics: {phrase_text}. "
        f"The overall tone is {sentiment_label}. "
        f"I detected {entity_summary}."
    )
    return summary


def synthesize_speech(text):
    speechsdk = get_speech_sdk()
    speech_config = speechsdk.SpeechConfig(
        subscription=SPEECH_KEY, region=SPEECH_REGION
    )
    speech_config.speech_synthesis_voice_name = "en-US-JennyNeural"
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Audio16Khz32KBitRateMonoMp3
    )

    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config, audio_config=None
    )

    result = synthesizer.speak_text_async(text).get()

    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        audio_data = result.audio_data
        audio_base64 = base64.b64encode(audio_data).decode("utf-8")
        return {
            "audio_base64": audio_base64,
            "char_count": len(text),
            "summary_text": text,
        }
    elif result.reason == speechsdk.ResultReason.Canceled:
        cancellation = result.cancellation_details
        raise Exception(f"TTS canceled: {cancellation.reason} - {cancellation.error_details}")
    else:
        raise Exception("TTS failed with unknown error")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    filename = audio_file.filename or "audio.wav"
    ext = filename.rsplit(".", 1)[-1].lower()

    if ext not in ("wav", "webm", "mp3", "ogg"):
        return jsonify({
            "error": f"Unsupported audio format: .{ext}. Supported: wav, webm, mp3, ogg"
        }), 415

    temp_path = os.path.join("temp_audio", f"{uuid.uuid4()}.{ext}")
    audio_file.save(temp_path)

    try:
        result = transcribe_audio(temp_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text field provided"}), 400

    try:
        result = analyze_text(data["text"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/process", methods=["POST"])
def process():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    filename = audio_file.filename or "audio.wav"
    ext = filename.rsplit(".", 1)[-1].lower()

    if ext not in ("wav", "webm", "mp3", "ogg"):
        return jsonify({
            "error": f"Unsupported audio format: .{ext}. Supported: wav, webm, mp3, ogg"
        }), 415

    temp_path = os.path.join("temp_audio", f"{uuid.uuid4()}.{ext}")
    audio_file.save(temp_path)

    try:
        tracer = get_tracer()
        with tracer.start_as_current_span("pipeline.process") as root_span:
            root_span.set_attribute("audio.format", ext)

            with tracer.start_as_current_span("stage.speech_to_text") as stt_span:
                t0 = time.perf_counter()
                stt_result = transcribe_audio(temp_path)
                stt_ms = (time.perf_counter() - t0) * 1000
                stt_span.set_attribute("stt.confidence", stt_result["confidence"])
                stt_span.set_attribute("stt.word_count", len(stt_result["transcript"].split()))
                stt_span.set_attribute("duration_ms", stt_ms)

            with tracer.start_as_current_span("stage.language_analysis") as lang_span:
                t0 = time.perf_counter()
                lang_result = analyze_text(stt_result["transcript"])
                lang_ms = (time.perf_counter() - t0) * 1000
                lang_span.set_attribute("entity_count", len(lang_result["entities"]))
                lang_span.set_attribute("sentiment", lang_result["sentiment"]["label"])
                lang_span.set_attribute("duration_ms", lang_ms)

            with tracer.start_as_current_span("stage.text_to_speech") as tts_span:
                t0 = time.perf_counter()
                summary = build_summary(lang_result)
                tts_result = synthesize_speech(summary)
                tts_ms = (time.perf_counter() - t0) * 1000
                tts_span.set_attribute("char_count", len(summary))
                tts_span.set_attribute("duration_ms", tts_ms)

            timings = {"stt_ms": stt_ms, "language_ms": lang_ms, "tts_ms": tts_ms}
            emit_pipeline_metrics(stt_result, lang_result, tts_result, timings, ext)
            emit_pipeline_event(stt_result, lang_result, ext)
            log_pipeline_call(stt_result, lang_result, timings)

            return jsonify({
                **stt_result,
                **lang_result,
                **tts_result,
            })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/telemetry-summary", methods=["GET"])
def telemetry_summary():
    if not session_log:
        return jsonify({"message": "No calls yet"})

    confidences = [e["confidence"] for e in session_log]
    return jsonify({
        "total_calls": len(session_log),
        "avg_confidence": round(statistics.mean(confidences), 3),
        "min_confidence": round(min(confidences), 3),
        "p95_stt_ms": round(sorted(
            [e["stt_ms"] for e in session_log]
        )[int(len(session_log) * 0.95) - 1], 1) if len(session_log) > 1 else round(session_log[0]["stt_ms"], 1),
        "sentiment_breakdown": {
            s: sum(1 for e in session_log if e["sentiment"] == s)
            for s in ["positive", "neutral", "negative"]
        },
        "calls": session_log[-10:]
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)