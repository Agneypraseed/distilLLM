import base64
from http.client import IncompleteRead
from io import BytesIO
import json
import os
from pathlib import Path
import ssl
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gemini_online as gemini  # noqa: E402


class MockResponse:
    def __init__(self, body, status=200, headers=None):
        self.raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.status = status
        self.headers = {"Content-Type": "application/json", **(headers or {})}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, size):
        return self.raw[:size]


def completion(*parts, reason="STOP"):
    return {"candidates": [{"finishReason": reason, "content": {"parts": list(parts)}}]}


def explanation_input(language="en"):
    findings = [{"title": title, "items": []} for title in gemini.SECTION_TITLES]
    findings[2]["items"] = ["Blood pressure: 108/68 mmHg"]
    findings[6]["items"] = ["ECG pending"]
    return {"language": language, "report": "Blood pressure was 108/68 mmHg. ECG is pending.",
            "findings": findings, "consent": True}


def audio_part(data, mime="audio/wav"):
    return {"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}}


class ConfigTests(unittest.TestCase):
    def test_effective_model_names_resolve_only_allowed_ids_without_credentials(self):
        defaults = {"explanation": "gemini-3.8-flash", "speech": "gemini-3.8-flash-tts"}
        with patch.dict(os.environ, {}, clear=True), patch.object(gemini, "setting") as keys, patch.object(gemini, "HTTPSConnection") as wire:
            self.assertEqual(gemini.model_names(), defaults)
            with patch.dict(os.environ, {
                "GEMINI_TEXT_MODEL": " models/gemini-3.5-flash ",
                "GEMINI_TTS_MODEL": "gemini-3.8-flash-lite-tts",
            }):
                self.assertEqual(gemini.model_names(), {"explanation": "gemini-3.6-flash", "speech": "gemini-3.8-flash-lite-tts"})
            with patch.dict(os.environ, {
                "GEMINI_TEXT_MODEL": "gemini-not-an-allowlisted-fixture-credential",
                "GEMINI_TTS_MODEL": "gemini-3.8-flash",
            }):
                self.assertEqual(gemini.model_names(), defaults)
        keys.assert_not_called()
        wire.assert_not_called()

    def test_read_only_one_approved_setting_and_pick_up_edits(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            config = Path(temp) / ".env"
            with patch.object(gemini, "ENV_FILE", config):
                self.assertFalse(gemini.configured())
                config.write_text(
                    'OTHER_KEY="fixture-never-returned"\nexport GEMINI_API_KEY = "AQ.fixture-one"  # note\n',
                    encoding="utf-8-sig",
                )
                self.assertTrue(gemini.configured())
                self.assertEqual(gemini.setting("GEMINI_API_KEY"), "AQ.fixture-one")
                with self.assertRaises(ValueError):
                    gemini.setting("OTHER_KEY")
                config.write_text("GEMINI_API_KEY=AQ.fixture-edited\n", encoding="utf-8")
                self.assertEqual(gemini.setting("GEMINI_API_KEY"), "AQ.fixture-edited")
                with patch.dict(os.environ, {"GEMINI_API_KEY": "  fixture-from-process  "}):
                    self.assertEqual(gemini.setting("GEMINI_API_KEY"), "fixture-from-process")
                with patch.dict(os.environ, {"GEMINI_API_KEY": "bad\r\nheader"}):
                    self.assertFalse(gemini.configured())


class TransportTests(unittest.TestCase):
    def setUp(self):
        connection = patch.object(gemini, "HTTPSConnection")
        keys = patch.object(gemini, "setting", return_value="AQ.fixture-server-key")
        self.connection = connection.start()
        self.keys = keys.start()
        self.addCleanup(connection.stop)
        self.addCleanup(keys.stop)
        self.socket = self.connection.return_value

    def reply(self, data, status=200, headers=None):
        self.socket.getresponse.return_value = MockResponse(data, status, headers)

    def test_secure_post_keeps_grounding_metadata_and_key_out_of_url(self):
        payload = {"contents": [{"parts": [{"text": "Near this fictional location"}]}], "tools": [{"googleMaps": {}}]}
        expected = {"candidates": [{"groundingMetadata": {"groundingChunks": [{"maps": {"title": "Fixture"}}]}}]}
        self.reply(expected)
        self.assertEqual(gemini.generate("models/gemini-3.1-flash-lite", payload), expected)
        self.keys.assert_called_once_with("GEMINI_API_KEY")
        args, options = self.connection.call_args
        self.assertEqual(args, ("generativelanguage.googleapis.com", 443))
        self.assertTrue(options["context"].check_hostname)
        self.assertEqual(options["context"].verify_mode, ssl.CERT_REQUIRED)
        args, options = self.socket.request.call_args
        self.assertEqual(args, ("POST", "/v1beta/models/gemini-3.1-flash-lite:generateContent"))
        self.assertEqual(json.loads(options["body"]), payload)
        self.assertEqual(options["headers"]["x-goog-api-key"], "AQ.fixture-server-key")
        self.socket.close.assert_called_once()

    def test_redirect_is_not_followed_and_sensitive_errors_are_not_reflected(self):
        for status, expected, error_body in (
            (302, 502, {}),
            (401, 401, {}),
            (403, 403, {}),
            (404, 503, {}),
            (429, 429, {}),
            (503, 503, {}),
            (400, 401, {"details": [{"reason": "API_KEY_INVALID"}]}),
            (400, 502, {"details": [{"reason": "FAILED_PRECONDITION"}]}),
        ):
            with self.subTest(status=status, error_body=error_body):
                self.connection.reset_mock()
                self.reply({"error": {"message": "fixture secret", **error_body}}, status,
                           {"Location": "https://other.invalid/should-not-request"})
                with self.assertRaises(gemini.OnlineError) as caught:
                    gemini.generate(gemini.TEXT_MODEL, {})
                self.assertEqual(caught.exception.status, expected)
                self.assertEqual(str(caught.exception), caught.exception.message)
                self.assertNotIn("fixture secret", str(caught.exception))
                self.connection.assert_called_once()
                self.socket.request.assert_called_once()

    def test_unconfigured_key_or_untrusted_model_stops_before_network(self):
        self.keys.return_value = None
        for model in (gemini.TEXT_MODEL, "gemini-3.1-flash-lite?key=bad", "https://other.invalid/gemini-x"):
            with self.subTest(model=model), self.assertRaises(gemini.OnlineError) as caught:
                gemini.generate(model, {})
                self.assertEqual(caught.exception.status, 503)
        self.connection.assert_not_called()

    def test_response_limits_malformed_json_and_timeout(self):
        fixtures = (
            (b'{"unfinished":', {}, 100),
            (b'{"duplicate": 1, "duplicate": 2}', {}, 100),
            (b'{"data": 1}', {"Content-Length": "50"}, 100),
            (b'{"data": 1}', {"Content-Type": "text/html"}, 100),
            (b'{"data": 1}', {}, 4),
        )
        for body, headers, max_bytes in fixtures:
            with self.subTest(headers=headers, max_bytes=max_bytes):
                self.reply(body, headers=headers)
                with self.assertRaises(gemini.OnlineError) as caught:
                    gemini.generate(gemini.TEXT_MODEL, {}, max_bytes=max_bytes)
                self.assertEqual(caught.exception.status, 502)
        self.socket.getresponse.side_effect = IncompleteRead(b"private response fragment")
        with self.assertRaises(gemini.OnlineError) as caught:
            gemini.generate(gemini.TEXT_MODEL, {})
        self.assertEqual(caught.exception.status, 502)
        self.assertNotIn("fragment", str(caught.exception))
        self.socket.request.side_effect = TimeoutError("private socket detail")
        with self.assertRaises(gemini.OnlineError) as caught:
            gemini.generate(gemini.TEXT_MODEL, {})
        self.assertEqual(caught.exception.status, 504)
        self.assertNotIn("socket detail", str(caught.exception))


class ExplanationTests(unittest.TestCase):
    def test_explanation_uses_only_supplied_outputs_and_requested_language(self):
        original = explanation_input("hi")
        answer = "रक्तचाप 108/68 mmHg दर्ज किया गया। ईसीजी का परिणाम अभी नहीं आया है।"
        with patch.dict(os.environ, {}, clear=True), patch.object(gemini, "generate") as send:
            encoded = json.dumps({"text": answer}, ensure_ascii=False)
            send.return_value = completion({"text": "fixture reasoning", "thought": True},
                                           {"text": encoded[:10]}, {"text": encoded[10:]})
            self.assertEqual(gemini.explain(original), {"text": answer, "model": gemini.TEXT_MODEL})
            model, payload = send.call_args.args
            self.assertEqual(model, gemini.TEXT_MODEL)
            text = payload["systemInstruction"]["parts"][0]["text"]
            self.assertIn("Hindi", text)
            self.assertIn("medication status", text)
            self.assertIn("judgments about urgency", text)
            self.assertEqual(json.loads(payload["contents"][0]["parts"][0]["text"]),
                             {"report": original["report"], "findings": original["findings"]})
            self.assertNotIn("tools", payload)

    def test_app_review_notes_are_forwarded_with_separate_attribution(self):
        original = explanation_input()
        original["report"] += "\n\nApp review notes\nParagraph 1 — The link between the two records needs checking."
        answer = "The ECG result is still pending.\n\nThe app flagged uncertainty about how the two records are related."
        response = completion({"text": json.dumps({"text": answer})})
        with patch.dict(os.environ, {}, clear=True), patch.object(gemini, "generate", return_value=response) as send:
            self.assertEqual(gemini.explain(original), {"text": answer, "model": gemini.TEXT_MODEL})
        _, payload = send.call_args.args
        self.assertEqual(json.loads(payload["contents"][0]["parts"][0]["text"])["report"], original["report"])
        instructions = payload["systemInstruction"]["parts"][0]["text"]
        self.assertIn("uncertainty under 'App review notes' in a separate paragraph", instructions)
        self.assertIn("explicitly attribute it to the app", instructions)
        self.assertIn("distinct from the original clinical account", instructions)

    def test_unspecified_referral_reason_stays_in_the_record_without_review_suffix(self):
        original = explanation_input("fr")
        original["report"] = "The note records a hospital referral. The reason is unspecified."
        answer = "Le dossier mentionne une orientation vers l’hôpital. Le motif n’est pas précisé dans le dossier."
        result = completion({"text": json.dumps({"text": answer})})
        for ending in ("", "\n\nApp review notes\n", "\n\nApp review notes were discussed."):
            with self.subTest(ending=ending), patch.dict(os.environ, {}, clear=True), patch.object(gemini, "generate", return_value=result) as send:
                self.assertEqual(gemini.explain({**original, "report": original["report"] + ending}),
                                 {"text": answer, "model": gemini.TEXT_MODEL})
                _, payload = send.call_args.args
                instructions = payload["systemInstruction"]["parts"][0]["text"]
                self.assertIn("omission in the clinical record alongside the relevant event", instructions)
                self.assertIn("Leave out software commentary and separate warnings", instructions)
                self.assertNotIn("App review notes", instructions)

    def test_app_review_paragraph_number_is_not_a_clinical_value(self):
        original = explanation_input()
        original["report"] += "\n\nApp review notes\nParagraph 2 — The link between the records is unclear."
        result = completion({"text": '{"text":"There are 2 pending ECG results."}'})
        with patch.object(gemini, "generate", return_value=result), self.assertRaises(gemini.OnlineError) as caught:
            gemini.explain(original)
        self.assertEqual(caught.exception.status, 502)

    def test_explanation_uses_the_selected_flash_model_and_preserves_measurement_attribution(self):
        original = explanation_input("fr")
        original["report"] = "A nurse recorded blood pressure at 108/68 mmHg."
        answer = "Une personne du personnel infirmier a consigné une tension artérielle de 108/68 mmHg."
        result = completion({"text": json.dumps({"text": answer})})
        with patch.dict(os.environ, {"GEMINI_TEXT_MODEL": "gemini-3.8-flash"}, clear=True), patch.object(gemini, "generate") as send:
            for version, model in (("gemini-3.6-flash", "gemini-3.6-flash"),
                                   ("gemini-untrusted-provider-value", "gemini-3.8-flash")):
                with self.subTest(version=version):
                    send.return_value = {**result, "modelVersion": version}
                    self.assertEqual(gemini.explain(original), {"text": answer, "model": model})
                    selected, payload = send.call_args.args
                    self.assertEqual(selected, gemini.model_names()["explanation"])
                    self.assertEqual(selected, "gemini-3.8-flash")
                    self.assertEqual(payload["generationConfig"]["thinkingConfig"], {"thinkingLevel": "LOW"})
                    instructions = payload["systemInstruction"]["parts"][0]["text"]
                    self.assertIn("When a nurse took a measurement, name the nursing role", instructions)
                    self.assertIn("Keep measuring, recording, and reporting distinct", instructions)
                    self.assertIn("only if the source explicitly says who took the measurement", instructions)
                    self.assertIn("gender-neutral wording", instructions)
                    self.assertEqual(json.loads(payload["contents"][0]["parts"][0]["text"])["report"], original["report"])

    def test_consent_shape_sections_and_lengths_are_validated_before_transport(self):
        valid = explanation_input()
        invalid = (
            ({**valid, "consent": False}, 403),
            ({**valid, "consent": 1}, 403),
            ({**valid, "language": "unsupported"}, 400),
            ({**valid, "note": "should never be sent"}, 400),
            ({**valid, "findings": list(reversed(valid["findings"]))}, 400),
            ({**valid, "report": "a" * (gemini.MAX_REPORT_CHARS + 1)}, 413),
        )
        with patch.object(gemini, "generate") as send, patch.object(gemini, "setting") as keys:
            for body, status in invalid:
                with self.subTest(status=status, fields=tuple(body)):
                    with self.assertRaises(gemini.OnlineError) as caught:
                        gemini.explain(body)
                    self.assertEqual(caught.exception.status, status)
            send.assert_not_called()
            keys.assert_not_called()

    def test_blocked_truncated_malformed_and_unsupported_numbers(self):
        invalid = (
            ({"promptFeedback": {"blockReason": "SAFETY"}}, 422),
            ({"promptFeedback": [], **completion({"text": '{"text":"malformed feedback"}'})}, 502),
            (completion(reason="SAFETY"), 422),
            (completion({"text": '{"text":"partial"}'}, reason="MAX_TOKENS"), 502),
            (completion({"text": '{"text":"nested"}'}, reason="OTHER"), 502),
            (completion({"text": '{"text":"<b>unexpected HTML</b>"}'}), 502),
            (completion({"text": '{"text":"Blood pressure was 118/68 mmHg."}'}), 502),
            (completion({"text": '{"text": "first", "text": "another"}'}), 502),
            (completion({"text": '{"not_text":"wrong schema"}'}), 502),
            (completion({"text": '{"text":null}'}), 502),
        )
        with patch.object(gemini, "generate") as send:
            for value, status in invalid:
                with self.subTest(value=value):
                    send.return_value = value
                    with self.assertRaises(gemini.OnlineError) as caught:
                        gemini.explain(explanation_input())
                    self.assertEqual(caught.exception.status, status)


class SpeechTests(unittest.TestCase):
    pcm = b"\x02\x1a\x00\xee" * 160

    def wav_fixture(self, rate=24_000):
        output = BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(self.pcm)
        return output.getvalue()

    def test_native_wav_and_exact_speech_text_for_every_language(self):
        text = "  Vérifiez la fiche.\nकृपया पढ़ें।  "
        wav = self.wav_fixture()
        with patch.dict(os.environ, {}, clear=True), patch.object(gemini, "generate", return_value=completion(audio_part(wav))) as send:
            for language, locale in (("en", "en-US"), ("de", "de-DE"), ("fr", "fr-FR"),
                                     ("es", "es-ES"), ("it", "it-IT"), ("hi", "hi-IN")):
                with self.subTest(language=language):
                    result = gemini.speech({"language": language, "text": text, "consent": True})
                    self.assertEqual(result, wav)
                    model, payload = send.call_args.args
                    self.assertEqual(model, gemini.TTS_MODEL)
                    self.assertEqual(payload["contents"][0]["parts"], [{"text": text}])
                    config = payload["generationConfig"]
                    self.assertEqual(config["speechConfig"]["languageCode"], locale)
                    self.assertEqual(config["responseModalities"], ["AUDIO"])
                    self.assertEqual(send.call_args.kwargs["max_bytes"], gemini.AUDIO_RESPONSE_BYTES)

    def test_raw_pcm_is_framed_without_modifying_samples(self):
        raw = completion(audio_part(self.pcm, "audio/L16;codec=pcm;rate=24000"))
        with patch.object(gemini, "generate", return_value=raw):
            result = gemini.speech({"language": "en", "text": "Fictional explanation.", "consent": True})
        with wave.open(BytesIO(result), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 24_000))
            self.assertEqual(wav.readframes(wav.getnframes()), self.pcm)

    def test_read_aloud_requests_the_effective_speech_override(self):
        override = {"GEMINI_TTS_MODEL": "models/gemini-3.8-flash-lite-tts"}
        result = completion(audio_part(self.wav_fixture()))
        with patch.dict(os.environ, override, clear=True), patch.object(gemini, "generate", return_value=result) as send:
            self.assertEqual(gemini.speech({"language": "en", "text": "Fictional explanation.", "consent": True}), self.wav_fixture())
            model, _ = send.call_args.args
            self.assertEqual(model, gemini.model_names()["speech"])
            self.assertEqual(model, "gemini-3.8-flash-lite-tts")

    def test_read_aloud_can_return_a_validated_per_call_provider_model(self):
        body = {"language": "en", "text": "Fictional explanation.", "consent": True}
        wav = self.wav_fixture()
        response = completion(audio_part(wav))
        with patch.dict(os.environ, {"GEMINI_TTS_MODEL": "gemini-3.8-flash-lite-tts"}, clear=True), patch.object(gemini, "generate") as send:
            for version, expected in (
                ("models/gemini-3.8-flash-tts", "gemini-3.8-flash-tts"),
                ("gemini-3.8-flash", "gemini-3.8-flash-lite-tts"),
                (None, "gemini-3.8-flash-lite-tts"),
            ):
                with self.subTest(version=version):
                    send.return_value = {**response, "modelVersion": version}
                    self.assertEqual(gemini.speech(body, include_model=True), (wav, expected))
                    self.assertEqual(send.call_args.args[0], "gemini-3.8-flash-lite-tts")

    def test_corrupt_missing_oversized_and_unsafe_audio_inputs_fail(self):
        body = {"language": "en", "text": "Fictional explanation.", "consent": True}
        partial_sample = bytearray(self.wav_fixture())
        partial_sample[40:44] = (len(self.pcm) - 1).to_bytes(4, "little")
        with patch.object(gemini, "generate") as send:
            for invalid, status in (({**body, "consent": False}, 403),
                                    ({**body, "text": "<sigh> Fictional explanation."}, 400),
                                    ({**body, "text": "a" * (gemini.MAX_EXPLANATION_CHARS + 1)}, 413)):
                with self.assertRaises(gemini.OnlineError) as caught:
                    gemini.speech(invalid)
                self.assertEqual(caught.exception.status, status)
            send.assert_not_called()
            responses = (
                completion({"inlineData": {"data": "invalid$", "mimeType": "audio/wav"}}),
                completion(audio_part(self.wav_fixture()[:-2])),
                completion(audio_part(partial_sample)),
                completion(audio_part(self.wav_fixture(11_025))),
                completion(audio_part(self.pcm, "audio/ogg")),
                completion(audio_part(b"\x01", "audio/l16")),
                completion(audio_part(self.pcm, "audio/L16;rate=16000")),
                completion(audio_part(self.wav_fixture()), reason="MAX_TOKENS"),
                completion({"text": "no audio"}),
            )
            for reply in responses:
                send.return_value = reply
                with self.assertRaises(gemini.OnlineError) as caught:
                    gemini.speech(body)
                self.assertEqual(caught.exception.status, 502)
            send.return_value = completion(audio_part(self.pcm, "audio/l16"))
            with patch.object(gemini, "MAX_AUDIO_BASE64_BYTES", 4), self.assertRaises(gemini.OnlineError) as caught:
                gemini.speech(body)
            self.assertEqual(caught.exception.status, 502)


if __name__ == "__main__":
    unittest.main()
