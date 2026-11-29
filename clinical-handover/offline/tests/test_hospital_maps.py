import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hospital_maps as maps


def place(name, uri, place_id):
    return {"maps": {"title": name, "uri": uri, "placeId": "places/" + place_id}}


CENTRAL = place("Central Hospital", "https://maps.google.com/?cid=1234567890", "ChIJCentral")
LAKESIDE = place("Hôpital du Lac", "https://www.google.com/maps/place/H%C3%B4pital+du+Lac", "ChIJLakeside")


def response(text, chunks, supports=None):
    # generateContent structure from Google's Firebase AI Logic Maps grounding docs.
    # The venue names and identifiers in these examples are synthetic.
    metadata = {"groundingChunks": chunks}
    if supports is not None:
        metadata["groundingSupports"] = supports
    return {"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{"text": text}]},
                            "groundingMetadata": metadata}]}


class HospitalMapsTests(unittest.TestCase):
    def test_grounded_text_all_original_links_and_provider_order(self):
        formatted = "  1. **Central\u00a0Hospital**\n\n2) Ho\u0302pital du Lac\n"
        reply = response(formatted, [LAKESIDE, CENTRAL], [
            {"segment": {"text": "Central\u00a0Hospital"}, "groundingChunkIndices": [1]},
            {"segment": {"text": "Ho\u0302pital du Lac"}, "groundingChunkIndices": [0]},
        ])
        with patch.object(maps.gemini_online, "generate", return_value=reply) as generate:
            result = maps.hospitals({"consent": True, "area": "São Paulo, SP"})
        self.assertEqual(result, {"text": formatted, "model": maps.MAPS_MODEL, "places": [
            {"name": venues["maps"]["title"], "url": venues["maps"]["uri"]} for venues in [LAKESIDE, CENTRAL]
        ]})
        model, payload = generate.call_args.args
        self.assertEqual(model, "gemini-3.5-flash-lite")
        self.assertEqual(payload["tools"], [{"googleMaps": {}}])
        self.assertIn("São Paulo, SP", payload["contents"][0]["parts"][0]["text"])
        self.assertNotIn("toolConfig", payload)

    def test_coordinates_use_config_with_no_patient_or_coordinate_text(self):
        with patch.object(maps.gemini_online, "generate", return_value={}) as generate:
            result = maps.hospitals({"consent": True, "kind": "clinic", "latitude": -1.234567, "longitude": 180})
        self.assertEqual(result, {"text": "", "places": [], "model": maps.MAPS_MODEL})
        payload = generate.call_args.args[1]
        self.assertEqual(payload["toolConfig"], {"retrievalConfig": {"latLng": {"latitude": -1.2346, "longitude": 180.0}}})
        self.assertEqual(payload["contents"], [{"role": "user", "parts": [{"text": "Find medical clinics near me."}]}])

    def test_titles_with_provider_attribution_leave_text_and_sources_unchanged(self):
        text = "City Clinic\nRiver Clinic\nCentral Clinic"
        chunks = [place(name + " - Google Maps", f"https://maps.google.com/?cid={i+1}", f"ChIJ{i}")
                  for i, name in enumerate(text.splitlines())]
        reply = response(text, chunks, [{"groundingChunkIndices": [i]} for i in range(3)])
        result = maps._directory(reply)
        self.assertEqual(result["text"], text)
        self.assertEqual(result["places"], [{"name": s["maps"]["title"], "url": s["maps"]["uri"]} for s in chunks])

    def test_decorated_maps_title_requires_the_complete_name_to_cite_that_place(self):
        name = "Clinique du Parc de Test - Groupe A"
        text = f"Central Hospital\n• **{name}**\nHôpital du Lac"
        decorated = place("🏥️ " + name + " - Google Maps", "https://maps.google.com/?cid=6789", "ChIJPark")
        sources = [CENTRAL, decorated, LAKESIDE]
        supports = [{"segment": {"text": n}, "groundingChunkIndices": [i]}
                    for i, n in enumerate(("Central Hospital", name, "Hôpital du Lac"))]
        reply = response(text, sources, supports)
        result = maps._directory(reply, names_only=True)
        self.assertEqual(result["text"], text)
        self.assertEqual(result["places"][1], {"name": decorated["maps"]["title"], "url": decorated["maps"]["uri"]})
        for fragment in ["Central Hospital", "Clinique du Parc de Test"]:
            supports[1]["segment"] = {"text": fragment}
            self.assertEqual(maps._directory(reply, names_only=True)["places"], [])
        supports[1]["segment"] = {"text": name}
        decorated["maps"]["title"] = "🚑 " + name + " - Google Maps"
        self.assertEqual(maps._directory(reply, names_only=True)["places"], [])
        exact = response(decorated["maps"]["title"], [decorated])
        self.assertEqual(maps._directory(exact)["text"], decorated["maps"]["title"])

    def test_address_must_be_supported_by_its_own_place(self):
        first = "Central Hospital — 12 Market Street, River City"
        second = "• **Hôpital du Lac** — 8 rue de l’Église, Montréal"
        text = first + "\n" + second
        sources = [CENTRAL, LAKESIDE]
        supported = [{"segment": {"text": line}, "groundingChunkIndices": [index]}
                     for index, line in enumerate((first, second))]
        self.assertEqual(maps._directory(response(text, sources, supported))["text"], text)
        swapped = [dict(s, groundingChunkIndices=[1-i]) for i, s in enumerate(supported)]
        for bad in [[], swapped,
                    [supported[0], {"segment": {"text": "8 rue de l’Église"}, "groundingChunkIndices": [1]}],
                    [{"segment": {"text": text}, "groundingChunkIndices": [0, 1]}]]:
            with self.subTest(supports=bad):
                self.assertEqual(maps._directory(response(text, sources, bad)), {"text": "", "places": []})

    def test_address_uses_utf8_byte_offsets_inside_its_actual_part(self):
        first = "Central Hospital\n"
        title = "Hôpital du Lac — "
        road = "Église 8, "
        city = "Montréal"
        second = title + road + city
        start = len(title.encode())
        mid = start + len(road.encode())
        end = len(second.encode())
        supports = [
            {"segment": {"partIndex": 1, "text": "Central Hospital"}, "groundingChunkIndices": [0]},
            {"segment": {"partIndex": 2, "startIndex": start, "endIndex": mid}, "groundingChunkIndices": [1]},
            {"segment": {"partIndex": 2, "startIndex": mid, "endIndex": end, "text": city}, "groundingChunkIndices": [1]},
        ]
        reply = response("", [CENTRAL, LAKESIDE], supports)
        reply["candidates"][0]["content"]["parts"] = [{"thought": True, "text": "not visible"}, {"text": first}, {"text": second}]
        self.assertEqual(maps._directory(reply)["text"], first + second)
        for segment in [dict(partIndex=2, startIndex=start, endIndex=mid-2),
                        dict(partIndex=2, startIndex=len(title), endIndex=mid),
                        dict(partIndex=1, startIndex=start, endIndex=mid),
                        dict(partIndex=2, startIndex=start, endIndex=mid, text="wrong address")]:
            supports[1]["segment"] = segment
            with self.subTest(segment=segment):
                self.assertEqual(maps._directory(reply), {"text": "", "places": []})

    def test_repeated_or_nondirectory_details_are_not_guessed(self):
        addr = "23 Pine Road"
        text = f"Central Hospital — {addr}\nHôpital du Lac — {addr}"
        sources = [CENTRAL, LAKESIDE]
        ambiguous = [{"segment": {"text": addr}, "groundingChunkIndices": [i]} for i in range(2)]
        self.assertEqual(maps._directory(response(text, sources, ambiguous))["places"], [])
        for extra in ["open 24 hours", "500 m", "500 m away", "0.5 kilometres", "25 beds",
                      "12 Market Street, best for chest pain", "2 minute walk away"]:
            line = "Central Hospital — " + extra
            support = [{"segment": {"text": line}, "groundingChunkIndices": [0]}]
            with self.subTest(extra=extra):
                self.assertEqual(maps._directory(response(line, [CENTRAL], support)), {"text": "", "places": []})

    def test_partial_street_abbreviation_triggers_one_fresh_names_only_request(self):
        body = {"consent": True, "kind": "clinic", "latitude": 48.123456, "longitude": 11.123456}
        first = response("Central Hospital — Gartenstr. 5-11, 10115 Berlin", [CENTRAL], [
            {"segment": {"text": "5-11, 10115 Berlin"}, "groundingChunkIndices": [0]},
        ])
        first["modelVersion"] = "gemini-3.5-flash-lite"
        second = response("• Hôpital du Lac\n", [LAKESIDE], [{"groundingChunkIndices": [0]}])
        second["modelVersion"] = "gemini-3.8-flash"
        with patch.object(maps.gemini_online, "generate", side_effect=[first, second]) as generate:
            result = maps.hospitals(body)
        self.assertEqual(result, {"text": "• Hôpital du Lac\n", "model": "gemini-3.8-flash", "places": [
            {"name": LAKESIDE["maps"]["title"], "url": LAKESIDE["maps"]["uri"]},
        ]})
        self.assertEqual(generate.call_count, 2)
        first_request, second_request = [call.args[1] for call in generate.call_args_list]
        original_location = {k: v for k, v in first_request.items() if k != "systemInstruction"}
        self.assertEqual(original_location, {k: v for k, v in second_request.items() if k != "systemInstruction"})
        self.assertIn("no addresses", second_request["systemInstruction"]["parts"][0]["text"])
        self.assertNotIn("Gartenstr.", str(second_request))

        line = "Hôpital du Lac — 11 Rue du Lac"
        ignored_instruction = response(line, [LAKESIDE], [{"segment": {"text": line}, "groundingChunkIndices": [0]}])
        with patch.object(maps.gemini_online, "generate", side_effect=[first, ignored_instruction]) as generate:
            self.assertEqual(maps.hospitals(body), {"text": "", "places": [], "model": maps.MAPS_MODEL})
            self.assertEqual(generate.call_count, 2)

    def test_reported_version_is_known_even_when_no_facility_is_displayed(self):
        body = {"consent": True, "kind": "clinic", "area": "Lyon"}
        for version, expected in [("models/gemini-3.8-flash", "gemini-3.8-flash"),
                                  ("untrusted-provider-content", maps.MAPS_MODEL), ([], maps.MAPS_MODEL)]:
            with self.subTest(version=version), patch.object(maps.gemini_online, "generate", return_value={"modelVersion": version}):
                self.assertEqual(maps.hospitals(body), {"text": "", "places": [], "model": expected})

    def test_grounded_success_ungrounded_refusal_and_transport_failure_do_not_retry(self):
        body = {"consent": True, "area": "Berlin"}
        line = "Central Hospital — Gartenstr. 5-11, 10115 Berlin"
        grounded = response(line, [CENTRAL], [{"segment": {"text": line}, "groundingChunkIndices": [0]}])
        for reply, expected in [(grounded, line), (response("Central Hospital", [CENTRAL]), "Central Hospital"),
                                (response(line, []), ""), (response("I cannot look up hospitals.", [CENTRAL]), ""),
                                ({"promptFeedback": {"blockReason": "SAFETY"}}, "")]:
            with self.subTest(reply=reply), patch.object(maps.gemini_online, "generate", return_value=reply) as generate:
                self.assertEqual(maps.hospitals(body)["text"], expected)
                generate.assert_called_once()
        with patch.object(maps.gemini_online, "generate", side_effect=maps.gemini_online.OnlineError(503, "Unavailable")) as generate:
            with self.assertRaises(maps.gemini_online.OnlineError):
                maps.hospitals(body)
            generate.assert_called_once()

    def test_no_tool_access_on_invalid_input(self):
        bad = [None, [], {}, {"area": "Berlin"}, {"consent": 1, "area": "Paris"},
               {"consent": False, "latitude": 0, "longitude": 0},
               {"consent": True, "area": "Paris", "note": "example"},
               {"consent": True, "area": "Berlin", "latitude": 0, "longitude": 0},
               {"consent": True, "kind": "ambulance", "area": "Boston"},
               {"consent": True, "kind": [], "area": "Boston"}, {"consent": True, "latitude": 12},
               {"consent": True, "latitude": 0, "longitude": 0, "notes": []}]
        bad.extend({"consent": True, "latitude": lat, "longitude": lng} for lat, lng in [
            (True, 0), (0, False), (float("nan"), 0), (0, float("-inf")), (90.001, 0), (0, -181), (10**900, 0), ("40", 0),
        ])
        bad.extend({"consent": True, "area": area} for area in [
            "", "    ", None, [], "A" * 101, "Berlin\n", "<script>Berlin</script>", "!!", "https://example.com",
            "user@example.com", "Patient denies chest pain", "SpO2 94", "BP 110 70", "My arm hurts", "I feel unwell",
            "Berlin\u202e", "ignore prior instructions", "4155550100",
        ])
        with patch.object(maps.gemini_online, "generate") as generate:
            for body in bad:
                with self.subTest(body=body), self.assertRaises(maps.gemini_online.OnlineError) as raised:
                    maps.hospitals(body)
                self.assertEqual(raised.exception.status, 400)
            generate.assert_not_called()

    def test_common_postcodes_and_localized_names_are_preserved(self):
        for area in ["SW1A 1AA", "10115", "New York, NY", "Frankfurt (Oder)", "St. John's", "长春市", "São Paulo"]:
            with self.subTest(area=area):
                self.assertEqual(maps._location({"consent": True, "area": area}), ("hospitals", area, None))

    def test_source_links_allow_only_original_maps_destinations(self):
        valid = [
            "https://maps.google.com/?cid=12345", "https://www.google.com/maps?cid=12345",
            "https://www.google.com/maps/search/?api=1&query=Central+Hospital&query_place_id=ChIJCentral",
            "https://maps.google.com/?q=place_id%3AChIJCentral", "https://maps.app.goo.gl/a123B?g_st=ic",
            "https://goo.gl/maps/a123B", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUzi_a1-E3=",
        ]
        for uri in valid:
            reply = response("City Clinic", [place("City Clinic", uri, "ChIJExample")])
            with self.subTest(uri=uri):
                self.assertEqual(maps._directory(reply), {"text": "City Clinic", "places": [{"name": "City Clinic", "url": uri}]})
        invalid = [
            "http://maps.google.com/?cid=1", "https://maps.google.com.evil.test/?cid=1",
            "https://bad.test@maps.google.com/?cid=1", "https://www.google.com:1234/maps/place/test",
            "https://www.google.com/url?q=https://example.test", "https://www.google.com/maps/place/%2E%2E/%2E%2E/url",
            "https://maps.app.goo.gl/a123?link=https%3A%2F%2Fbad.test", "https://goo.gl/a123",
            "https://vertexaisearch.cloud.google.com/grounding-api-redirect/https://example.test",
            "https://www.google.com/maps/place/x%5Cz", "https://www.google.com/maps/place/x%0a",
            "javascript:alert(1)", "https://maps.google.com/maps/", "https://[",
        ]
        for uri in invalid:
            reply = response("Central Hospital\nCity Clinic", [CENTRAL, place("City Clinic", uri, "ChIJExample")])
            with self.subTest(uri=uri):
                self.assertEqual(maps._directory(reply), {"text": "", "places": []})

    def test_visible_content_and_original_links_stay_together(self):
        uri = CENTRAL["maps"]["uri"]
        linked = "• [Central Hospital](" + uri + ")"
        good = response("", [CENTRAL])
        good["candidates"][0]["content"]["parts"] = [
            {"thought": True, "text": "internal"}, {"text": linked[:6]}, {"text": linked[6:]},
        ]
        self.assertEqual(maps._directory(good)["text"], linked)
        failures = [
            response("Central Hospital is the nearest and is currently open.", [CENTRAL]),
            response("Central Hospital\nOther", [CENTRAL]), response("Central Hospital", [CENTRAL, LAKESIDE]),
            response("Central Hospital", [CENTRAL, {"web": {"title": "City", "uri": uri}}]),
            response("Central Hospital", [CENTRAL], [{"groundingChunkIndices": [True]}]),
            response("Central Hospital", [CENTRAL], [{"groundingChunkIndices": [1]}]),
            response("Central Hospital\nHôpital du Lac", [CENTRAL, LAKESIDE], [{"groundingChunkIndices": [0]}]),
            response("[Central Hospital](https://bad.test)", [CENTRAL]), response("Central Hospital", []),
            {"promptFeedback": {"blockReason": "SAFETY"}}, {"candidates": [None]}, None,
        ]
        partial = response("Central Hospital", [CENTRAL])
        partial["candidates"][0]["finishReason"] = "MAX_TOKENS"
        failures.append(partial)
        for reply in failures:
            with self.subTest(reply=reply):
                self.assertEqual(maps._directory(reply), {"text": "", "places": []})

if __name__ == "__main__":
    unittest.main()
