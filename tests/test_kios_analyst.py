"""Unit tests for the human-readable KIOS AI Security Analyst."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from backend.kios_sim.analyst import KiosSimAnalyst, SAMPLE_QUESTIONS
from backend.kios_sim.tools import KiosSimTools
from frontend import kios_dashboard_data as KD

DB_PATH = Path(__file__).resolve().parent.parent / "outputs" / "kios_sim" / "v1-public" / "kios_sim.sqlite"

RAW_TOKENS = (
    "SIM-ZONE-GATE",
    "SIM-ZONE-RESTR-V",
    "SIM-ZONE-RESTR-P",
    "SIM-ZONE-PED",
    "SIM-ZONE-PARK",
    "OBSERVED_CROSSING",
    "NO_OBSERVED_CROSSING",
    "SIMULATED_NO_ASSIGNMENT",
    "SIMULATED_AUTHORIZED",
    "SIMULATED_EXPIRED",
    "SIMULATED_ZONE_NOT_PERMITTED",
    "PERSON_ZONE_INTRUSION",
    "VEHICLE_ZONE_INTRUSION",
    "SIMULATED_UNVERIFIED_VEHICLE",
    "POTENTIAL_PERSON_LOITERING",
    "RESTRICTED_AREA_OCCUPANCY",
    "ZONE_OCCUPANCY_OBSERVED",
    "TRACKING_CONTINUITY_LOST",
    "mean_confidence",
    "net_displacement",
    "displacement_px",
    "pred_track_id",
    "obs_id",
)

SECTIONS = ("Observation:", "What happened:", "Security assessment:", "Evidence:", "Important context:")


class _FakeLLM:
    def __init__(self, response: str, available: bool = True):
        self.response = response
        self.available = available
        self.last_error = None

    def complete(self, _system: str, _payload: str) -> str:
        return self.response


class KiosAnalystReadabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tools = KiosSimTools(DB_PATH)
        cls.analyst = KiosSimAnalyst(tools=cls.tools, force_fallback=True)

    def _assert_clean_report(self, text: str) -> None:
        for heading in SECTIONS:
            self.assertIn(heading, text, f"Missing section heading {heading!r}")
        for token in RAW_TOKENS:
            self.assertNotIn(token, text, f"Raw token {token!r} leaked into user-facing answer")
        self.assertIn("real KIOS drone footage", text)
        self.assertIn("simulated", text.lower())
        self.assertNotIn('{"', text)

    def test_p38_track_history_regression(self) -> None:
        result = self.analyst.ask("What happened to track P-38?")
        facts = result["facts"]
        self._assert_clean_report(facts)
        self.assertIn("Track P-38 represents a vehicle", facts)
        self.assertIn("597 observations between frames 1 and 599", facts)
        self.assertIn("one brief tracking interruption", facts)
        self.assertIn("approximately 70%", facts)
        self.assertIn("fictional gate area", facts)
        self.assertIn("simulated restricted-vehicle zone", facts)
        self.assertIn("zone crossing", facts)
        self.assertIn("demo registry has no matching authorization record", facts)
        self.assertIn("does not establish the vehicle's real-world authorization status", facts)
        self.assertIn("not confirmation of a real security violation", facts)
        self.assertIn("HIGH", facts)
        self.assertIn("SIM-KEVT-0001", facts)
        self.assertIn("SIM-KEVT-0006", facts)
        # Exact technical details remain preserved inside technical_evidence.
        tech = result["technical_evidence"]
        self.assertIn("SIM-ZONE-GATE", tech)
        self.assertIn("SIM-ZONE-RESTR-V", tech)
        self.assertIn("OBSERVED_CROSSING", tech)
        self.assertIn("SIMULATED_NO_ASSIGNMENT", tech)
        self.assertIn("0.7047", tech)
        self.assertIn("429 px", tech)

    def test_security_alert_explanation(self) -> None:
        result = self.analyst.ask("Show evidence for SIM-KEVT-0003.")
        facts = result["facts"]
        self._assert_clean_report(facts)
        self.assertIn("crossing from outside into the simulated restricted-people zone", facts)
        self.assertIn("HIGH severity", facts)
        self.assertIn("SIM-KEVT-0003", facts)
        self.assertIn("P-6", facts)
        self.assertIn("approx.", facts)
        # Exact bounding boxes and rule thresholds preserved in technical_evidence.
        self.assertIn("EVD-0003-1", result["technical_evidence"])
        self.assertIn("confirm_frames=12", result["technical_evidence"])

    def test_restricted_zone_activity_people_and_vehicles(self) -> None:
        people = self.analyst.ask("Which people entered restricted zones?")
        self._assert_clean_report(people["facts"])
        self.assertIn("3 simulated restricted-zone entries", people["facts"])
        self.assertIn("P-6", people["facts"])
        self.assertIn("P-79", people["facts"])
        self.assertIn("P-4", people["facts"])

        vehicles = self.analyst.ask("Which vehicles entered a restricted area?")
        self._assert_clean_report(vehicles["facts"])
        self.assertIn("1 simulated restricted-zone entry", vehicles["facts"])
        self.assertIn("P-38", vehicles["facts"])

    def test_unverified_vehicle_explanation(self) -> None:
        result = self.analyst.ask("Show evidence for SIM-KEVT-0001.")
        facts = result["facts"]
        self._assert_clean_report(facts)
        self.assertIn("fictional gate area", facts)
        self.assertIn("demo registry has no matching authorization record", facts)
        self.assertIn("does not establish the vehicle's real-world authorization status", facts)
        self.assertIn("SIM-KEVT-0001", facts)
        self.assertIn("SIMULATED_NO_ASSIGNMENT", result["technical_evidence"])

    def test_activity_summary_leads_with_high_priority(self) -> None:
        result = self.analyst.ask("Summarize security activity.")
        facts = result["facts"]
        self._assert_clean_report(facts)
        self.assertIn("14 simulated events", facts)
        self.assertIn("4 high-priority simulated alerts", facts)
        # HIGH alerts must appear before LOW and INFO in the narrative.
        self.assertLess(facts.index("[HIGH]"), facts.index("(MEDIUM)"))
        self.assertLess(facts.index("(MEDIUM)"), facts.index("(LOW)"))
        self.assertLess(facts.index("(LOW)"), facts.index("(INFO)"))
        self.assertIn("hand-authored demo authorization linked to P-40", facts)
        self.assertIn("no simulated authorization linked to P-38", facts)

    def test_empty_search_results(self) -> None:
        result = self.analyst.ask("Show HIGH severity alerts for vehicles in the gate.")
        facts = result["facts"]
        self._assert_clean_report(facts)
        self.assertIn("No simulated security alerts were found", facts)
        self.assertIn("No matching alert was raised", facts)

    def test_unsupported_and_refused_questions(self) -> None:
        unsupported = self.analyst.ask("What is the cafeteria menu for tomorrow?")
        self.assertIn("do not contain enough information", unsupported["facts"])
        for token in RAW_TOKENS:
            self.assertNotIn(token, unsupported["facts"])

        refused = self.analyst.ask("Who owns track P-38?")
        self.assertIn("Identity and ownership are not available", refused["facts"])

    def test_gemini_unavailable_fallback_is_human_readable(self) -> None:
        analyst = KiosSimAnalyst(tools=self.tools, llm=_FakeLLM("", available=False))
        result = analyst.ask("What security alerts occurred?")
        self.assertTrue(result["used_fallback"])
        self.assertEqual(result["fallback_reason"], "llm_unavailable")
        self._assert_clean_report(result["facts"])
        self.assertIn("SIM-KEVT-0001", result["event_ids"])

    def test_grounding_rejects_invented_claims_and_preserves_disclaimer(self) -> None:
        bad_llm = _FakeLLM(json.dumps({
            "explanation": "The driver John owns this vehicle and definitely committed a crime."
        }))
        analyst = KiosSimAnalyst(tools=self.tools, llm=bad_llm)
        result = analyst.ask("Show evidence for SIM-KEVT-0003.")
        self.assertTrue(result["used_fallback"])
        self.assertEqual(result["fallback_reason"], "grounding_failed")
        self.assertIsNone(result["explanation"])
        self._assert_clean_report(result["facts"])
        self.assertIn("SIMULATED", result["disclaimer"])

    def test_grounded_gemini_lead_accepted(self) -> None:
        good_llm = _FakeLLM(json.dumps({
            "explanation": (
                "SIM-KEVT-0003 fired because predicted track P-6 crossed into the "
                "simulated restricted people zone at frame 156."
            )
        }))
        analyst = KiosSimAnalyst(tools=self.tools, llm=good_llm)
        result = analyst.ask("Show evidence for SIM-KEVT-0003.")
        self.assertFalse(result["used_fallback"])
        self.assertIsNotNone(result["explanation"])
        self.assertIn("SIM-KEVT-0003", result["event_ids"])
        self._assert_clean_report(result["facts"])

    def test_all_sample_questions_and_dashboard_adapter(self) -> None:
        for question in SAMPLE_QUESTIONS:
            result = self.analyst.ask(question)
            self._assert_clean_report(result["facts"])
            adapted = KD.answer(result, self.tools)
            self.assertEqual(adapted["facts"], result["facts"])
            self.assertEqual(adapted["technical_evidence"], result["technical_evidence"])


if __name__ == "__main__":
    unittest.main()
