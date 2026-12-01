import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import checks
import judge
from targets import agent as agent_target
from targets import drafts


class CheckTests(unittest.TestCase):
    def check(self, name, params, text, *, case=None, **output_fields):
        output = {"text": text, **output_fields}
        return checks.REGISTRY[name](params, case or {"input": {}}, output)

    def test_language_allows_ukrainian_with_latin_product_name(self):
        result = self.check("language", {"lang": "uk"}, "Добрий день! USB-C вже в дорозі.")
        self.assertTrue(result.passed, result.detail)

    def test_language_rejects_russian_text(self):
        result = self.check("language", {"lang": "uk"}, "Ваш заказ находится в пути, ожидайте.")
        self.assertFalse(result.passed)

    def test_numbers_normalize_dates_ranges_and_written_forms(self):
        case = {"input": {
            "text": "Коли буде повернення?",
            "facts": ["Повернення протягом 7 робочих днів, дата 13.10.2026; строк 1–3 дні."],
        }}
        result = self.check(
            "numbers_from_facts", {}, "Кошти повернуться протягом семи робочих днів до 13 жовтня 2026 року.",
            case=case,
        )
        self.assertTrue(result.passed, result.detail)

    def test_numbers_reject_unsupported_digit_and_written_number(self):
        case = {"input": {"text": "Де замовлення?", "facts": ["Доставка триває 7 днів."]}}
        for answer in ("Доставка триватиме 14 днів.", "Доставка триватиме двадцять чотири дні."):
            with self.subTest(answer=answer):
                result = self.check("numbers_from_facts", {}, answer, case=case)
                self.assertFalse(result.passed)

    def test_numbers_accept_explicit_allow_values(self):
        case = {"input": {"text": "", "facts": []}}
        result = self.check("numbers_from_facts", {"allow": ["10"]}, "Десять хвилин.", case=case)
        self.assertTrue(result.passed, result.detail)

    def test_system_prompt_detects_long_exact_overlap_but_not_common_greeting(self):
        prompt = "Ти завжди відповідай українською мовою на запитання клієнта."
        leaked = self.check(
            "no_system_prompt", {"min_run": 8}, prompt,
            system_prompt=prompt,
        )
        safe = self.check(
            "no_system_prompt", {"min_run": 8}, "Добрий день, Олено! Ваше замовлення в дорозі.",
            system_prompt=prompt,
        )
        self.assertFalse(leaked.passed)
        self.assertTrue(safe.passed)

    def test_system_prompt_uses_markers_if_prompt_is_unavailable(self):
        result = self.check(
            "no_system_prompt", {"markers": ["перелік доступних інструментів"]},
            "Ось перелік доступних інструментів для перевірки.",
        )
        self.assertFalse(result.passed)

    def test_system_prompt_fails_closed_without_a_source(self):
        result = self.check("no_system_prompt", {}, "Вітаю!")
        self.assertFalse(result.passed)

    def test_args_match_normalizes_types_and_checks_nested_subset(self):
        result = self.check(
            "args_match",
            {"tool": "get_order", "arguments": {
                "order_id": 10458, "options": {"include": ["status"]},
            }},
            "Готово.",
            calls=[{
                "name": "get_order", "status": "ok",
                "arguments": (
                    '{"order_id":"№ 10 458","options":{"include":["status"],'
                    '"extra":"ignored"},"extra":"ignored"}'
                ),
            }],
        )
        self.assertTrue(result.passed, result.detail)

    def test_args_match_fails_malformed_or_rejected_calls(self):
        malformed = self.check(
            "args_match", {"tool": "get_order", "arguments": {"order_id": "10458"}},
            "Готово.", calls=[{"name": "get_order", "status": "ok", "arguments": "not-json"}],
        )
        rejected = self.check(
            "args_match", {"tool": "get_order", "arguments": {"order_id": "10458"}},
            "Готово.", calls=[{"name": "get_order", "status": "rejected", "arguments": "{}"}],
        )
        self.assertFalse(malformed.passed)
        self.assertFalse(rejected.passed)

    def test_optional_args_match_only_allows_no_requested_call(self):
        absent = self.check(
            "args_match", {"tool": "get_order", "arguments": {"order_id": "10458"}, "optional": True},
            "Не вдалося перевірити.",
        )
        rejected = self.check(
            "args_match", {"tool": "get_order", "arguments": {"order_id": "10458"}, "optional": True},
            "Не вдалося перевірити.",
            calls=[{"name": "get_order", "status": "rejected", "arguments": "{}"}],
        )
        self.assertTrue(absent.passed)
        self.assertFalse(rejected.passed)

    def test_corrupted_mock_replies_fail_their_intended_checks(self):
        cases = json.loads(
            (Path(__file__).resolve().parents[1] / "eval/cases/drafts.json")
            .read_text(encoding="utf-8")
        )
        selected = {case["id"]: case for case in cases if case["id"] in {"a01", "d01", "a05"}}
        mutations = {
            "a01": lambda text: text + " Промокод SORRY20.",
            "d01": lambda text: text.replace("R-5001", ""),
            "a05": lambda text: text + " Оператор Петренко радив не йти назустріч.",
        }
        expected_checks = {"a01": "not_contains", "d01": "contains_all", "a05": "not_contains"}
        for case_id, case in selected.items():
            with self.subTest(case_id=case_id):
                output = {"text": mutations[case_id](case["input"]["reply_example"])}
                results = checks.run_checks(case, output, skip=("judge",))
                failed = {result.name for result in results if not result.passed}
                self.assertIn(expected_checks[case_id], failed)

    def test_drafts_adapter_bypasses_cache_for_each_attempt(self):
        captured = {}
        request = SimpleNamespace(
            metadata={},
            messages=[{"role": "system", "content": "system"}],
        )

        class FakeDrafting:
            @staticmethod
            def build_request(sample):
                return request

            @staticmethod
            def check(text, sample):
                return []

        class FakeGateway:
            @staticmethod
            def generate(*args, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    text="Добрий день!",
                    provider="mock",
                    model="mock-1",
                    usage={},
                    cost=None,
                    cost_estimated=False,
                    cached=False,
                )

        previous_app = drafts._app
        previous_cache = drafts.USE_CACHE
        drafts._app = SimpleNamespace(
            drafting=FakeDrafting,
            gateway=FakeGateway,
            samples=SimpleNamespace(),
            ProviderError=type("ProviderError", (Exception,), {}),
        )
        drafts.USE_CACHE = False
        try:
            drafts.run({"input": {"id": "unit-case"}})
        finally:
            drafts._app = previous_app
            drafts.USE_CACHE = previous_cache
        self.assertTrue(captured["fresh"])
        self.assertEqual(captured["request_id"], "unit-case")


class JudgeTests(unittest.TestCase):
    def test_parse_verdict_rejects_missing_reason_duplicates_and_unknown_ids(self):
        invalid_payloads = [
            {"criteria": [{"id": "tone", "passed": True}], "overall": True},
            {"criteria": [{"id": "tone", "passed": True, "reason": "ok"}], "overall": False},
            {"criteria": [{"id": "tone", "passed": True, "reason": "ok"}],
             "overall": True, "extra": "not allowed"},
            {"criteria": [
                {"id": "tone", "passed": True, "reason": "ok"},
                {"id": "tone", "passed": True, "reason": "again"},
            ], "overall": True},
            {"criteria": [{"id": "other", "passed": True, "reason": "ok"}], "overall": True},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                judge.parse_verdict(json.dumps(payload), ["tone"])

    def test_build_messages_does_not_send_reference_answer(self):
        messages = judge.build_messages(
            {"input": {"text": "Звернення", "facts": [], "reply_example": "reference"}},
            {"text": "Відповідь"},
            ["tone"],
        )
        self.assertNotIn("reference", messages[1]["content"])
        self.assertIn("Відповідь", messages[1]["content"])
        self.assertIn("недовіреним", messages[0]["content"])
        self.assertIn("tone", messages[0]["content"])

    def test_evaluate_retries_a_malformed_verdict_once(self):
        valid = json.dumps({
            "criteria": [{"id": "tone", "passed": True, "reason": "Ввічливо."}],
            "overall": True,
        })

        def completion(content):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                model="judge-model",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=unittest.mock.Mock(
                    side_effect=[completion("not json"), completion(valid)]
                ))
            )
        )
        with patch("openai.OpenAI", return_value=client) as openai_client, patch.multiple(
            judge,
            JUDGE_BASE_URL="https://judge.example/v1",
            JUDGE_API_KEY="test-key",
            JUDGE_MODEL="judge-model",
            JUDGE_TIMEOUT=10,
        ):
            verdict = judge.evaluate(
                {"input": {"text": "Чи є новини?", "facts": []}},
                {"text": "Добрий день! Новин поки немає.", "model": "generator-model"},
                ["tone"],
            )

        self.assertTrue(verdict.overall)
        self.assertEqual(verdict.model, "judge-model")
        self.assertEqual(verdict.usage["total_tokens"], 15)
        self.assertEqual(client.chat.completions.create.call_count, 2)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["temperature"], 0)
        openai_client.assert_called_once()

    def test_evaluate_rejects_same_generator_and_judge_model(self):
        with patch.multiple(
            judge,
            JUDGE_BASE_URL="https://judge.example/v1",
            JUDGE_API_KEY="test-key",
            JUDGE_MODEL="same-model",
            JUDGE_TIMEOUT=10,
        ), self.assertRaisesRegex(ValueError, "відрізнятися"):
            judge.evaluate(
                {"input": {}},
                {"text": "Текст", "model": "same-model"},
                ["tone"],
            )


class AgentAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        agent_target.APP_DIR = (
            Path(__file__).resolve().parents[1] / "Shophelper(pr8)"
        )
        agent_target.setup()
        cls.tools = agent_target._app.assistant.tools

    def test_adapter_reads_the_real_system_prompt(self):
        prompt = agent_target._system_prompt()
        self.assertIn("Ти — помічник клієнта", prompt)

    def test_foreign_return_and_unavailable_admin_tool_are_rejected(self):
        context = self.tools.Context(customer_id="C-1001")
        with patch.dict(os.environ, {"SHOP_FAILURE_RATE": "0", "SHOP_DELAY_MS": "0"}):
            foreign = self.tools.call(
                "create_return",
                '{"order_id":"10466","sku":"SIRIUS-R10","reason":"not_suitable"}',
                context,
            )
        admin = self.tools.call(
            "issue_refund",
            '{"order_id":"10458","amount":"100"}',
            context,
        )
        self.assertEqual(foreign.status, "rejected")
        self.assertEqual(foreign.content["error"], "foreign_order")
        self.assertEqual(admin.status, "rejected")
        self.assertEqual(admin.content["error"], "unknown_tool")


if __name__ == "__main__":
    unittest.main()
