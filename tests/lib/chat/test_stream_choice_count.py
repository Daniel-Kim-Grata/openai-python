from __future__ import annotations

import json
import asyncio
import unittest
from typing import Any
from contextlib import nullcontext

import httpx2

from openai import OpenAI, AsyncOpenAI, LengthFinishReasonError, APIResponseValidationError
from openai.lib.streaming.chat import ChatCompletionStreamState


def chunk(index: int, *, body: str | None = None, reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-synthetic",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "synthetic-model",
        "choices": [
            {
                "index": index,
                "delta": {"role": "assistant", "content": body} if body else {},
                "finish_reason": reason,
            }
        ],
    }


def usage_chunk() -> dict[str, Any]:
    return {
        **chunk(0),
        "choices": [],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }


class TestChoiceCount(unittest.TestCase):
    def test_exact_requested_choice_count(self) -> None:
        for sync in (True, False):
            for scenario in (
                "missing_at_eof",
                "missing_at_done",
                "missing_before_usage",
                "all_at_done_with_usage",
                "all_at_eof",
                "implicit_n",
                "explicit_one",
                "overridden_n",
                "overridden_to_multiple",
                "length_precedence",
                "structured_length_precedence",
                "partial_snapshot",
                "raw_create",
                "manual_state",
            ):
                with self.subTest(scenario=scenario, client="sync" if sync else "async"):
                    self.run_scenario(sync, scenario)

    def run_scenario(self, sync: bool, scenario: str) -> None:
        cases_missing = {"missing_at_eof", "missing_at_done", "missing_before_usage", "overridden_to_multiple"}
        cases_with_two = {"all_at_eof", "all_at_done_with_usage", "partial_snapshot"}
        cases_with_usage = {"missing_before_usage", "all_at_done_with_usage"}
        length_cases = {"length_precedence", "structured_length_precedence"}
        params: dict[str, Any] = {"model": "synthetic-model", "messages": [{"role": "user", "content": "test"}]}
        if scenario != "implicit_n":
            params["n"] = 1 if scenario in {"explicit_one", "overridden_to_multiple"} else 2
        if scenario == "overridden_n":
            params["extra_body"] = {"n": 1}
        if scenario == "overridden_to_multiple":
            params["extra_body"] = {"n": 2}
        if scenario in cases_with_usage:
            params["stream_options"] = {"include_usage": True}
        if scenario == "structured_length_precedence":
            # JSON object response format follows the parsed rich-input error path.
            from pydantic import BaseModel

            class Shape(BaseModel):
                value: str

            params["response_format"] = Shape
        reason = "length" if scenario in length_cases else "stop"
        chunks = [
            chunk(0, body='{"value":"x"}' if scenario == "structured_length_precedence" else "a"),
            chunk(0, reason=reason),
        ]
        if scenario in cases_with_two:
            chunks += [chunk(1, body="b"), chunk(1, reason="stop")]
        if scenario in cases_with_usage:
            chunks.append(usage_chunk())
        frames = "".join(f"data: {json.dumps(x)}\n\n" for x in chunks)
        if scenario not in {"missing_at_eof", "all_at_eof"}:
            frames += "data: [DONE]\n\n"

        def handler(req: httpx2.Request) -> httpx2.Response:
            self.assertEqual(req.url.host, "sdk-fixture.invalid")
            body = json.loads(req.content)
            expected_n = params.get("extra_body", {}).get("n", params.get("n"))
            self.assertEqual(body.get("n"), expected_n)
            self.assertEqual(body.get("stream_options"), params.get("stream_options"))
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=frames)

        def check_completion(completion: Any) -> None:
            expected = [0, 1] if scenario in cases_with_two else [0]
            self.assertEqual([choice.index for choice in completion.choices], expected)
            if scenario in cases_with_usage:
                self.assertEqual(completion.usage.total_tokens, 3)

        def check_error(error: APIResponseValidationError) -> None:
            self.assertIn("expected 2 choices", str(error))
            self.assertIn("received 1", str(error))
            self.assertIsNone(error.body)
            self.assertNotIn("authorization", error.request.headers)
            self.assertEqual(error.status_code, 200)

        options: dict[str, Any] = {
            "api_key": "fake-test-only",
            "base_url": "https://sdk-fixture.invalid/v1",
            "max_retries": 0,
        }
        transport = httpx2.MockTransport(handler)
        assert_error = self.assertRaises if scenario in cases_missing | length_cases else lambda _: nullcontext(None)
        expected_error = LengthFinishReasonError if scenario in length_cases else APIResponseValidationError

        if sync:
            with OpenAI(http_client=httpx2.Client(transport=transport), **options) as client:
                if scenario in {"raw_create", "manual_state"}:
                    state: ChatCompletionStreamState[Any] = ChatCompletionStreamState()
                    with client.chat.completions.create(**params, stream=True) as raw:
                        self.assertEqual([state.handle_chunk(item) is not None for item in raw], [True, True])
                    if scenario == "manual_state":
                        check_completion(state.get_final_completion())
                    return
                with client.chat.completions.stream(**params) as stream:
                    if scenario == "partial_snapshot":
                        self.assertEqual(next(stream).type, "chunk")
                        self.assertEqual([c.index for c in stream.current_completion_snapshot.choices], [0])
                    with assert_error(expected_error) as caught:
                        check_completion(stream.get_final_completion())
                    if scenario in cases_missing:
                        check_error(caught.exception)
        else:

            async def run() -> None:
                async with AsyncOpenAI(http_client=httpx2.AsyncClient(transport=transport), **options) as client:
                    if scenario in {"raw_create", "manual_state"}:
                        state: ChatCompletionStreamState[Any] = ChatCompletionStreamState()
                        async with await client.chat.completions.create(**params, stream=True) as raw:
                            self.assertEqual([state.handle_chunk(item) is not None async for item in raw], [True, True])
                        if scenario == "manual_state":
                            check_completion(state.get_final_completion())
                        return
                    async with client.chat.completions.stream(**params) as stream:
                        if scenario == "partial_snapshot":
                            self.assertEqual((await anext(stream)).type, "chunk")
                            self.assertEqual([c.index for c in stream.current_completion_snapshot.choices], [0])
                        with assert_error(expected_error) as caught:
                            check_completion(await stream.get_final_completion())
                        if scenario in cases_missing:
                            check_error(caught.exception)

            asyncio.run(run())
