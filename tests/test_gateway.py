import asyncio
import importlib
import unittest

from pydantic import ValidationError


gateway = importlib.import_module("gateway.app")


class GatewayTests(unittest.TestCase):
    def test_authentication_is_disabled_only_when_key_is_unset(self):
        old = gateway.API_KEY
        try:
            gateway.API_KEY = ""
            self.assertTrue(gateway.authorized(None))
            gateway.API_KEY = "secret"
            self.assertFalse(gateway.authorized(None))
            self.assertFalse(gateway.authorized("Bearer wrong"))
            self.assertTrue(gateway.authorized("Bearer secret"))
        finally:
            gateway.API_KEY = old

    def test_chat_request_rejects_unknown_fields_and_output_over_limit(self):
        with self.assertRaises(ValidationError):
            gateway.ChatRequest(model="qwen-1.5b-instruct", messages=[{"role": "user", "content": "hi"}], top_p=0.5)
        with self.assertRaises(ValidationError):
            gateway.ChatRequest(model="qwen-1.5b-instruct", messages=[{"role": "user", "content": "hi"}], max_tokens=gateway.MAX_OUTPUT_TOKENS + 1)
        accepted = gateway.ChatRequest(model="qwen-1.5b-instruct", messages=[{"role": "user", "content": "hi"}],
                                        max_tokens=64, min_tokens=64, ignore_eos=True, stream=True,
                                        stream_options={"include_usage": True})
        self.assertEqual(accepted.min_tokens, 64)
        with self.assertRaises(ValidationError):
            gateway.ChatRequest(model="qwen-1.5b-instruct", messages=[{"role": "user", "content": "hi"}],
                                max_tokens=4, min_tokens=5)

    def test_capacity_limit_rejects_without_queueing(self):
        from fastapi import HTTPException
        from types import SimpleNamespace

        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(inflight=gateway.MAX_INFLIGHT)))
        with self.assertRaises(HTTPException) as raised:
            gateway.acquire_slot(request)
        self.assertEqual(raised.exception.status_code, 429)
        self.assertEqual(request.app.state.inflight, gateway.MAX_INFLIGHT)

    def test_rate_limit_is_per_identity_and_returns_retry_after(self):
        from fastapi import HTTPException
        from types import SimpleNamespace

        old = gateway.RATE_LIMIT_PER_MINUTE
        try:
            gateway.RATE_LIMIT_PER_MINUTE = 1
            gateway._rate_windows.clear()
            request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
            gateway.enforce_rate_limit(request, None)
            with self.assertRaises(HTTPException) as raised:
                gateway.enforce_rate_limit(request, None)
            self.assertEqual(raised.exception.status_code, 429)
            self.assertIn("Retry-After", raised.exception.headers)
        finally:
            gateway.RATE_LIMIT_PER_MINUTE = old
            gateway._rate_windows.clear()

    def test_body_limit_rejects_chunked_oversize_body(self):
        async def check():
            async def downstream(scope, receive, send):
                await receive()
                self.fail("oversize request reached downstream app")

            middleware = gateway.BodyLimitMiddleware(downstream, max_bytes=3)
            messages = [{"type": "http.request", "body": b"four", "more_body": False}]
            sent = []

            async def receive():
                return messages.pop(0)

            async def send(message):
                sent.append(message)

            await middleware({"type": "http", "path": "/v1/chat/completions", "headers": []}, receive, send)
            starts = [message for message in sent if message["type"] == "http.response.start"]
            self.assertEqual(starts[0]["status"], 413)

        asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
