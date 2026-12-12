import unittest

from thermoharness.vlm_client import OpenAIAsyncVLMClient


class NativeTransportTest(unittest.IsolatedAsyncioTestCase):
    async def test_schema_rejection_retries_in_json_mode(self):
        client = OpenAIAsyncVLMClient("fixture", use_sdk=False)
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        formats = []

        class Unsupported(Exception):
            status_code = 400

        def backend(body):
            formats.append(body["response_format"]["type"])
            self.assertEqual(body["max_tokens"], 24)
            self.assertIn('"answer"', body["messages"][0]["content"])
            if len(formats) == 1:
                raise Unsupported("unsupported response_format json_schema")
            return '{"answer":"Yes"}'

        client._http = backend
        try:
            for _ in range(2):
                self.assertEqual(await client.complete_json("Look.", "Read it.", [], schema, 24),
                                 {"answer": "Yes"})
            self.assertEqual(formats, ["json_schema", "json_object", "json_object"])
            self.assertTrue(client.guided)
        finally:
            await client.close()
