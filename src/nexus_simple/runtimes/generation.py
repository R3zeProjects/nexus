"""Text generation adapters; numeric distributed experts use a separate contract."""
from __future__ import annotations


class GenerationAdapter:
    def chat(self, memory, message, *, max_new_bytes=None, max_new_tokens=64,
             remember_turn=True, remember_reply=True, **options):
        result = self.ask(memory, message, max_new_bytes=max_new_bytes, max_new_tokens=max_new_tokens)
        if remember_turn:
            memory.ingest(message)
        if remember_reply and result.get('answer') and result['answer'] != 'UNKNOWN':
            memory.ingest(result['answer'])
        return result

    def close(self):
        pass


class LocalGeneration(GenerationAdapter):
    def ask(self, memory, question, *, max_new_bytes=None, max_new_tokens=64):
        return memory.ask(question)

    def chat(self, memory, message, *, max_new_bytes=None, max_new_tokens=64, **options):
        return memory.chat(message, **options)


class WeightOptGeneration(GenerationAdapter):
    def __init__(self, client):
        self.client = client

    def ask(self, memory, question, *, max_new_bytes=None, max_new_tokens=64):
        return memory.ask_weightopt(question, self.client, max_new_bytes=max_new_bytes)

    def close(self):
        close = getattr(self.client, 'close', None)
        if close is not None:
            close()


class ACSOEGeneration(GenerationAdapter):
    def __init__(self, client):
        self.client = client

    def ask(self, memory, question, *, max_new_bytes=None, max_new_tokens=64):
        retrieved = memory.ask_context_dynamic(question)['context']
        prompt = f'[NEXUS MEMORY]\n{retrieved.prompt_context}\n\n[QUESTION]\n{question}'
        result = self.client.generate(prompt, max_new_tokens=max_new_tokens)
        return {'answer': result['text'], 'runtime': 'acsoe', 'memory_mode': retrieved.mode, **result}

    def close(self):
        close = getattr(self.client, 'close', None)
        if close is not None:
            close()
