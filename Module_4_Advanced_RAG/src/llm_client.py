
import time
import requests


MODEL_NAME = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/chat"

DEFAULT_SYSTEM_PROMPT = """
You are an academic assistant at SDU University.
Respond strictly in English.
Use clear, concise, and professional language.
Follow the user's instructions carefully.
Do not invent information.
"""


class LLMClient:

    def __init__(
        self,
        model_name=MODEL_NAME,
        temperature=0.1
    ):
        self.model_name = model_name
        self.temperature = temperature

    def generate(
        self,
        prompt,
        system_prompt=DEFAULT_SYSTEM_PROMPT
    ):

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": 4096,
                "num_predict": 512
            }
        }

        try:
            response = requests.post(
                OLLAMA_URL,
                json=payload,
                timeout=180
            )

            response.raise_for_status()

            result = response.json()

            return result["message"]["content"].strip()

        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running."
            )

        except requests.exceptions.Timeout:
            raise RuntimeError(
                "LLM generation timed out."
            )

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Ollama API error: {error}"
            )


if __name__ == "__main__":

    client = LLMClient()

    prompt = (
        "Explain Retrieval-Augmented Generation "
        "in exactly three short sentences."
    )

    start_time = time.perf_counter()

    answer = client.generate(prompt)

    elapsed_time = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("LLM CLIENT TEST")
    print("=" * 60)

    print(f"\nModel: {client.model_name}")
    print(f"Temperature: {client.temperature}")
    print(f"\nQuestion: {prompt}")
    print(f"\nAnswer:\n{answer}")
    print(f"\nResponse time: {elapsed_time:.2f} seconds")

    print("\nLLM client works successfully!")
