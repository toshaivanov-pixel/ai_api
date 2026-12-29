"""Консольный помощник: два формата API и локальная история диалога."""

import json
import os
from pathlib import Path
import tempfile

BASE_DIR = Path(__file__).resolve().parent
SYSTEM_PROMPT = "Ты полезный ассистент. Отвечай на русском языке."


class HistoryError(Exception):
    pass


class History:
    def __init__(self, path):
        self.path = Path(path)
        self.messages = self._load()

    def _load(self):
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, list) or len(data) % 2:
                raise ValueError("ожидается список пар сообщений")
            for index, message in enumerate(data):
                role = "user" if index % 2 == 0 else "assistant"
                if not isinstance(message, dict) or message.get("role") != role or not isinstance(message.get("content"), str):
                    raise ValueError("неверный формат сообщений")
            return data
        except (OSError, ValueError) as exc:
            raise HistoryError(f"Не удалось загрузить историю {self.path}: {exc}. Файл не изменён.") from exc

    def save(self, messages):
        temp_name = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as file:
                temp_name = file.name
                json.dump(messages, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_name, self.path)
            self.messages = messages
        except OSError as exc:
            raise HistoryError(f"Не удалось сохранить историю: {exc}") from exc
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)


def request_openai(client, model, messages):
    response = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    )
    if not response.choices or not response.choices[0].message.content:
        raise ValueError("API не вернул текст ответа")
    return response.choices[0].message.content, None


def request_claude(client, model, messages, budget, max_tokens):
    response = client.messages.create(
        model=model, system=SYSTEM_PROMPT, messages=messages, max_tokens=max_tokens,
        thinking={"type": "enabled", "budget_tokens": budget},
    )
    text = "\n".join(block.text for block in response.content if block.type == "text" and block.text)
    if not text:
        raise ValueError("API не вернул текст ответа; возможно, исчерпан лимит токенов")
    details = getattr(response.usage, "output_tokens_details", None)
    thinking_tokens = getattr(details, "thinking_tokens", None) if details else None
    stats = {
        "budget": budget,
        "input": response.usage.input_tokens,
        "output": response.usage.output_tokens,
        "thinking": thinking_tokens,
        "stop_reason": response.stop_reason,
    }
    return text, stats


def respond(history, prompt, request):
    """Добавлять пару только после успешного ответа и сохранения."""
    pending = [*history.messages, {"role": "user", "content": prompt}]
    answer, stats = request(pending)
    history.save([*pending, {"role": "assistant", "content": answer}])
    return answer, stats


def main():
    try:
        from dotenv import load_dotenv
        import openai
        import anthropic
    except ImportError:
        print("Не установлены зависимости. Выполните: python -m pip install -r requirements.txt")
        return 1

    load_dotenv(BASE_DIR / ".env")
    key = os.getenv("PROXY_API_KEY", "").strip()
    if not key:
        print("Не задан PROXY_API_KEY. Скопируйте .env.example в .env и добавьте свой ключ.")
        return 1
    try:
        timeout = float(os.getenv("TIMEOUT_SECONDS", "60"))
        budget = int(os.getenv("THINKING_BUDGET", "1500"))
        max_tokens = int(os.getenv("MAX_TOKENS", "4096"))
        if not 0 < timeout <= 3600 or budget < 1024 or budget >= max_tokens:
            raise ValueError("нужны TIMEOUT_SECONDS от 0 до 3600, THINKING_BUDGET >= 1024 и MAX_TOKENS > THINKING_BUDGET")
    except ValueError as exc:
        print(f"Ошибка настроек: {exc}")
        return 1

    print("Режим: 1 — Claude с размышлениями (по умолчанию); 2 — обычная модель.")
    while True:
        selection = input("Выберите 1 или 2: ").strip()
        if selection in ("", "1", "2"):
            break
        print("Введите 1 или 2.")
    mode = "claude" if selection in ("", "1") else "openai"
    model = os.getenv("CLAUDE_MODEL", "anthropic/claude-sonnet-4-6") if mode == "claude" else os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")
    try:
        history = History(BASE_DIR / "history" / f"{mode}.json")
    except HistoryError as exc:
        print(exc)
        return 1
    if mode == "claude":
        client = anthropic.Anthropic(api_key=key, base_url="https://api.proxyapi.ru", timeout=timeout, max_retries=0)
        request = lambda messages: request_claude(client, model, messages, budget, max_tokens)
    else:
        client = openai.OpenAI(api_key=key, base_url="https://api.proxyapi.ru/v1", timeout=timeout, max_retries=0)
        request = lambda messages: request_openai(client, model, messages)
    print(f"Модель: {model}. Загружено сообщений: {len(history.messages)}.")
    print("Команды: /clear — очистить историю текущего режима; /exit или exit — выход.")
    while True:
        try:
            prompt = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДо свидания!")
            return 0
        if prompt.lower() in ("/exit", "exit", "выход"):
            print("До свидания!")
            return 0
        if prompt == "/clear":
            try:
                history.save([])
                print("История текущего режима очищена.")
            except HistoryError as exc:
                print(exc)
            continue
        if not prompt:
            continue
        try:
            answer, stats = respond(history, prompt, request)
            print(f"\nАссистент: {answer}")
            if stats:
                thinking = stats['thinking'] if stats['thinking'] is not None else "не предоставлено API"
                print(f"[Reasoning: бюджет {stats['budget']}; токены размышлений: {thinking}; вход: {stats['input']}; выход: {stats['output']}; завершение: {stats['stop_reason']}]")
                if stats["stop_reason"] == "max_tokens":
                    print("Ответ мог быть обрезан: достигнут MAX_TOKENS.")
        except HistoryError as exc:
            print(f"{exc}. Ответ не добавлен в историю; повторный запрос может снова списать средства.")
        except (openai.APIError, anthropic.APIError, ValueError) as exc:
            print(f"Ошибка запроса: {exc}. История не изменена; проверьте ключ, баланс, название модели и соединение.")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nДо свидания!")
