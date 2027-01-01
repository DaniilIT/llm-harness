import argparse
import sys
from json import JSONDecodeError

import httpx

OLLAMA_URL = 'http://localhost:11434'
MODEL = 'gemma4:12b'


def build_chat_request(content: str) -> dict[str, object]:
    """Сформировать запрос к Ollama для одного сообщения пользователя."""
    return {
        'model': MODEL,
        'messages': [
            {'role': 'user', 'content': content},
        ],
        'stream': False,
        'think': True,
    }


def extract_message_content(data: object) -> str:
    """Извлечь текст сообщения из ответа Ollama."""
    if not isinstance(data, dict):
        raise TypeError('Ожидался JSON-объект в ответе Ollama')

    message = data.get('message')
    if not isinstance(message, dict):
        raise TypeError('Поле message должно быть объектом')

    content = message.get('content')
    if not isinstance(content, str):
        raise TypeError('Поле message.content должно быть строкой')

    return content


def extract_error_message(response: httpx.Response) -> str:
    """Извлечь текст ошибки из ответа Ollama."""
    content_type = response.headers.get('content-type', '')

    if 'application/json' in content_type:
        try:
            response_data = response.json()
        except JSONDecodeError:
            return response.text

        if isinstance(response_data, dict):
            error_message = response_data.get('error')
            if isinstance(error_message, str):
                return error_message

    return response.text


def main() -> None:
    parser = argparse.ArgumentParser(description='Минималистичный харнес')
    parser.add_argument('question', help='Запрос пользователя')

    args = parser.parse_args()
    content = args.question.strip()
    if not content:
        parser.error('Пустой запрос')

    ollama_chat_url = OLLAMA_URL + '/api/chat'
    request = build_chat_request(content)

    try:
        response = httpx.post(
            ollama_chat_url,
            json=request,
            timeout=60.0,
        )
    except httpx.ConnectError:
        print('Не удалось установить соединение', file=sys.stderr)
        sys.exit(1)
    except httpx.TimeoutException:
        print(
            'Превышено время ожидания при обращении к Ollama. Попробуйте повторить запрос.',
            file=sys.stderr,
        )
        sys.exit(1)
    except httpx.RequestError:
        print(
            'Ошибка при выполнении запроса к Ollama.',
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        print(
            f'Ошибка HTTP ({exc.response.status_code}):',
            extract_error_message(response),
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        data = response.json()
    except JSONDecodeError, UnicodeDecodeError:
        print('Не удалось разобрать JSON в ответе Ollama.', file=sys.stderr)
        sys.exit(1)

    try:
        answer = extract_message_content(data)
    except TypeError as exc:
        print(f'Неверная структура ответа Ollama: {exc}', file=sys.stderr)
        sys.exit(1)

    print(answer)


if __name__ == '__main__':
    main()
