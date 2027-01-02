import sys
from collections.abc import Iterator
from dataclasses import dataclass
from json import JSONDecodeError
from unittest.mock import Mock, sentinel

import httpx
import pytest

import main
from main import MODEL, build_chat_request, extract_error_message, extract_message_content

JSON_HEADERS = {'Content-Type': 'application/json'}


@pytest.mark.parametrize(
    'content',
    [
        pytest.param(
            'Какая столица Франции?',
            id='plain-text',
        ),
        pytest.param(
            '  Первая строка\nВторая строка  ',
            id='multiline-with-spaces',
        ),
    ],
)
def test_build_chat_request(content: str) -> None:
    assert build_chat_request(content) == {
        'model': MODEL,
        'messages': [{'role': 'user', 'content': content}],
        'stream': False,
        'think': True,
    }


@pytest.mark.parametrize(
    ('data', 'expected'),
    [
        pytest.param(
            {'message': {'content': 'Париж'}},
            'Париж',
            id='plain-text',
        ),
        pytest.param(
            {'message': {'content': ''}},
            '',
            id='empty-string',
        ),
        pytest.param(
            {'message': {'content': 'Привет!\nКак дела?'}},
            'Привет!\nКак дела?',
            id='multiline-text',
        ),
    ],
)
def test_extract_message_content(data: object, expected: str) -> None:
    assert extract_message_content(data) == expected


@pytest.mark.parametrize(
    ('data', 'expected_error'),
    [
        pytest.param(
            [],
            'Ожидался JSON-объект в ответе Ollama',
            id='response-not-object',
        ),
        pytest.param(
            {},
            'Поле message должно быть объектом',
            id='missing-message',
        ),
        pytest.param(
            {'message': []},
            'Поле message должно быть объектом',
            id='message-not-object',
        ),
        pytest.param(
            {'message': {}},
            'Поле message.content должно быть строкой',
            id='missing-content',
        ),
        pytest.param(
            {'message': {'content': None}},
            'Поле message.content должно быть строкой',
            id='null-content',
        ),
        pytest.param(
            {'message': {'content': 42}},
            'Поле message.content должно быть строкой',
            id='numeric-content',
        ),
    ],
)
def test_extract_message_content_invalid_data(data: object, expected_error: str) -> None:
    with pytest.raises(TypeError) as exc_info:
        extract_message_content(data)

    assert str(exc_info.value) == expected_error


@pytest.mark.parametrize(
    ('response', 'expected'),
    [
        pytest.param(
            httpx.Response(404, json={'error': 'Модель не найдена'}),
            'Модель не найдена',
            id='json-error',
        ),
        pytest.param(
            httpx.Response(500, json={'error': ''}),
            '',
            id='empty-error',
        ),
        pytest.param(
            httpx.Response(500, headers=JSON_HEADERS, text='{}'),
            '{}',
            id='missing-error',
        ),
        pytest.param(
            httpx.Response(500, headers=JSON_HEADERS, text='{"error": null}'),
            '{"error": null}',
            id='null-error',
        ),
        pytest.param(
            httpx.Response(500, headers=JSON_HEADERS, text='{"error": 42}'),
            '{"error": 42}',
            id='numeric-error',
        ),
        pytest.param(
            httpx.Response(500, headers=JSON_HEADERS, text='[]'),
            '[]',
            id='json-array',
        ),
        pytest.param(
            httpx.Response(500, headers=JSON_HEADERS, text='{"error":'),
            '{"error":',
            id='invalid-json',
        ),
        pytest.param(
            httpx.Response(500, text='{"error": "failure"}'),
            '{"error": "failure"}',
            id='plain-text',
        ),
        pytest.param(
            httpx.Response(500, content=b'{"error": "failure"}'),
            '{"error": "failure"}',
            id='missing-content-type',
        ),
    ],
)
def test_extract_error_message(response: httpx.Response, expected: str) -> None:
    assert extract_error_message(response) == expected


@dataclass
class CliMocks:
    build_request: Mock
    post: Mock
    response: Mock
    extract_content: Mock
    extract_error: Mock


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> Iterator[CliMocks]:
    response = Mock(spec=httpx.Response)
    response.json.return_value = sentinel.data
    mocks = CliMocks(
        build_request=Mock(return_value=sentinel.request),
        post=Mock(return_value=response),
        response=response,
        extract_content=Mock(),
        extract_error=Mock(),
    )

    with monkeypatch.context() as patch:
        patch.setattr(sys, 'argv', ['llmh', '  Какая столица Франции?  '])
        patch.setattr(main, 'build_chat_request', mocks.build_request)
        patch.setattr(httpx, 'post', mocks.post)
        patch.setattr(main, 'extract_message_content', mocks.extract_content)
        patch.setattr(main, 'extract_error_message', mocks.extract_error)
        yield mocks


class TestMain:
    def test_main(
        self,
        cli: CliMocks,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        cli.extract_content.return_value = 'Париж'

        main.main()

        cli.build_request.assert_called_once_with('Какая столица Франции?')
        cli.post.assert_called_once_with(
            f'{main.OLLAMA_URL}/api/chat', json=sentinel.request, timeout=60.0
        )
        cli.response.raise_for_status.assert_called_once_with()
        cli.response.json.assert_called_once_with()
        cli.extract_content.assert_called_once_with(sentinel.data)

        captured = capsys.readouterr()
        assert captured.out == 'Париж\n'
        assert captured.err == ''

    @pytest.mark.parametrize(
        ('error', 'expected_error'),
        [
            pytest.param(
                httpx.ConnectError('Connection refused'),
                'Не удалось установить соединение',
                id='connection-error',
            ),
            pytest.param(
                httpx.TimeoutException('Request timed out'),
                'Превышено время ожидания при обращении к Ollama. Попробуйте повторить запрос.',
                id='timeout',
            ),
            pytest.param(
                httpx.RequestError('Request failed'),
                'Ошибка при выполнении запроса к Ollama.',
                id='request-error',
            ),
        ],
    )
    def test_main_request_error(
        self,
        cli: CliMocks,
        capsys: pytest.CaptureFixture[str],
        error: httpx.RequestError,
        expected_error: str,
    ) -> None:
        cli.post.side_effect = error

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        cli.post.assert_called_once_with(
            f'{main.OLLAMA_URL}/api/chat', json=sentinel.request, timeout=60.0
        )
        cli.extract_content.assert_not_called()
        cli.extract_error.assert_not_called()

        captured = capsys.readouterr()
        assert captured.out == ''
        assert captured.err == f'{expected_error}\n'

    @pytest.mark.parametrize(
        ('status_code', 'message'),
        [
            pytest.param(
                404,
                'Модель не найдена',
                id='not-found',
            ),
            pytest.param(
                500,
                'Внутренняя ошибка сервера',
                id='internal-server-error',
            ),
        ],
    )
    def test_main_http_status_error(
        self,
        cli: CliMocks,
        capsys: pytest.CaptureFixture[str],
        status_code: int,
        message: str,
    ) -> None:
        cli.response.status_code = status_code
        cli.response.raise_for_status.side_effect = httpx.HTTPStatusError(
            'HTTP error',
            request=Mock(spec=httpx.Request),
            response=cli.response,
        )
        cli.extract_error.return_value = message

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        cli.post.assert_called_once_with(
            f'{main.OLLAMA_URL}/api/chat', json=sentinel.request, timeout=60.0
        )
        cli.response.raise_for_status.assert_called_once_with()
        cli.extract_error.assert_called_once_with(cli.response)
        cli.response.json.assert_not_called()
        cli.extract_content.assert_not_called()

        captured = capsys.readouterr()
        assert captured.out == ''
        assert captured.err == f'Ошибка HTTP ({status_code}): {message}\n'

    @pytest.mark.parametrize(
        'error',
        [
            pytest.param(
                JSONDecodeError('Expecting value', '{"message":', 11),
                id='invalid-json',
            ),
            pytest.param(
                UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte'),
                id='invalid-encoding',
            ),
        ],
    )
    def test_main_response_decode_error(
        self,
        cli: CliMocks,
        capsys: pytest.CaptureFixture[str],
        error: JSONDecodeError | UnicodeDecodeError,
    ) -> None:
        cli.response.json.side_effect = error

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        cli.response.raise_for_status.assert_called_once_with()
        cli.response.json.assert_called_once_with()
        cli.extract_error.assert_not_called()
        cli.extract_content.assert_not_called()

        captured = capsys.readouterr()
        assert captured.out == ''
        assert captured.err == 'Не удалось разобрать JSON в ответе Ollama.\n'

    def test_main_invalid_response_structure(
        self,
        cli: CliMocks,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        message = 'Поле message.content должно быть строкой'
        cli.extract_content.side_effect = TypeError(message)

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        cli.response.raise_for_status.assert_called_once_with()
        cli.response.json.assert_called_once_with()
        cli.extract_content.assert_called_once_with(sentinel.data)
        cli.extract_error.assert_not_called()

        captured = capsys.readouterr()
        assert captured.out == ''
        assert captured.err == f'Неверная структура ответа Ollama: {message}\n'

    @pytest.mark.parametrize(
        ('argv', 'expected_error'),
        [
            pytest.param(
                ['llmh'],
                'question',
                id='missing-question',
            ),
            pytest.param(
                ['llmh', ''],
                'Пустой запрос',
                id='empty-question',
            ),
            pytest.param(
                ['llmh', '  \t '],
                'Пустой запрос',
                id='whitespace-only-question',
            ),
        ],
    )
    def test_main_invalid_arguments(
        self,
        cli: CliMocks,
        capsys: pytest.CaptureFixture[str],
        argv: list[str],
        expected_error: str,
    ) -> None:
        sys.argv[:] = argv

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 2
        cli.build_request.assert_not_called()
        cli.post.assert_not_called()

        captured = capsys.readouterr()
        assert captured.out == ''
        assert expected_error in captured.err.splitlines()[-1]
