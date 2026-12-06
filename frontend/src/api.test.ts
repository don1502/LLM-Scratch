import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { checkHealth, sendMessage } from './api';

type FetchMock = ReturnType<typeof vi.fn<typeof fetch>>;

let fetchMock: FetchMock;

function jsonResponse(body: unknown, status = 200): Response {
    return new Response(JSON.stringify(body), {
        status,
        headers: { 'Content-Type': 'application/json' },
    });
}

function textResponse(body: string, status: number): Response {
    return new Response(body, { status, headers: { 'Content-Type': 'text/html' } });
}

function lastRequest(): { url: string; init: RequestInit } {
    const [url, init] = fetchMock.mock.calls.at(-1)!;
    return { url: String(url), init: init ?? {} };
}

beforeEach(() => {
    fetchMock = vi.fn<typeof fetch>();
    vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
    vi.unstubAllGlobals();
});

describe('sendMessage', () => {
    it('POSTs JSON to /api/chat', async () => {
        fetchMock.mockResolvedValue(jsonResponse({ response: 'hi' }));

        await sendMessage({ message: 'Hello' });

        const { url, init } = lastRequest();
        expect(url).toBe('/api/chat');
        expect(init.method).toBe('POST');
        expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
    });

    it('fills in default generation parameters', async () => {
        fetchMock.mockResolvedValue(jsonResponse({ response: 'hi' }));

        await sendMessage({ message: 'Hello' });

        expect(JSON.parse(lastRequest().init.body as string)).toEqual({
            message: 'Hello',
            max_tokens: 100,
            temperature: 0.7,
            top_k: 50,
        });
    });

    it('passes through explicit parameters, including zero values', async () => {
        fetchMock.mockResolvedValue(jsonResponse({ response: 'hi' }));

        await sendMessage({ message: 'Hello', max_tokens: 20, temperature: 0, top_k: 0 });

        expect(JSON.parse(lastRequest().init.body as string)).toEqual({
            message: 'Hello',
            max_tokens: 20,
            temperature: 0,
            top_k: 0,
        });
    });

    it('returns the parsed response body', async () => {
        fetchMock.mockResolvedValue(jsonResponse({ response: 'Generated', time_seconds: 1.23 }));

        await expect(sendMessage({ message: 'Hello' })).resolves.toEqual({
            response: 'Generated',
            time_seconds: 1.23,
        });
    });

    it('throws the server error message on non-2xx responses', async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ error: 'Bad request', message: 'Message cannot be empty' }, 400),
        );

        await expect(sendMessage({ message: ' ' })).rejects.toThrow('Message cannot be empty');
    });

    it('falls back to the error field when message is empty', async () => {
        fetchMock.mockResolvedValue(jsonResponse({ error: 'Generation failed', message: '' }, 500));

        await expect(sendMessage({ message: 'Hello' })).rejects.toThrow('Generation failed');
    });

    it('falls back to "Unknown error" when the error body has no text', async () => {
        fetchMock.mockResolvedValue(jsonResponse({}, 500));

        await expect(sendMessage({ message: 'Hello' })).rejects.toThrow('Unknown error');
    });

    it('reports the status code when the error body is not JSON', async () => {
        fetchMock.mockResolvedValue(textResponse('<h1>Bad Gateway</h1>', 502));

        await expect(sendMessage({ message: 'Hello' })).rejects.toThrow(
            'Server returned status 502',
        );
    });

    it('propagates network failures', async () => {
        fetchMock.mockRejectedValue(new TypeError('Failed to fetch'));

        await expect(sendMessage({ message: 'Hello' })).rejects.toThrow('Failed to fetch');
    });
});

describe('checkHealth', () => {
    it('GETs /api/health', async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ status: 'ok', model: 'GPT-2 124M', message: 'ready' }),
        );

        await checkHealth();

        const { url, init } = lastRequest();
        expect(url).toBe('/api/health');
        expect(init.method).toBe('GET');
    });

    it('returns the health payload when the model is ready', async () => {
        const body = { status: 'ok', model: 'GPT-2 124M', message: 'Model loaded' };
        fetchMock.mockResolvedValue(jsonResponse(body));

        await expect(checkHealth()).resolves.toEqual(body);
    });

    it('returns (does not throw) the error payload while the model is loading', async () => {
        const body = { status: 'error', model: null, message: 'Model not loaded yet' };
        fetchMock.mockResolvedValue(jsonResponse(body, 503));

        await expect(checkHealth()).resolves.toEqual(body);
    });

    it('synthesises an error payload when the error body is not JSON', async () => {
        fetchMock.mockResolvedValue(textResponse('Proxy error', 504));

        await expect(checkHealth()).resolves.toEqual({
            status: 'error',
            model: null,
            message: 'Server returned status 504',
        });
    });

    it('propagates network failures', async () => {
        fetchMock.mockRejectedValue(new TypeError('Failed to fetch'));

        await expect(checkHealth()).rejects.toThrow('Failed to fetch');
    });
});
