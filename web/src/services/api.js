/**
 * API Service for MiniGPT V5 Backend
 * - In production (VITE_API_URL set, e.g. Hugging Face Spaces Gradio URL):
 *   Uses Gradio's built-in REST API (/gradio_api/info and /gradio_api/call/gradio_chat).
 * - In local dev (VITE_API_URL unset):
 *   Uses the local FastAPI backend via Vite proxy (/api/health and /api/chat).
 */

const HF_BASE_URL = import.meta.env.VITE_API_URL?.trim().replace(/\/+$/, '');
const USE_GRADIO_API = Boolean(HF_BASE_URL);
const LOCAL_API_BASE = '/api';

/**
 * Fetch health status of the backend and V5 model
 */
export async function getHealthStatus() {
  try {
    if (USE_GRADIO_API) {
      const response = await fetch(`${HF_BASE_URL}/gradio_api/info`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      });

      if (!response.ok) {
        throw new Error(`Space returned HTTP ${response.status}`);
      }

      const info = await response.json();
      const hasEndpoint = Boolean(info?.named_endpoints?.['/gradio_chat']);
      return {
        success: true,
        data: {
          status: hasEndpoint ? 'healthy' : 'degraded',
          model_loaded: hasEndpoint,
          model_version: 'v5',
          checkpoint_name: 'v5_inference.pt',
          device: 'ZeroGPU',
        },
      };
    }

    const response = await fetch(`${LOCAL_API_BASE}/health`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });

    if (!response.ok) {
      throw new Error(`Backend returned HTTP ${response.status}`);
    }

    const data = await response.json();
    return {
      success: true,
      data,
    };
  } catch (error) {
    return {
      success: false,
      error: error.message || 'Unable to connect to MiniGPT backend',
    };
  }
}

/**
 * Parse Gradio SSE text response from /gradio_api/call/gradio_chat/{event_id}
 */
function parseGradioSSE(sseText) {
  const lines = sseText.split(/\r?\n/);
  let currentEvent = null;

  for (const line of lines) {
    if (line.startsWith('event:')) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      const rawData = line.slice(5).trim();
      if (currentEvent === 'error') {
        throw new Error(rawData || 'Gradio inference error');
      }
      if (currentEvent === 'complete') {
        const parsed = JSON.parse(rawData);
        if (Array.isArray(parsed) && parsed.length > 0) {
          return String(parsed[0]);
        }
      }
    }
  }

  throw new Error('No completion received from Hugging Face Space.');
}

/**
 * Send a prompt to MiniGPT V5 for autoregressive text generation
 *
 * @param {Object} params
 * @param {string} params.message
 * @param {number} params.max_new_tokens
 * @param {number} params.temperature
 * @param {number} params.top_k
 * @param {number} params.repetition_penalty
 */
export async function generateCompletion({
  message,
  model_version = 'v5',
  max_new_tokens = 80,
  temperature = 0.6,
  top_k = 40,
  repetition_penalty = 1.15,
}) {
  try {
    if (USE_GRADIO_API) {
      // Step 1: Queue inference job on Gradio Space
      const callRes = await fetch(`${HF_BASE_URL}/gradio_api/call/gradio_chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: JSON.stringify({
          data: [
            message.trim(),
            Number(temperature),
            Number(max_new_tokens),
            top_k !== null && top_k !== undefined ? Number(top_k) : 40,
            Number(repetition_penalty),
          ],
        }),
      });

      if (!callRes.ok) {
        throw new Error(`Space request failed (${callRes.status})`);
      }

      const { event_id } = await callRes.json();
      if (!event_id) {
        throw new Error('Missing event_id from Hugging Face Space.');
      }

      // Step 2: Fetch SSE result
      const resultRes = await fetch(`${HF_BASE_URL}/gradio_api/call/gradio_chat/${event_id}`, {
        method: 'GET',
      });

      if (!resultRes.ok) {
        throw new Error(`Space result failed (${resultRes.status})`);
      }

      const sseText = await resultRes.text();
      const responseText = parseGradioSSE(sseText);

      return {
        success: true,
        response: responseText,
        model: 'MiniGPT V5',
      };
    }

    const payload = {
      message: message.trim(),
      model_version: model_version,
      max_new_tokens: Number(max_new_tokens),
      temperature: Number(temperature),
      top_k: top_k !== null && top_k !== undefined ? Number(top_k) : null,
      repetition_penalty: Number(repetition_penalty),
    };

    const response = await fetch(`${LOCAL_API_BASE}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      let errorMessage = `Server error (${response.status})`;
      try {
        const errorData = await response.json();
        if (errorData.detail) {
          if (Array.isArray(errorData.detail)) {
            errorMessage = errorData.detail.map((d) => d.msg || JSON.stringify(d)).join(', ');
          } else {
            errorMessage = errorData.detail;
          }
        }
      } catch {
        errorMessage = response.statusText || errorMessage;
      }
      throw new Error(errorMessage);
    }

    const data = await response.json();
    return {
      success: true,
      response: data.response,
      model: data.model || 'MiniGPT V5',
    };
  } catch (error) {
    return {
      success: false,
      error: error.message || 'Generation failed. Please verify that the backend is running.',
    };
  }
}
