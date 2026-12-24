export type Collection = 'itihasa' | 'yogasutra';
export type Method = 'bm25' | 'dense' | 'hybrid';
export type Metrics = Record<string, number>;
export type SearchResult = {query: string; normalized_query?: string; results: {id: string; sanskrit: string; english: string; source_url: string; score: number; source_split: string; source_line: number; licence: string; component_ranks?: Record<string, number>; matched_excerpt?: {text: string; start: number; end: number; tokens: number}}[]; warning: string};

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}/api${path}`, init);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try { detail = (await response.json()).detail || detail; } catch { /* retain HTTP status */ }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function post<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
}

// Compatibility helpers retained for the detailed Itihasa experiment panels.
export function api<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(`/option2/${path}`, body === undefined ? undefined : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
}

export function download(value: unknown, name: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type: 'application/json'}));
  const link = document.createElement('a'); link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
