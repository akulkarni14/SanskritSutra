export type Passage = {
  passage_id: string; text_id: string; text_title: string; verse_ref: string;
  sanskrit_text: string; transliteration: string | null; devanagari: string | null;
  script: string; source_id: string; edition_id: string | null; page_ref: string | null;
  licence_id: string; processing_version: string; lemmas: string[];
  translations: {translation_id: string; text: string; translator: string; source_url: string; licence_id: string}[];
  provenance: {source_url: string; source_record_id: string; retrieved_at: string; source_sha256: string; processing: string[]};
};
export type Method = 'bm25' | 'dense' | 'hybrid';
export type Hit = {passage: Passage; rank: number; score: number; method: string; component_ranks: Record<string, number>};
export type SearchResult = {query: string; method: string; results: Hit[]; warning: string; corpus_version: string};
export type Answer = {status: string; interpretation: string | null; citations: string[]; evidence: SearchResult; warning: string; trace_id: string | null};
export type Health = {status: string; version: string; passages: number; corpus_version: string; dense_index_present: boolean; generation_enabled: boolean};
export type Experiment = {experiment_id: string; timestamp: string; status: string; config: {method: Method}; metrics: Record<string, number> | null; evaluated_questions: number; human_reviewed_questions: number; warning: string; excluded: unknown[]; failures: unknown[]; queries?: {question_id: string; query: string; missed: string[]; retrieved: string[]}[]};
export type Challenge = {challenge_id: string; prompt: string; options: {id: string; label: string}[]; sanskrit_text: string; devanagari: string | null};
export type Progress = {read: {passage_id: string; read_at: string}[]; challenges: {challenge_id: string; correct: number}[]};
export type UserDocument = {document_id: string; pages: {page: number; text: string}[]; warning: string};

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { const body = await response.json(); if (typeof body.detail === 'string') message = body.detail; } catch { /* Preserve status */ }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}
export function post<T>(path: string, body: unknown) {
  return api<T>(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
}
export function download(data: unknown, filename: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'}));
  const link = document.createElement('a'); link.href = url; link.download = filename; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
