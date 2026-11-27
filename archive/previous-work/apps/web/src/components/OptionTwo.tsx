import { useEffect, useState } from 'react';
import { api, post } from '../lib/api';
import { Notice } from './ui';

type Summary = {status: string; training?: string; results?: Record<string, Record<string, number>>; limitations?: string[]};
type Result = {warning: string; results: {id: string; sanskrit: string; english: string; source_url: string; score: number}[]};
type Answer = {status: string; warning: string; interpretation: string | null; citations: string[]; evidence: Result};

export function OptionTwo() {
  const [summary, setSummary] = useState<Summary>();
  const [query, setQuery] = useState('');
  const [result, setResult] = useState<Result>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState<Answer>();
  const [searchedQuery, setSearchedQuery] = useState('');
  useEffect(() => { api<Summary>('/option2/summary').then(setSummary).catch(e => setError(e.message)); }, []);
  async function search() {
    setBusy(true); setError(''); setResult(undefined); setAnswer(undefined);
    try {setResult(await post<Result>('/option2/search', {query, limit: 5})); setSearchedQuery(query);}
    catch(e) {setError((e as Error).message);} finally {setBusy(false);}
  }
  async function explain() {
    setBusy(true); setError(''); setAnswer(undefined);
    try { const response = await post<Answer>('/option2/answer', {query: searchedQuery}); setAnswer(response); setResult(response.evidence); }
    catch(e) {setError((e as Error).message);} finally {setBusy(false);}
  }
  return <section className="panel" aria-label="Option 2 embedding experiment">
    <span className="eyebrow accent">ASSIGNMENT · OPTION 2</span>
    <h2>Train embeddings. Measure retrieval.</h2>
    <p>Itihāsa English–Sanskrit aligned retrieval, with a held-out test split and a trained shared projection.</p>
    {error && <Notice error>{error}</Notice>}
    {!summary ? <p>Loading experiment…</p> : summary.status !== 'trained' ? <Notice>No saved training run yet. Training instructions are in the Option 2 guide.</Notice> : <>
      <p className="small muted">{summary.training}</p>
      <div className="table-scroll"><table><thead><tr><th>Method</th><th>Recall@5</th><th>Recall@10</th><th>MRR@10</th><th>nDCG@10</th></tr></thead><tbody>{Object.entries(summary.results || {}).map(([method, metrics]) => <tr key={method}><td>{method}</td>{['recall@5','recall@10','mrr@10','ndcg@10'].map(k => <td key={k}>{metrics[k].toFixed(3)}</td>)}</tr>)}</tbody></table></div>
      <details><summary>Experimental limitations</summary><ul>{summary.limitations?.map(s => <li key={s}>{s}</li>)}</ul></details>
      <form onSubmit={e => {e.preventDefault(); void search();}}><label htmlFor="option2-query">Search the trained Itihāsa demo</label><div className="search-input"><input id="option2-query" value={query} onChange={e => setQuery(e.target.value)} maxLength={4000} required placeholder="Enter an English or Sanskrit passage"/><button className="primary-button" disabled={busy || !query.trim()}>{busy ? 'Searching…' : 'Search trained model'}</button></div></form>
      {result && <><Notice>{result.warning}</Notice><button className="secondary-button" disabled={busy} onClick={explain}>{busy ? 'Processing…' : 'Explain retrieved evidence'}</button><p className="small muted">Uses the configured model. Local Ollama is supported; CPU generation may take a few minutes.</p>{answer && <section aria-label="Evidence-grounded interpretation"><Notice>{answer.warning}</Notice>{answer.interpretation && <p>{answer.interpretation}</p>}<ul>{answer.citations.map(id => <li key={id}><a href={result.results.find(r => r.id === id)?.source_url} target="_blank" rel="noreferrer">{id}</a></li>)}</ul></section>}{result.results.map(r => <article className="panel" key={r.id}><p lang="sa">{r.sanskrit}</p><p>{r.english}</p><p className="small muted">M. N. Dutt · Itihāsa alignment · Apache-2.0</p><a href={r.source_url} target="_blank" rel="noreferrer">Inspect source: {r.id}</a></article>)}</>}
    </>}
  </section>;
}
