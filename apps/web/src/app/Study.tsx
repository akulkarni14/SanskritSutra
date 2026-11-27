import { useEffect, useState } from 'react';
import SearchOptions, {type InputScript, type PassageMode} from '../components/SearchOptions';
import { api, download, type Metrics, type SearchResult } from '../lib/api';

type StudyData = {status: string; message?: string; selected: string; seeds: number[];
  aggregate: Record<string, Record<string, {mean: number; sample_std: number}>>;
  candidate_count: number; evaluated_queries: number; checkpoint_available: boolean;
  limitations: string[];
  runs: {name: string; seed: number; selected_epoch: number; best_dev_mrr: number; metrics: Metrics}[]};
const labels: Record<string,string> = {small_inbatch:'1,024 pairs · in-batch', large_inbatch:'4,096 pairs · in-batch', large_hard_negative:'4,096 pairs · hard negatives'};
export default function Study() {
  const [data,setData]=useState<StudyData>(); const [error,setError]=useState('');
  const [script,setScript]=useState<InputScript>('auto'); const [mode,setMode]=useState<PassageMode>('chunked');
  const [query,setQuery]=useState(''); const [result,setResult]=useState<SearchResult>(); const [busy,setBusy]=useState(false);
  function load(){setError('');api<StudyData>('study').then(setData).catch(e=>setError(e.message));}
  useEffect(load,[]);
  async function search(){setBusy(true);setError('');setResult(undefined);try{setResult(await api<SearchResult>('study/search',{query,limit:5,input_script:script,passage_mode:mode}));}catch(e){setError((e as Error).message);}finally{setBusy(false);}}
  return <section className="page"><header className="page-heading"><span className="eyebrow">OPTIONAL RESEARCH / CONTROLLED ABLATIONS</span><h1>More data. Multiple seeds.</h1><p>Compare training size and mined negatives without hiding unsuccessful experiments.</p></header>
    {error && <div className="notice error" role="alert">{error} <button onClick={load}>Retry study</button></div>}
    {!data && !error && <p role="status">Loading study…</p>}
    {data?.status !== 'completed' && data && <p className="notice">{data.message || 'No completed study is available.'}</p>}
    {data?.status === 'completed' && <><div className="section-top"><p>{data.evaluated_queries} new queries · {data.candidate_count.toLocaleString()} candidates · seeds {data.seeds.join(', ')}</p><button className="button secondary" onClick={()=>download(data,'optional-study.json')}>Export study</button></div>
      <section className="panel"><h2>Mean ± sample standard deviation</h2><p>Paired runs use the same dataset and seeds. Standard deviation is not a confidence interval.</p><div className="table-scroll"><table><thead><tr><th>Training arm</th>{['recall@5','recall@10','mrr@10','ndcg@10'].map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{Object.entries(data.aggregate).map(([arm,values])=><tr key={arm}><th>{labels[arm] || arm}</th>{['recall@5','recall@10','mrr@10','ndcg@10'].map(k=><td key={k}>{values[k].mean.toFixed(4)} ± {values[k].sample_std.toFixed(4)}</td>)}</tr>)}</tbody></table></div></section>
      <section className="panel"><h2>Every run remains visible.</h2><p>Checkpoint selection uses validation MRR only. The original encoder experiment remains unchanged on the Retrieval page.</p><div className="table-scroll"><table><thead><tr><th>Run</th><th>Epoch</th><th>Validation MRR</th><th>Test Recall@10</th></tr></thead><tbody>{data.runs.map(r=><tr key={r.name}><th>{r.name}{r.name===data.selected?' · selected':''}</th><td>{r.selected_epoch}</td><td>{r.best_dev_mrr.toFixed(4)}</td><td>{r.metrics['recall@10'].toFixed(4)}</td></tr>)}</tbody></table></div></section>
      <section className="panel"><h2>Try the validation-selected model</h2><p>{data.selected} · frozen encoder with trained projection</p><SearchOptions script={script} mode={mode} onScript={setScript} onMode={setMode}/><form onSubmit={e=>{e.preventDefault();void search();}}><label htmlFor="study-query">Study retrieval query</label><div className="search-box"><input id="study-query" value={query} onChange={e=>setQuery(e.target.value)} required maxLength={4000}/><button className="button primary" disabled={busy || !query.trim() || !data.checkpoint_available}>{busy?'Searching…':'Search study checkpoint'}</button></div></form>{!data.checkpoint_available && <p className="notice">Results are available, but this machine needs the study checkpoint for search.</p>}
      {result && <>{result.normalized_query && result.normalized_query !== result.query && <p>Search representation: {result.normalized_query}</p>}<p className="notice">{result.warning}</p>{result.results.map(p=><article className="passage-card" key={p.id}><p className="sanskrit" lang="sa">{p.sanskrit}</p><p>{p.english}</p><cite>M. N. Dutt · Itihāsa attribution</cite>{p.matched_excerpt && <details><summary>Matched source window</summary><p lang="sa">{p.matched_excerpt.text}</p></details>}<div className="passage-footer"><span>{p.id} · cosine {p.score.toFixed(3)}</span><a href={p.source_url} target="_blank" rel="noreferrer">Inspect original record</a></div></article>)}</>}</section>
      <section className="panel"><h2>Study boundaries</h2><p>Hard-negative similarity filters do not establish relevance. Interpret these retrieval results within the recorded dataset and evaluation protocol.</p><ul>{data.limitations.map(l=><li key={l}>{l}</li>)}</ul></section>
    </>}
  </section>;
}
